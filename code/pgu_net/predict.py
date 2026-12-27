"""
Run PGU-net+ (UNet4) inference and save segmentation predictions.

Usage:
  python predict.py --weights weights/train_PG_256/best_model.pth
  python predict.py --weights weights/train_PG_256/best_model.pth --split all
  python predict.py --weights weights/train_PG_256/best_model.pth --split all --for-cls
  python predict.py --weights path/to/model.pkl --split test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import config
from checkpoint_io import load_pgu_model
from datasets import data_PG
from eval_PG import DiceLoss, get_predictions
from unet.unet_model import UNet4

CLASS_COLORS = np.array(
    [
        [0, 0, 0],        # 0 background
        [0, 255, 0],      # 1 cytoplasm (viz only; CHAMP uses dark blue)
        [255, 0, 0],      # 2 large nucleus (viz only; CHAMP nucleus is blue)
        [0, 0, 255],      # 3 small nucleus
    ],
    dtype=np.uint8,
)


def _pil_to_normalized_tensor(img: Image.Image, mean, std) -> torch.Tensor:
    """Match torchvision ToTensor + Normalize without importing torchvision."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, None]
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean_t = torch.tensor(mean, dtype=tensor.dtype).view(-1, 1, 1)
    std_t = torch.tensor(std, dtype=tensor.dtype).view(-1, 1, 1)
    return (tensor - mean_t) / std_t


def parse_args():
    p = argparse.ArgumentParser(description="PGU-net+ inference on Herlev")
    p.add_argument("--data-dir", type=Path, default=config.DATA_ROOT)
    p.add_argument("--weights", type=Path, required=True, help="Saved model .pth/.pkl")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument(
        "--for-cls",
        action="store_true",
        help="Export only single-channel class-id masks for downstream classification",
    )
    p.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="test",
        help="Dataset split to predict; 'all' runs train+val+test into subfolders",
    )
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--input-size", type=int, default=None, help="默认从权重阶段自动推断（EE4=256）")
    p.add_argument(
        "--weights-type",
        choices=("auto", "best", "last"),
        default="auto",
        help="auto=使用 --weights；last=改用同目录 last_checkpoint.pth（最终阶段 EE4）",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-overlay", action="store_true", help="Save color overlay images")
    args = p.parse_args()
    if args.output_dir is None:
        args.output_dir = config.AUX_SEG_DIR if args.for_cls else config.PRED_DIR
    return args


def resolve_weights_path(args) -> Path:
    if args.weights_type == "last":
        last_path = args.weights.parent / "last_checkpoint.pth"
        if not last_path.is_file():
            last_path = config.resolve_path(last_path)
        if not last_path.is_file():
            raise FileNotFoundError(f"last_checkpoint 不存在: {last_path}")
        return last_path
    return args.weights


def load_model(weights_path: Path, device: str, input_size: int | None) -> tuple[torch.nn.Module, int, int]:
    model, resolved_size, ee = load_pgu_model(weights_path, device, input_size=input_size)
    print(f"Loaded PGU stage EE={ee}, inference size={resolved_size} from {weights_path}")
    return model, resolved_size, ee


def class_to_color(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color_rgb in enumerate(CLASS_COLORS):
        color[mask == cls_id] = color_rgb
    return color


def save_cls_masks(preds, image_paths, output_dir: Path):
    """One PNG per image: pixel value = class id 0..3, same filename as source."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for i in range(preds.shape[0]):
        pred = preds[i].cpu().numpy().astype(np.uint8)
        out_name = Path(image_paths[i]).name
        cv2.imwrite(str(output_dir / out_name), pred)


def save_batch_predictions(preds, targets, image_paths, output_dir: Path, save_overlay: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    for i in range(preds.shape[0]):
        pred = preds[i].cpu().numpy().astype(np.uint8)
        name = Path(image_paths[i]).stem

        # Legacy format used by original repo (class * 80)
        cv2.imwrite(str(output_dir / f"{name}_prediction.png"), pred * 80)

        # Raw class index mask
        cv2.imwrite(str(output_dir / f"{name}_class.png"), pred)

        # Color visualization
        cv2.imwrite(
            str(output_dir / f"{name}_color.png"),
            cv2.cvtColor(class_to_color(pred), cv2.COLOR_RGB2BGR),
        )

        if targets is not None:
            gt = targets[i].cpu().numpy().astype(np.uint8)
            cv2.imwrite(str(output_dir / f"{name}_gt.png"), gt * 80)

        if save_overlay and image_paths[i]:
            img = cv2.imread(str(image_paths[i]))
            if img is not None:
                color = cv2.cvtColor(class_to_color(pred), cv2.COLOR_RGB2BGR)
                overlay = cv2.addWeighted(img, 0.6, color, 0.4, 0)
                cv2.imwrite(str(output_dir / f"{name}_overlay.png"), overlay)


@torch.no_grad()
def run_inference(
    model,
    loader,
    dataset,
    output_dir: Path,
    input_size: int,
    device: str,
    save_overlay: bool,
    for_cls: bool = False,
):
    total_dice = 0.0
    n_batches = 0
    global_idx = 0

    for batch in loader:
        imgs = batch[0]
        targets = batch[1]

        imgs_resized = F.interpolate(imgs, input_size, mode="bilinear", align_corners=False).to(device)
        output = model(imgs_resized)
        pred = get_predictions(output)

        paths = []
        for _ in range(pred.shape[0]):
            paths.append(dataset.imgs[global_idx])
            global_idx += 1

        if for_cls:
            save_cls_masks(pred, paths, output_dir)
        else:
            save_batch_predictions(pred, targets, paths, output_dir, save_overlay)

        targets_resized = (
            F.interpolate(targets.unsqueeze(1).float(), input_size, mode="nearest")
            .squeeze(1)
            .long()
        )
        total_dice += DiceLoss(targets_resized, pred)
        n_batches += 1

    return total_dice / max(n_batches, 1)


def run_split(model, args, split: str) -> tuple[int, float]:
    mean, std = data_PG.mean, data_PG.std
    dataset = data_PG.CamVid(
        args.data_dir,
        split,
        joint_transform=None,
        transform=lambda img: _pil_to_normalized_tensor(img, mean, std),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    if args.split == "all" or args.for_cls:
        out_dir = args.output_dir / split
    else:
        out_dir = args.output_dir

    print(f"Split={split}, images={len(dataset)}, device={args.device}")
    dice = run_inference(
        model,
        loader,
        dataset,
        out_dir,
        args.input_size,
        args.device,
        args.save_overlay,
        args.for_cls,
    )
    print(f"  Nucleus Dice (merged classes 2+3): {dice:.4f}")
    print(f"  Saved to: {out_dir.resolve()}")
    return len(dataset), dice


def write_cls_manifest(output_dir: Path, data_dir: Path, split_counts: dict[str, int]):
    pdata_index_path = data_dir / "pdata_index.json"
    manifest = {
        "mask_format": "single_channel_uint8",
        "pixel_values": {
            "0": "background",
            "1": "cytoplasm",
            "2": "large_nucleus",
            "3": "small_nucleus",
        },
        "image_size": f"{config.INPUT_SIZE}x{config.INPUT_SIZE}",
        "pairing": "mask filename == image filename (e.g. 0000.png)",
        "pdata_index": str(pdata_index_path.resolve()) if pdata_index_path.is_file() else None,
        "classify_cache_hint": (
            "Convert with: python -m cervical_cell_classify.precompute_pgu_segmentation "
            f"--pred-root {output_dir} --pdata-index <pdata_index.json> --cache-root <seg_cache_herlev_pgu>"
        ),
        "splits": {},
    }
    for split, count in split_counts.items():
        manifest["splits"][split] = {
            "image_dir": str((data_dir / split).resolve()),
            "mask_dir": str((output_dir / split).resolve()),
            "count": count,
        }
    if pdata_index_path.is_file():
        try:
            pdata_index = json.loads(pdata_index_path.read_text(encoding="utf-8"))
            manifest["split_protocol"] = pdata_index.get("protocol")
            manifest["n_indexed"] = {
                "train": pdata_index.get("n_train"),
                "val": pdata_index.get("n_val"),
                "test": pdata_index.get("n_test"),
            }
        except (OSError, json.JSONDecodeError):
            pass
    manifest_path = output_dir / "class_mapping.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Class mapping: {manifest_path.resolve()}")
    if pdata_index_path.is_file():
        print(f"  Pdata ID map: {pdata_index_path.resolve()}")
    else:
        print(
            "  WARNING: data_dir/pdata_index.json missing — "
            "re-run prepare_herlev_data.py (preferably with --classify-split-manifest) "
            "so predictions can be mapped back to Herlev stems."
        )


def main():
    args = parse_args()
    args.data_dir = config.resolve_path(Path(args.data_dir))
    args.weights = config.resolve_path(Path(args.weights))
    if args.output_dir is not None and not Path(args.output_dir).exists():
        found = config.resolve_path(Path(args.output_dir))
        if found.exists():
            args.output_dir = found
    if not args.data_dir.exists():
        raise FileNotFoundError(
            f"Data not found: {args.data_dir}\n"
            "Run: python tools/prepare_herlev_data.py --raw-dir <your_herlev_raw>"
        )
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    weights_path = resolve_weights_path(args)
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    model, input_size, _ee = load_model(weights_path, args.device, args.input_size)
    args.input_size = input_size

    total_images = 0
    split_counts: dict[str, int] = {}
    for split in splits:
        n, dice = run_split(model, args, split)
        total_images += n
        split_counts[split] = n

    if args.for_cls:
        write_cls_manifest(args.output_dir, args.data_dir, split_counts)

    if args.split == "all":
        print(f"\nAll splits done. Total images={total_images}")
        print(f"Root output folder: {args.output_dir.resolve()}")
    else:
        print(f"\nPredictions saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
