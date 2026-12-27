"""
Visualize random segmentation samples: original | GT | prediction | overlay.

Usage:
  python tools/visualize_compare.py --weights weights/train_PG_256/best_model.pth
  python tools/visualize_compare.py --weights weights/train_PG_256/best_model.pth --num-samples 5 --seed 0
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from datasets import data_PG
from eval_PG import DiceLoss, get_predictions
from predict import class_to_color, load_model as load_predict_model


def parse_args():
    p = argparse.ArgumentParser(description="Compare predictions with ground truth")
    p.add_argument("--data-dir", type=Path, default=config.DATA_ROOT)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--num-samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input-size", type=int, default=config.INPUT_SIZE)
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "compare_samples")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    mean = np.array(data_PG.mean, dtype=np.float32)
    std = np.array(data_PG.std, dtype=np.float32)
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img * std + mean, 0.0, 1.0)
    return (img * 255).astype(np.uint8)


def nucleus_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_n = (pred > 1).astype(np.uint8)
    gt_n = (gt > 1).astype(np.uint8)
    inter = np.logical_and(pred_n, gt_n).sum()
    union = pred_n.sum() + gt_n.sum()
    if union == 0:
        return 1.0
    return float(2.0 * inter / union)


def make_overlay(original_rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h, w = gt.shape
    if original_rgb.shape[:2] != (h, w):
        original_rgb = cv2.resize(original_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    gt_color = class_to_color(gt)
    pred_color = class_to_color(pred)
    base = original_rgb.astype(np.float32)
    blend = base.copy()
    fg = (gt > 0) | (pred > 0)
    blend[fg] = (
        base[fg] * (1.0 - alpha)
        + gt_color[fg].astype(np.float32) * (alpha * 0.5)
        + pred_color[fg].astype(np.float32) * (alpha * 0.5)
    )

    diff = (pred > 1) != (gt > 1)
    out = np.clip(blend, 0, 255).astype(np.uint8)
    out[diff] = (0.6 * out[diff] + 0.4 * np.array([255, 255, 0], dtype=np.float32)).astype(np.uint8)
    return out


@torch.no_grad()
def predict_one(model, img_tensor: torch.Tensor, input_size: int, device: str) -> np.ndarray:
    x = img_tensor.unsqueeze(0)
    x = F.interpolate(x, input_size, mode="bilinear", align_corners=False).to(device)
    out = model(x)
    return get_predictions(out)[0].cpu().numpy().astype(np.uint8)


def save_comparison_figure(
    original_rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    title: str,
    out_path: Path,
):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    dice = nucleus_dice(pred, gt)

    panels = [
        ("Original", original_rgb),
        ("Ground truth", class_to_color(gt)),
        ("Prediction", class_to_color(pred)),
        ("Overlay (yellow=nucleus mismatch)", make_overlay(original_rgb, gt, pred)),
    ]
    for ax, (label, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    fig.suptitle(f"{title} | nucleus Dice={dice:.4f}", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dice


def main():
    args = parse_args()
    args.data_dir = config.resolve_path(Path(args.data_dir))
    args.weights = config.resolve_path(Path(args.weights))
    if not args.data_dir.exists():
        raise FileNotFoundError(f"Data not found: {args.data_dir}")
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    normalize = transforms.Normalize(mean=data_PG.mean, std=data_PG.std)
    transform = transforms.Compose([transforms.ToTensor(), normalize])

    img_dir = args.data_dir / args.split
    annot_dir = args.data_dir / f"{args.split}annot"
    image_paths = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No images in {img_dir}")

    rng = random.Random(args.seed)
    n = min(args.num_samples, len(image_paths))
    chosen = sorted(rng.sample(range(len(image_paths)), n))

    device = torch.device(args.device)
    model, input_size, _ee = load_predict_model(args.weights, args.device, args.input_size)
    if args.input_size is None:
        args.input_size = input_size
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Split={args.split}, samples={n}, seed={args.seed}")
    print(f"Saving to: {args.output_dir}")

    summary_lines = []
    for rank, idx in enumerate(chosen, start=1):
        img_path = image_paths[idx]
        annot_path = annot_dir / img_path.name
        if not annot_path.exists():
            raise FileNotFoundError(f"Missing annotation: {annot_path}")

        from PIL import Image

        pil_img = Image.open(img_path).convert("RGB")
        original_rgb = np.array(pil_img)
        gt = np.array(Image.open(annot_path), dtype=np.uint8)

        img_tensor = transform(pil_img)
        pred = predict_one(model, img_tensor, args.input_size, device)

        gt_resized = (
            F.interpolate(
                torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).float(),
                args.input_size,
                mode="nearest",
            )
            .squeeze()
            .numpy()
            .astype(np.uint8)
        )

        stem = img_path.stem
        out_path = args.output_dir / f"{rank:02d}_{stem}_compare.png"
        dice = save_comparison_figure(original_rgb, gt_resized, pred, stem, out_path)

        pred_t = torch.from_numpy(pred).unsqueeze(0)
        gt_t = torch.from_numpy(gt_resized).unsqueeze(0)
        batch_dice = DiceLoss(gt_t, pred_t)
        summary_lines.append(f"  {rank}. {img_path.name} -> nucleus Dice={dice:.4f}, batch Dice={batch_dice:.4f}")
        print(summary_lines[-1])
        print(f"     saved: {out_path}")

    grid_paths = []
    for rank in range(1, n + 1):
        matches = list(args.output_dir.glob(f"{rank:02d}_*_compare.png"))
        if matches:
            grid_paths.append(matches[0])

    if grid_paths:
        tiles = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in grid_paths]
        max_h = max(t.shape[0] for t in tiles)
        resized = []
        for tile in tiles:
            scale = max_h / tile.shape[0]
            w = int(tile.shape[1] * scale)
            resized.append(cv2.resize(tile, (w, max_h), interpolation=cv2.INTER_AREA))
        grid = np.vstack(resized)
        grid_path = args.output_dir / "all_samples_grid.png"
        cv2.imwrite(str(grid_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(f"\nCombined grid: {grid_path}")

    print("\nLegend: black=background, green=cytoplasm, red=large nucleus, blue=small nucleus")


if __name__ == "__main__":
    main()
