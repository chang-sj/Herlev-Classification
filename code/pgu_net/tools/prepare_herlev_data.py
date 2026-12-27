"""
Convert raw Herlev segmentation data into PGU-net training format.

Supported layouts:

Layout Herlev (your dataset):
  raw_dir/
    carcinoma_in_situ/
      149148124-149148181-002.BMP      # image
      149148124-149148181-002-d.bmp    # mask (-d suffix)

Layout A - flat folders:
  raw_dir/images/ + raw_dir/masks/

Layout B - ISBI:
  raw_dir/train/ + raw_dir/train_GT/

Herlev Part II (smear2005) CHAMP -d.bmp palette indices (by color, NOT index order):
  index 4  red (255,0,0)       -> background
  index 3  dark blue (0,0,128) -> cytoplasm
  index 2  blue (0,0,255)        -> nucleus (split into large/small for PGU-net)
  index 1  gray (128,128,128)  -> unknown -> background
  index 0  black (0,0,0)         -> background

PGU-net training labels after conversion:
  0=background, 1=cytoplasm, 2=large nucleus, 3=small nucleus
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


# 与 New_Cervical_Cell_Classify_v4 三分类合并一致
DIR_TO_MERGED_LABEL = {
    "normal_columnar": 0,
    "normal_intermediate": 0,
    "normal_superficiel": 0,
    "normal_superficial": 0,
    "light_dysplastic": 1,
    "moderate_dysplastic": 2,
    "severe_dysplastic": 2,
    "carcinoma_in_situ": 2,
}


def parse_args():
    p = argparse.ArgumentParser(description="Prepare Herlev data for PGU-net+")
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output Pdata directory (default: project/data/Pdata)",
    )
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--mask-scale", type=int, default=1, choices=[1, 80])
    p.add_argument("--isbi", action="store_true")
    p.add_argument(
        "--nucleus-area-threshold",
        type=int,
        default=None,
        help="Only for 3-class masks: split nucleus into large/small",
    )
    p.add_argument(
        "--align-classify-split",
        action="store_true",
        help=(
            "Use New_Cervical_Cell_Classify_v4 protocol: stratified 20% holdout test "
            "on 3 merged labels, then 25% of remaining as val (same seed). "
            "Overrides --train-ratio/--val-ratio. Writes pdata_index.json for ID mapping."
        ),
    )
    p.add_argument(
        "--classify-split-manifest",
        type=Path,
        default=None,
        help=(
            "Optional JSON from classify export_herlev_split.py. "
            "When set, train/val/test membership follows the manifest exactly."
        ),
    )
    p.add_argument(
        "--cv-pool-val-frac",
        type=float,
        default=0.25,
        help="Only with --align-classify-split: val fraction within CV pool (default 0.25)",
    )
    return p.parse_args()


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def find_herlev_pairs(raw_dir: Path):
    """Pair images with *-d masks inside class subfolders."""
    pairs = []
    for class_dir in sorted(raw_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        files = [p for p in class_dir.iterdir() if is_image_file(p)]
        masks = {
            p.stem.lower(): p
            for p in files
            if p.stem.lower().endswith("-d")
        }
        for img_path in files:
            stem = img_path.stem.lower()
            if stem.endswith("-d") or "_temp" in stem:
                continue
            mask_path = masks.get(stem + "-d")
            if mask_path is not None:
                pairs.append((img_path, mask_path, class_dir.name))
    return pairs


def find_image_mask_pairs(raw_dir: Path):
    herlev_pairs = find_herlev_pairs(raw_dir)
    if herlev_pairs:
        return herlev_pairs

    images_dir = raw_dir / "images"
    masks_dir = raw_dir / "masks"
    if images_dir.is_dir() and masks_dir.is_dir():
        pairs = []
        for img_path in sorted(images_dir.iterdir()):
            if not is_image_file(img_path):
                continue
            mask_path = masks_dir / img_path.name
            if not mask_path.exists():
                for ext in IMAGE_EXTS:
                    cand = masks_dir / f"{img_path.stem}{ext}"
                    if cand.exists():
                        mask_path = cand
                        break
            if mask_path.exists():
                pairs.append((img_path, mask_path, "all"))
        return pairs

    train_dir = raw_dir / "train"
    gt_dir = raw_dir / "train_GT"
    if train_dir.is_dir() and gt_dir.is_dir():
        pairs = []
        for img_path in sorted(train_dir.iterdir()):
            if not is_image_file(img_path):
                continue
            mask_path = gt_dir / img_path.name
            if mask_path.exists():
                pairs.append((img_path, mask_path, "all"))
        return pairs

    raise FileNotFoundError(
        f"Cannot find image/mask pairs under {raw_dir}. "
        "Expected herlev class folders, images+masks, or train+train_GT."
    )


# CHAMP Herlev -d.bmp palette index -> semantic class (before nucleus split)
CHAMP_INDEX_TO_CLASS = {
    0: 0,  # black -> background
    1: 0,  # gray -> unknown -> background
    2: 2,  # bright blue -> nucleus
    3: 1,  # dark blue -> cytoplasm
    4: 0,  # red -> background
}


def decode_herlev_champ_mask(mask: np.ndarray) -> np.ndarray:
    """Map CHAMP Part II palette indices (by color semantics) to base PGU labels."""
    out = np.zeros(mask.shape, dtype=np.uint8)
    for src_idx, dst_cls in CHAMP_INDEX_TO_CLASS.items():
        out[mask == src_idx] = dst_cls
    return out


def decode_herlev_mask(mask: np.ndarray) -> np.ndarray:
    return decode_herlev_champ_mask(mask)


def decode_mask(mask: np.ndarray, mask_scale: int, isbi: bool, herlev_native: bool) -> np.ndarray:
    mask = mask.astype(np.int32)
    if herlev_native:
        return decode_herlev_mask(mask)

    if isbi:
        out = np.zeros(mask.shape, dtype=np.uint8)
        out[mask == 0] = 0
        out[mask == 128] = 1
        out[mask == 255] = 2
        return out

    if mask_scale == 80:
        mask = np.round(mask / 80.0).astype(np.uint8)

    out = mask.astype(np.uint8)
    out[out == 3] = 0
    out[out > 3] = 0
    return out


def split_nucleus_large_small(mask: np.ndarray, area_threshold: int | None) -> np.ndarray:
    out = mask.copy()
    nucleus = (mask == 2).astype(np.uint8)
    if nucleus.sum() == 0:
        return out

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(nucleus, connectivity=8)
    areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)]
    if not areas:
        return out

    threshold = area_threshold if area_threshold is not None else int(np.median(areas))
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        cls = 2 if area >= threshold else 3
        out[labels == label_id] = cls
    return out


def read_mask(path: Path) -> np.ndarray:
    im = Image.open(path)
    # Herlev -d masks are palette (P) images; indices are CHAMP class ids, not RGB.
    if im.mode == "P":
        return np.array(im, dtype=np.uint8)
    return np.array(im.convert("L"), dtype=np.uint8)


def read_image_rgb(path: Path) -> np.ndarray:
    """Read image as RGB uint8 array."""
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        image = cv2.cvtColor(read_image_rgb(path), cv2.COLOR_RGB2BGR)
    return image


def resize_pair(image: np.ndarray, mask: np.ndarray, size: int):
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return image, mask


def stratified_split(pairs, train_ratio: float, val_ratio: float, seed: int):
    """Legacy: per 7-folder stratified 70/10/20 (NOT aligned with classify v4)."""
    by_class = defaultdict(list)
    for i, item in enumerate(pairs):
        by_class[item[2]].append(i)

    train_idx, val_idx, test_idx = [], [], []
    rng = random.Random(seed)
    for class_name, indices in sorted(by_class.items()):
        idx = indices[:]
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train : n_train + n_val])
        test_idx.extend(idx[n_train + n_val :])
        print(f"  {class_name}: total={n}, train={n_train}, val={n_val}, test={n - n_train - n_val}")

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def _pair_rel_key(img_path: Path, raw_dir: Path) -> str:
    return img_path.resolve().relative_to(raw_dir.resolve()).as_posix()


def classify_aligned_split(pairs, raw_dir: Path, seed: int, test_size: float, cv_pool_val_frac: float):
    """
    Match New_Cervical_Cell_Classify_v4:
      train_test_split(..., test_size, stratify=merged_3)
      then train_test_split(cv_pool, test_size=cv_pool_val_frac, stratify=...)
    Pair order follows sorted rel paths (stable); classify uses os.listdir order,
    so prefer --classify-split-manifest for exact ID match.
    """
    try:
        from sklearn.model_selection import train_test_split
    except ImportError as e:
        raise ImportError("scikit-learn is required for --align-classify-split") from e

    indexed = []
    for i, (img_path, mask_path, class_name) in enumerate(pairs):
        if class_name not in DIR_TO_MERGED_LABEL:
            raise KeyError(f"Unknown class folder for merge label: {class_name}")
        indexed.append((i, _pair_rel_key(img_path, raw_dir), DIR_TO_MERGED_LABEL[class_name]))
    indexed.sort(key=lambda x: x[1].lower())

    indices = [t[0] for t in indexed]
    labels = [t[2] for t in indexed]
    cv_idx, test_idx, cv_y, _ = train_test_split(
        indices, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    train_idx, val_idx, _, _ = train_test_split(
        cv_idx, cv_y, test_size=cv_pool_val_frac, random_state=seed, stratify=cv_y
    )
    print(
        f"  classify-aligned: train={len(train_idx)}, val={len(val_idx)}, "
        f"test={len(test_idx)} (seed={seed}, test_size={test_size}, "
        f"cv_pool_val_frac={cv_pool_val_frac})"
    )
    print(
        "  NOTE: For exact sample-ID match with classify, pass "
        "--classify-split-manifest from export_herlev_split.py"
    )
    return train_idx, val_idx, test_idx


def split_from_classify_manifest(pairs, raw_dir: Path, manifest_path: Path):
    """Assign indices from classify export_herlev_split.py JSON."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rel_to_idx = {}
    for i, (img_path, _mask_path, _cls) in enumerate(pairs):
        rel_to_idx[_pair_rel_key(img_path, raw_dir).lower()] = i

    def resolve(split_name: str):
        out = []
        missing = []
        for row in manifest.get(split_name, []):
            key = row["rel_image"].replace("\\", "/").lower()
            if key not in rel_to_idx:
                missing.append(row["rel_image"])
                continue
            out.append(rel_to_idx[key])
        if missing:
            raise FileNotFoundError(
                f"Manifest {split_name} has {len(missing)} paths not found under raw-dir, "
                f"e.g. {missing[:3]}"
            )
        return out

    train_idx = resolve("train")
    val_idx = resolve("val")
    test_idx = resolve("test")
    print(
        f"  from classify manifest: train={len(train_idx)}, val={len(val_idx)}, "
        f"test={len(test_idx)} | {manifest_path}"
    )
    print(
        f"  protocol={manifest.get('protocol')} seed={manifest.get('seed')} "
        f"test_size={manifest.get('test_size')}"
    )
    return train_idx, val_idx, test_idx


def save_image(path: Path, image: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(str(path))


def save_mask(path: Path, mask: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(str(path))


def save_split(
    pairs,
    indices,
    img_dir: Path,
    mask_dir: Path,
    size: int,
    mask_scale: int,
    isbi: bool,
    herlev_native: bool,
    area_threshold,
    raw_dir: Optional[Path] = None,
):
    """Write Pdata images/masks; return ID-map entries (pdata_name ↔ original path)."""
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, idx in enumerate(indices):
        img_path, mask_path, class_name = pairs[idx]
        image = read_image(img_path)
        mask = read_mask(mask_path)
        mask = decode_mask(mask, mask_scale, isbi, herlev_native)
        # PGU-net: split combined nucleus (class 2) into large (2) and small (3)
        if herlev_native or isbi:
            mask = split_nucleus_large_small(mask, area_threshold)
        elif area_threshold is not None:
            mask = split_nucleus_large_small(mask, area_threshold)
        image, mask = resize_pair(image, mask, size)

        out_name = f"{i:04d}.png"
        save_image(img_dir / out_name, image)
        save_mask(mask_dir / out_name, mask)

        if raw_dir is not None:
            rel_image = _pair_rel_key(img_path, raw_dir)
        else:
            rel_image = f"{class_name}/{img_path.name}"
        rel_stem = str(Path(rel_image).with_suffix("")).replace("\\", "/")
        entries.append(
            {
                "pdata_name": out_name,
                "rel_image": rel_image.replace("\\", "/"),
                "rel_stem": rel_stem,
                "class_folder": class_name,
                "source_image": str(img_path.resolve()),
                "source_mask": str(mask_path.resolve()),
                "merged_label": DIR_TO_MERGED_LABEL.get(class_name),
            }
        )
    return entries


def compute_dataset_stats(img_dir: Path):
    files = sorted(img_dir.glob("*.png"))
    if not files:
        return None
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq = np.zeros(3, dtype=np.float64)
    total_pixels = 0
    for f in files:
        img = read_image_rgb(f).astype(np.float64) / 255.0
        flat = img.reshape(-1, 3)
        channel_sum += flat.sum(axis=0)
        channel_sq += (flat ** 2).sum(axis=0)
        total_pixels += flat.shape[0]
    mean = (channel_sum / total_pixels).tolist()
    var = channel_sq / total_pixels - (channel_sum / total_pixels) ** 2
    std = np.sqrt(np.maximum(var, 0.0)).tolist()
    return {"mean": mean, "std": std}


def write_stats_to_data_pg(stats: dict, project_root: Path):
    data_pg = project_root / "datasets" / "data_PG.py"
    text = data_pg.read_text(encoding="utf-8")
    mean_str = str(stats["mean"])
    std_str = str(stats["std"])
    import re

    text = re.sub(
        r"^mean = \[.*?\]",
        f"mean = {mean_str}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^std = \[.*?\]",
        f"std = {std_str}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    data_pg.write_text(text, encoding="utf-8")


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    import sys

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    import config

    if not args.raw_dir.exists():
        args.raw_dir = config.resolve_path(args.raw_dir)
    if args.output_dir is None:
        args.output_dir = project_root / "data" / "Pdata"
    elif not args.output_dir.exists():
        found = config.resolve_path(args.output_dir)
        if found.exists():
            args.output_dir = found

    pairs = find_image_mask_pairs(args.raw_dir)
    if not pairs:
        raise RuntimeError("No image/mask pairs found.")

    herlev_native = any(p[2] != "all" for p in pairs)
    print(f"Found {len(pairs)} image/mask pairs (herlev_native={herlev_native})")

    if args.classify_split_manifest is not None:
        print("Split source: classify split manifest")
        train_idx, val_idx, test_idx = split_from_classify_manifest(
            pairs, args.raw_dir, args.classify_split_manifest
        )
        split_protocol = "classify_manifest"
    elif args.align_classify_split:
        print("Split source: classify-aligned (3-class stratified holdout)")
        train_idx, val_idx, test_idx = classify_aligned_split(
            pairs,
            args.raw_dir,
            seed=args.seed,
            test_size=0.2,
            cv_pool_val_frac=args.cv_pool_val_frac,
        )
        split_protocol = "classify_aligned"
    else:
        print("Split source: legacy per-folder stratified (train/val/test ratios)")
        print("WARNING: This does NOT match New_Cervical_Cell_Classify_v4 splits.")
        train_idx, val_idx, test_idx = stratified_split(
            pairs, args.train_ratio, args.val_ratio, args.seed
        )
        split_protocol = "legacy_7folder_701020"

    print(f"Total split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    kwargs = dict(
        size=args.size,
        mask_scale=args.mask_scale,
        isbi=args.isbi,
        herlev_native=herlev_native,
        area_threshold=args.nucleus_area_threshold,
        raw_dir=args.raw_dir,
    )
    train_entries = save_split(
        pairs, train_idx, args.output_dir / "train", args.output_dir / "trainannot", **kwargs
    )
    val_entries = save_split(
        pairs, val_idx, args.output_dir / "val", args.output_dir / "valannot", **kwargs
    )
    test_entries = save_split(
        pairs, test_idx, args.output_dir / "test", args.output_dir / "testannot", **kwargs
    )

    pdata_index = {
        "protocol": split_protocol,
        "seed": args.seed,
        "raw_dir": str(args.raw_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "classify_split_manifest": (
            str(args.classify_split_manifest.resolve())
            if args.classify_split_manifest
            else None
        ),
        "n_train": len(train_entries),
        "n_val": len(val_entries),
        "n_test": len(test_entries),
        "splits": {
            "train": train_entries,
            "val": val_entries,
            "test": test_entries,
        },
        "note": (
            "pdata_name is the renamed file under Pdata/{split}/; "
            "rel_stem maps back to Herlev class_folder/stem for classify seg cache."
        ),
    }
    index_path = args.output_dir / "pdata_index.json"
    index_path.write_text(json.dumps(pdata_index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote ID map: {index_path}")

    stats = compute_dataset_stats(args.output_dir / "train")
    if stats:
        stats_path = args.output_dir / "dataset_stats.json"
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        write_stats_to_data_pg(stats, project_root)
        print("Updated datasets/data_PG.py mean/std from training set:")
        print("  mean =", stats["mean"])
        print("  std  =", stats["std"])

    print(f"Done. PGU-net data saved to: {args.output_dir}")
    print("Next: python train_PG.py --data-dir", args.output_dir)


if __name__ == "__main__":
    main()
