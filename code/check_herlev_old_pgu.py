"""Regenerate a PGU classification cache and compare it with the archived cache."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")


def cache_pairs(manifest):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    pairs = []
    seen = set()
    for split in SPLITS:
        for record in data[split]:
            image_id = record["rel_image"]
            relative = Path(image_id).with_suffix(".pt")
            if relative.is_absolute() or ".." in relative.parts or relative in seen:
                raise ValueError(f"Invalid or duplicate image in {manifest}: {image_id}")
            seen.add(relative)
            pairs.append((split, image_id, relative))
    if any(not data[split] for split in SPLITS):
        raise ValueError(f"Expected train, val and test images in {manifest}.")
    return pairs


def require_masks(directory, pairs):
    missing = [str(relative) for _, _, relative in pairs if not (directory / relative).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{directory}: missing {len(missing)} cache tensors. First examples: {missing[:3]}"
        )


def compare_masks(old_cache, candidate_cache, pairs, destination):
    import numpy as np
    import torch

    counts = {
        split: {"images": 0, "exact_masks": 0, "shape_mismatches": 0, "different_pixels": 0, "compared_pixels": 0}
        for split in SPLITS
    }
    with (destination / "comparison_per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "split", "image_id", "status", "old_shape", "candidate_shape", "different_pixels", "compared_pixels"
        ])
        for split, image_id, relative in pairs:
            old = torch.load(old_cache / relative, map_location="cpu", weights_only=True).detach().numpy()
            new = torch.load(candidate_cache / relative, map_location="cpu", weights_only=True).detach().numpy()
            if any(mask.ndim != 3 or mask.shape[0] != 3 for mask in (old, new)):
                raise ValueError(f"Expected three-channel C×H×W masks for {image_id}")
            row = counts[split]
            row["images"] += 1
            if old.shape != new.shape:
                row["shape_mismatches"] += 1
                writer.writerow([split, image_id, "shape_mismatch", old.shape, new.shape, "", ""])
                continue
            different = int(np.count_nonzero(np.any(old != new, axis=0)))
            pixels = int(old.shape[1] * old.shape[2])
            row["exact_masks"] += int(different == 0)
            row["different_pixels"] += different
            row["compared_pixels"] += pixels
            status = "different" if different else "exact"
            writer.writerow([split, image_id, status, old.shape, new.shape, different, pixels])

    counts["all"] = {key: sum(counts[split][key] for split in SPLITS) for key in counts["train"]}
    for row in counts.values():
        pixels = row["compared_pixels"]
        row["pixel_agreement"] = 1 - row["different_pixels"] / pixels if pixels else None
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pgu_root = ROOT / "pgu_net"
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--old-cache", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=pgu_root / "data/Pdata")
    parser.add_argument("--manifest", type=Path, default=ROOT.parent / "results/evaluation/splits/classify_split_manifest.json")
    parser.add_argument("--out-root", type=Path, default=ROOT / "revision_remaining/old_pgu_check")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input-size", type=int)
    args = parser.parse_args()

    weights = args.weights.resolve(strict=True)
    old_cache = args.old_cache.resolve(strict=True)
    data_dir = args.data_dir.resolve(strict=True)
    manifest = args.manifest.resolve(strict=True)
    pdata_index = (data_dir / "pdata_index.json").resolve(strict=True)
    pairs = cache_pairs(manifest)
    require_masks(old_cache, pairs)
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix=f"{weights.stem}_", dir=out_root))
    predicted_masks = destination / "predicted_masks"
    candidate_cache = destination / "candidate_cache"
    # The legacy predictor searches for a same-named directory when the supplied path is absent.
    predicted_masks.mkdir()
    candidate_cache.mkdir()
    print(f"Output directory: {destination}", flush=True)
    print(f"PGU weights: {weights} (SHA-256 {digest})", flush=True)
    predict = [
        sys.executable, "-u", "predict.py", "--data-dir", str(data_dir), "--weights", str(weights),
        "--split", "all", "--for-cls", "--device", args.device, "--output-dir", str(predicted_masks),
    ]
    if args.input_size is not None:
        predict.extend(["--input-size", str(args.input_size)])
    subprocess.run(predict, cwd=pgu_root, check=True)
    if not (predicted_masks / "class_mapping.json").is_file():
        raise FileNotFoundError(f"PGU predictions were not written to {predicted_masks}")
    convert = [
        sys.executable, "-u", "-m", "cervical_cell_classify.precompute_pgu_segmentation",
        "--pred-root", str(predicted_masks), "--pdata-index", str(pdata_index), "--cache-root", str(candidate_cache),
    ]
    subprocess.run(convert, cwd=ROOT, check=True)
    require_masks(candidate_cache, pairs)
    results = compare_masks(old_cache, candidate_cache, pairs, destination)
    summary = {
        "weights": str(weights),
        "weights_sha256": digest,
        "device": args.device,
        "input_size_override": args.input_size,
        "old_cache": str(old_cache),
        "candidate_cache": str(candidate_cache),
        "manifest": str(manifest),
        "pdata_index": str(pdata_index),
        "predict_command": predict,
        "cache_conversion_command": convert,
        "results": results,
    }
    (destination / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2), flush=True)
    print(f"Comparison finished: {destination / 'comparison_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
