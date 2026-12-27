"""Evaluate frozen Herlev models on central focal planes from CCCID v2."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile


RELEASE = "https://zenodo.org/records/20807462"
LABELS = ("NILM", "LSIL", "HSIL")
CENTRAL_PLANE = 5
ARCHIVES = {
    "NILM": ("CCCID_V2_NILM.zip", "f376f20626c067a4660b43ec5180b8c8", 568),
    "LSIL": ("CCCID_V2_LSIL.zip", "6e2f6bf468addd80b698318d87c16123", 159),
    "HSIL": ("CCCID_V2_HSIL.zip", "ffd563a19b35e172e5052a6ffee7f44a", 161),
}


def verify_archive(path, expected_md5):
    with path.open("rb") as stream:
        actual_md5 = hashlib.file_digest(stream, "md5").hexdigest()
    if actual_md5 != expected_md5:
        raise ValueError(
            f"{path} does not match the Zenodo checksum. Replace it with the original ZIP."
        )


def prepare_archive(directory, record, download):
    name, expected_md5, _ = record
    path = directory / name
    if path.is_file() or not download:
        verify_archive(path, expected_md5)
    else:
        partial = path.with_suffix(".zip.part")
        print(f"Downloading {name}", flush=True)
        with urlopen(f"{RELEASE}/files/{name}?download=1", timeout=60) as response:
            with partial.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
        verify_archive(partial, expected_md5)
        partial.replace(path)
    print(f"Checksum verified: {name}", flush=True)
    return path


def central_members(archive, label):
    category_pattern = re.compile(rf"{label}_(?P<case>.+)_(?P<plane>\d+)", re.IGNORECASE)
    coordinate = r"\s*[+-]?\d+(?:\.\d+)?\s*"
    # The release also retains filenames such as 001_(3059,11012,0).jpeg.
    coordinate_pattern = re.compile(
        rf"(?P<case>[^()]+_\({coordinate},{coordinate}),\s*(?P<plane>\d+)\s*\)"
    )
    stacks = {}
    for member in sorted(archive.namelist()):
        path = PurePosixPath(member)
        if (
            path.suffix.lower() not in {".jpg", ".jpeg"}
            or "__MACOSX" in path.parts
            or path.name.startswith(".")
        ):
            continue
        match = category_pattern.fullmatch(path.stem) or coordinate_pattern.fullmatch(path.stem)
        if match is None:
            raise ValueError(f"Unexpected JPEG filename in the {label} archive: {member}")
        key = (path.parent, match["case"])
        plane = int(match["plane"])
        stack = stacks.setdefault(key, {})
        if plane not in range(11) or plane in stack:
            raise ValueError(f"Unexpected or duplicate focal plane: {member}")
        stack[plane] = member
    missing = [str(key) for key, stack in stacks.items() if CENTRAL_PLANE not in stack]
    if missing:
        raise ValueError(f"Missing focal plane {CENTRAL_PLANE} for {label}: {missing[:4]}")
    return [stack[CENTRAL_PLANE] for stack in stacks.values()]


def evaluate(args, archives, samples):
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    from herlev_revision_benchmark import (
        DEFAULT_PGU,
        METHODS,
        N_FOLDS,
        PGUSegmenter,
        classifier_inputs,
        ensemble_probability,
        find_expert_weights,
        load_classifiers,
        load_device,
        rgb_inputs,
    )

    device = load_device()
    cv_dir = find_expert_weights(args.expert_cv)
    pgu_weights = (args.pgu_weights or DEFAULT_PGU).resolve(strict=True)
    segmenter = PGUSegmenter(pgu_weights, device)
    models = {method: load_classifiers(cv_dir, method, device, N_FOLDS) for method in METHODS}
    all_scores = {method: [] for method in METHODS}

    with torch.inference_mode():
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start : start + args.batch_size]
            images = []
            for label, member in batch:
                with archives[label].open(member) as stream, Image.open(stream) as image:
                    images.append(image.convert("RGB"))
            rgb = rgb_inputs(images, device)
            masks = segmenter(images)
            for method, members in models.items():
                inputs = classifier_inputs(rgb, method, masks)
                scores = ensemble_probability(members, inputs)
                all_scores[method].append(scores.cpu().numpy())
            if start % (args.batch_size * 10) == 0 or start + len(batch) == len(samples):
                print(f"Processed {start + len(batch)}/{len(samples)} central planes", flush=True)

    truth = np.array([LABELS.index(label) for label, _ in samples])
    rows = []
    results = {}
    for method, batches in all_scores.items():
        probabilities = np.concatenate(batches)
        if probabilities.shape != (len(samples), len(LABELS)) or not np.isfinite(probabilities).all():
            raise RuntimeError(f"Invalid prediction probabilities for {method}.")
        predictions = probabilities.argmax(axis=1)
        results[method] = {
            "accuracy": float(accuracy_score(truth, predictions)),
            "macro_f1": float(f1_score(truth, predictions, average="macro", labels=[0, 1, 2])),
            "confusion_matrix": confusion_matrix(truth, predictions, labels=[0, 1, 2]).tolist(),
        }
        for (label, member), prediction, scores in zip(samples, predictions, probabilities):
            rows.append((member, label, method, LABELS[prediction], *scores.tolist()))

    summary = {
        "dataset": "CCCID v2.0, main release",
        "doi": "10.5281/zenodo.20807462",
        "focal_plane_index": CENTRAL_PLANE,
        "evaluation_unit": "one central image per annotated focal stack",
        "label_order": list(LABELS),
        "herlev_output_mapping": {"Normal": "NILM", "LSIL": "LSIL", "HSIL+": "HSIL"},
        "included_stacks": len(samples),
        "counts": {label: int((truth == index).sum()) for index, label in enumerate(LABELS)},
        "excluded_release_category": "SCC_Others",
        "ensemble_members_per_method": N_FOLDS,
        "device": torch.cuda.get_device_name(device),
        "expert_cv": str(cv_dir.resolve()),
        "pgu_checkpoint": str(pgu_weights),
        "results": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "cccid_external_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["archive_member", "true_label", "method", "prediction", "p_normal", "p_lsil", "p_hsil_plus"]
        )
        writer.writerows(rows)
    (args.out_dir / "cccid_external_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2))
    print(f"Finished CCCID external evaluation: {args.out_dir.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("prepare", "evaluate"))
    parser.add_argument("--archive-dir", type=Path, default=Path("external_cccid"))
    parser.add_argument("--out-dir", type=Path, default=Path("revision_remaining/cccid_external"))
    parser.add_argument("--expert-cv", type=Path)
    parser.add_argument("--pgu-weights", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    download = args.mode == "prepare"
    if download:
        args.archive_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=len(ARCHIVES)) as executor:
        futures = {
            label: executor.submit(prepare_archive, args.archive_dir, record, download)
            for label, record in ARCHIVES.items()
        }
        paths = {label: future.result() for label, future in futures.items()}

    with ExitStack() as stack:
        archives = {label: stack.enter_context(ZipFile(path)) for label, path in paths.items()}
        samples = []
        for label, archive in archives.items():
            members = central_members(archive, label)
            expected = ARCHIVES[label][2]
            if len(members) != expected:
                raise ValueError(f"{label}: found {len(members)} central planes, expected {expected}.")
            print(f"{label}: {len(members)} central planes", flush=True)
            samples.extend((label, member) for member in members)
        print(f"CCCID ready: {len(samples)} images at focal plane {CENTRAL_PLANE}", flush=True)
        if args.mode == "evaluate":
            evaluate(args, archives, samples)


if __name__ == "__main__":
    main()
