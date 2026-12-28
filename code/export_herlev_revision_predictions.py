"""Export reproducible, paired seed-42 predictions for the Herlev expert-mask experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


CLASS_LABELS = ("Normal", "LSIL", "HSIL+")
CLASS_COUNTS = (49, 36, 99)
N_TEST = sum(CLASS_COUNTS)
N_FOLDS = 5
REGION_GRAY = "resnet_rgb_seg_gray"
EXPERT_CACHE = Path("../seg_cache/expert")
EXPERT_CV = Path("../checkpoints/expert")
EXPERT_SWA = Path("../checkpoints/expert_swa")
METHODS = {
    "rgb": ("resnet_rgb", False, 159),
    "one_hot": ("resnet_rgb_seg", False, 162),
    "region_gray": (REGION_GRAY, False, 168),
    "original_swa": (REGION_GRAY, True, 169),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("../results/evaluation/splits/classify_split_manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/Herlev/images"))
    parser.add_argument("--seg-cache", type=Path, help=f"Extracted expert-mask cache (default: {EXPERT_CACHE}).")
    parser.add_argument("--checkpoint-dir", type=Path, help=f"Extracted expert CV checkpoints (default: {EXPERT_CV}).")
    parser.add_argument("--swa-dir", type=Path, help=f"Extracted expert SWA checkpoints (default: {EXPERT_SWA}).")
    parser.add_argument("--out-dir", type=Path, default=Path("revision_expert_s42"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def locate_input_dir(explicit, default, option, archive_name, search_root):
    if explicit is not None:
        if not explicit.is_dir():
            raise FileNotFoundError(f"{option} requires an existing directory: {explicit}")
        return explicit.resolve()

    if default.is_dir():
        return default.resolve()

    # The folders for masks and classifiers can both be called "expert".
    raise FileNotFoundError(f"Missing {default}. Set {option} to the extracted directory.")


def check_expert_cache(cache_dir, image_ids):
    missing = []
    for image_id in image_ids:
        path = cache_dir / Path(image_id).with_suffix(".pt")
        if not path.is_file():
            missing.append(path)
    if missing:
        raise FileNotFoundError(
            f"Expert cache at {cache_dir} is missing {len(missing)}/{len(image_ids)} test masks. "
            f"For example: {missing[0]}. Set --seg-cache to the original seg_cache_herlev directory."
        )


def load_test_split(manifest_path, data_root):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["test"]
    ids = [row["rel_image"] for row in rows]
    truth = np.asarray([row["merged_label"] for row in rows], dtype=np.int64)
    if manifest["seed"] != 42 or len(set(ids)) != N_TEST or len(ids) != N_TEST:
        raise ValueError("Expected the original seed-42 test manifest with 184 unique images.")
    if np.any((truth < 0) | (truth >= len(CLASS_LABELS))) or tuple(np.bincount(truth, minlength=3)) != CLASS_COUNTS:
        raise ValueError("Unexpected test label counts in the original split manifest.")
    if set(ids).intersection(row["rel_image"] for row in manifest["cv_pool"]):
        raise ValueError("Some test images also appear in the CV pool.")
    paths = []
    for image_id in ids:
        relpath = Path(image_id)
        if relpath.is_absolute() or ".." in relpath.parts:
            raise ValueError(f"Expected a relative Herlev image ID: {image_id}")
        path = data_root / relpath
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(str(path))
    return ids, paths, truth


def archived_fold_counts(cv_dir, swa_dir):
    cv = json.loads((Path(__file__).resolve().parents[1] / "results/expert_ensemble.json").read_text(encoding="utf-8"))
    swa = json.loads((Path(__file__).resolve().parents[1] / "results/expert_gray_swa.json").read_text(encoding="utf-8"))
    if cv["ensemble"] != "prob_avg" or swa["seg_source"] != "expert":
        raise ValueError("Supply the expert-mask probability-averaged checkpoint folders.")
    if any(data["seed"] != 42 or data["n_test"] != N_TEST for data in (cv, swa)):
        raise ValueError("Archives must be the original seed-42 expert-mask test results.")
    counts = {}
    for name, (method, is_swa, expected_correct) in METHODS.items():
        if is_swa:
            fold_acc = [row["fold_swa_test_acc"] for row in sorted(swa["per_fold_swa"], key=lambda row: row["fold"])]
            ensemble_acc = swa["ensemble_swa_test_acc"]
        else:
            fold_acc = cv["methods"][method]["fold_test_acc"]
            ensemble_acc = cv["methods"][method]["ensemble_test_acc"]
        if len(fold_acc) != N_FOLDS or round(N_TEST * ensemble_acc) != expected_correct:
            raise ValueError(f"The archived {name} result differs from the paper's seed-42 result.")
        counts[name] = [round(N_TEST * accuracy) for accuracy in fold_acc]
    return counts


def infer(args, method, is_swa, paths, truth):
    import torch

    from cervical_cell_classify.herlev_swa import load_state_dict_flexible
    from herlev_cv_eval import build_model, build_test_loader

    checkpoint_dir = args.swa_dir if is_swa else args.checkpoint_dir
    suffix = "_swa" if is_swa else ""
    models = []
    for fold in range(N_FOLDS):
        path = checkpoint_dir / method / f"fold{fold}{suffix}.pth"
        if not path.is_file():
            raise FileNotFoundError(path)
        model = build_model(method).to(args.device)
        load_state_dict_flexible(model, str(path), args.device)
        models.append(model.eval())

    loader = build_test_loader(method, paths, truth.tolist(), str(args.data_root), str(args.seg_cache), args.batch_size)
    fold_correct = np.zeros(N_FOLDS, dtype=np.int64)
    seen_paths, scores = [], []
    with torch.inference_mode():
        for images, labels, _, batch_paths in loader:
            images = images.to(args.device)
            labels = labels.to(args.device)
            logits = torch.stack([model(images) for model in models])
            fold_correct += (logits.argmax(dim=2) == labels).sum(dim=1).cpu().numpy()
            probabilities = logits.softmax(dim=2).mean(dim=0)
            seen_paths.extend(batch_paths)
            scores.append(probabilities.cpu().numpy())
    if seen_paths != paths:
        raise RuntimeError("Inference returned a different image order from the test manifest.")
    scores = np.concatenate(scores)
    if not np.isfinite(scores).all():
        raise RuntimeError(f"Invalid ensemble probabilities for {method}.")
    return scores, fold_correct.tolist()


def macro_f1(confusion):
    true_positives = np.diagonal(confusion, axis1=-2, axis2=-1)
    denominator = confusion.sum(axis=-2) + confusion.sum(axis=-1)
    class_f1 = np.divide(2 * true_positives, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0)
    return class_f1.mean(axis=-1)


def wilson(correct, n):
    z = 1.959963984540054
    p = correct / n
    denominator = 1 + z**2 / n
    midpoint = (p + z**2 / (2 * n)) / denominator
    radius = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator
    return [max(0.0, midpoint - radius), min(1.0, midpoint + radius)]


def bootstrap_confusions(truth, predicted, n_reps, seed):
    """Use the same resampled image indices for all methods, within each true class."""
    rng = np.random.default_rng(seed)
    n_classes = len(CLASS_LABELS)
    confusions = np.empty((n_reps, predicted.shape[1], n_classes, n_classes), dtype=np.int64)
    for true_label in range(n_classes):
        eligible = np.flatnonzero(truth == true_label)
        draws = rng.choice(eligible, size=(n_reps, len(eligible)), replace=True)
        for method in range(predicted.shape[1]):
            sampled = predicted[draws, method]
            for predicted_label in range(n_classes):
                confusions[:, method, true_label, predicted_label] = (sampled == predicted_label).sum(axis=1)
    return confusions


def compute_statistics(truth, probabilities, fold_results):
    names = list(probabilities)
    predicted = np.stack([probabilities[name].argmax(axis=1) for name in names], axis=1)
    matches = predicted == truth[:, None]
    n_bootstrap, bootstrap_seed = 10000, 2026
    boot = bootstrap_confusions(truth, predicted, n_bootstrap, bootstrap_seed)
    boot_acc = np.trace(boot, axis1=-2, axis2=-1) / len(truth)
    boot_f1 = macro_f1(boot)
    methods = {}
    for i, name in enumerate(names):
        confusion = np.bincount(3 * truth + predicted[:, i], minlength=9).reshape(3, 3)
        correct = int(matches[:, i].sum())
        methods[name] = {
            "correct": correct,
            "fold_correct": fold_results[name],
            "accuracy": correct / len(truth),
            "accuracy_wilson_95ci": wilson(correct, len(truth)),
            "macro_f1": float(macro_f1(confusion)),
            "macro_f1_bootstrap_95ci": np.quantile(boot_f1[:, i], [0.025, 0.975]).tolist(),
            "confusion_matrix": confusion.tolist(),
        }

    comparisons = []
    for new, reference in (("region_gray", "one_hot"), ("original_swa", "region_gray")):
        i, j = names.index(new), names.index(reference)
        gained = int((matches[:, i] & ~matches[:, j]).sum())
        lost = int((~matches[:, i] & matches[:, j]).sum())
        discordant = gained + lost
        exact_p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1)) / 2**discordant)
        comparisons.append({
            "method": new,
            "reference": reference,
            "new_correct_reference_wrong": gained,
            "new_wrong_reference_correct": lost,
            "mcnemar_exact_two_sided_p": exact_p,
            "accuracy_difference": (gained - lost) / len(truth),
            "accuracy_difference_paired_95ci": np.quantile(boot_acc[:, i] - boot_acc[:, j], [0.025, 0.975]).tolist(),
            "macro_f1_difference": methods[new]["macro_f1"] - methods[reference]["macro_f1"],
            "macro_f1_difference_paired_95ci": np.quantile(boot_f1[:, i] - boot_f1[:, j], [0.025, 0.975]).tolist(),
        })
    return {
        "n_test": len(truth),
        "split_seed": 42,
        "class_labels": CLASS_LABELS,
        "resampling_unit": "test image, stratified by true class",
        "bootstrap_reps": n_bootstrap,
        "bootstrap_seed": bootstrap_seed,
        "original_swa_definition": "Original additional training plus weight averaging; matched fine-tuning is a separate experiment.",
        "methods": methods,
        "comparisons": comparisons,
    }


def write_predictions(path, image_ids, truth, probabilities):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "true_label", "method", "predicted_label", "prob_normal", "prob_lsil", "prob_hsil_plus"])
        for method, scores in probabilities.items():
            for image_id, target, row in zip(image_ids, truth, scores):
                writer.writerow([image_id, CLASS_LABELS[target], method, CLASS_LABELS[row.argmax()], *row.tolist()])


def main():
    args = parse_args()
    args.data_root = args.data_root.resolve(strict=True)
    image_ids, paths, truth = load_test_split(args.manifest, args.data_root)
    search_root = Path(__file__).resolve().parent.parent
    args.seg_cache = locate_input_dir(args.seg_cache, EXPERT_CACHE, "--seg-cache", "seg_cache.zip", search_root)
    check_expert_cache(args.seg_cache, image_ids)
    args.checkpoint_dir = locate_input_dir(
        args.checkpoint_dir, EXPERT_CV, "--checkpoint-dir", "checkpoints_herlev_cv.zip", search_root
    )
    args.swa_dir = locate_input_dir(
        args.swa_dir, EXPERT_SWA, "--swa-dir", "checkpoints_herlev_gray_fold_swa.zip", search_root
    )
    print(f"Expert mask cache: {args.seg_cache}", flush=True)
    reference_folds = archived_fold_counts(args.checkpoint_dir, args.swa_dir)
    probabilities, fold_results = {}, {}
    for name, (method, is_swa, expected_correct) in METHODS.items():
        print(f"Evaluating {name} on {args.device}...", flush=True)
        scores, counts = infer(args, method, is_swa, paths, truth)
        correct = int((scores.argmax(axis=1) == truth).sum())
        print(f"{name}: ensemble {correct}/{N_TEST} | folds {counts}", flush=True)
        if counts != reference_folds[name] or correct != expected_correct:
            raise RuntimeError(
                f"{name} does not reproduce the archived counts: expected ensemble {expected_correct}/{N_TEST} "
                f"and folds {reference_folds[name]}; got {correct}/{N_TEST} and {counts}. Check the split and checkpoints."
            )
        probabilities[name], fold_results[name] = scores, counts
    stats = compute_statistics(truth, probabilities, fold_results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(args.out_dir / "expert_seed42_predictions.csv", image_ids, truth, probabilities)
    (args.out_dir / "expert_seed42_statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Saved predictions and statistics to {args.out_dir.resolve()}.")


if __name__ == "__main__":
    main()
