"""Compare ordinary 15-epoch fine-tuning with SWA on the same Herlev training trajectory."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from export_herlev_revision_predictions import (
    CLASS_LABELS,
    N_FOLDS,
    REGION_GRAY,
    bootstrap_confusions,
    load_test_split,
    macro_f1,
    wilson,
    write_predictions,
)


SEED = 42
EPOCHS = 15
LEARNING_RATE = 1e-5
BATCH_SIZE = 32
BRANCHES = ("finetune_last", "finetune_swa")
EXPERT_CACHE = Path("../seg_cache/expert")
EXPERT_CV = Path("../checkpoints/expert")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("../results/evaluation/splits/classify_split_manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/Herlev/images"))
    parser.add_argument("--seg-cache", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("revision_swa_matched_s42"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


def locate_input_dir(explicit, default, option, archive_name, search_root):
    # These path helpers live here so the first-release prediction exporter works too.
    if explicit is not None:
        if not explicit.is_dir():
            raise FileNotFoundError(f"{option} requires an existing directory: {explicit}")
        return explicit.resolve()

    if default.is_dir():
        return default.resolve()

    # The folders for masks and classifiers can both be called "expert".
    raise FileNotFoundError(f"Missing {default}. Set {option} to the extracted directory.")


def check_expert_cache(cache_dir, image_ids):
    paths = [cache_dir / Path(image_id).with_suffix(".pt") for image_id in image_ids]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)}/{len(paths)} expert masks in {cache_dir}; first missing: {missing[0]}. "
            "Set --seg-cache to the complete original seg_cache_herlev directory."
        )


def load_cv_pool(manifest, data_root, test_ids):
    rows = manifest["cv_pool"]
    image_ids = [row["rel_image"] for row in rows]
    labels = [row["merged_label"] for row in rows]
    if len(image_ids) != 733 or len(set(image_ids)) != 733 or set(image_ids).intersection(test_ids):
        raise ValueError("Expected 733 distinct CV images disjoint from the fixed test set.")
    if set(labels) != {0, 1, 2}:
        raise ValueError("The original CV pool must contain all three classes.")
    paths = []
    for image_id in image_ids:
        relative = Path(image_id)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid CV image ID: {image_id}")
        path = data_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(str(path))
    return image_ids, paths, labels


def train_fold(base_path, settings, output, device, train_loader, calibration_loader):
    import torch
    from torch.optim.swa_utils import update_bn

    from cervical_cell_classify.herlev_swa import load_state_dict_flexible, run_swa_squeeze
    from herlev_cv_eval import build_model
    from train_baseline import FocalLoss, set_global_seed

    if output.exists():
        checkpoint = torch.load(output, map_location="cpu", weights_only=True)
        if checkpoint.get("settings") != settings or set(checkpoint.get("weights", {})) != set(BRANCHES):
            raise ValueError(f"Different run settings in {output}; choose a new --out-dir.")
        print(f"Reusing completed fold {settings['fold']}: {output}", flush=True)
        return

    final_model = build_model(REGION_GRAY).to(device)
    load_state_dict_flexible(final_model, str(base_path), device)
    averaged = run_swa_squeeze(
        final_model, train_loader, device, epochs=EPOCHS, lr=LEARNING_RATE, criterion=FocalLoss()
    )
    swa_model = averaged.module
    # The legacy SWA helper refreshes SWA BN using the training loader. Reset and
    # refresh the buffers of both endpoints with the same deterministic CV loader.
    for model in (final_model, swa_model):
        set_global_seed(settings["fold_seed"])
        update_bn(calibration_loader, model, device=device)
    weights = {
        name: {key: value.detach().cpu() for key, value in model.state_dict().items()}
        for name, model in zip(BRANCHES, (final_model, swa_model))
    }
    temporary = output.with_suffix(".tmp")
    torch.save({"settings": settings, "weights": weights}, temporary)
    temporary.replace(output)


def ensemble_predictions(checkpoint_paths, test_loader, test_paths, truth, device):
    import torch

    from herlev_cv_eval import build_model

    fold_scores = {name: [] for name in BRANCHES}
    model = build_model(REGION_GRAY).to(device).eval()
    with torch.inference_mode():
        for path in checkpoint_paths:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            for name in BRANCHES:
                model.load_state_dict(checkpoint["weights"][name], strict=True)
                seen, labels, scores = [], [], []
                for images, targets, _, image_paths in test_loader:
                    prediction = model(images.to(device)).softmax(dim=1).cpu()
                    scores.append(prediction)
                    seen.extend(image_paths)
                    labels.extend(targets.tolist())
                if seen != test_paths or labels != truth.tolist():
                    raise RuntimeError("Test data do not match the manifest order and labels.")
                fold_scores[name].append(torch.cat(scores))
    results = {name: torch.stack(scores).mean(dim=0).numpy() for name, scores in fold_scores.items()}
    if any(not np.isfinite(scores).all() for scores in results.values()):
        raise RuntimeError("The fine-tuned ensembles produced invalid probabilities.")
    return results


def summarize(truth, probabilities):
    predicted = np.column_stack([probabilities[name].argmax(axis=1) for name in BRANCHES])
    correct = predicted == truth[:, None]
    n = len(truth)
    n_classes = len(CLASS_LABELS)
    confusions = [np.bincount(n_classes * truth + predicted[:, i], minlength=n_classes**2).reshape(n_classes, n_classes)
                  for i in range(len(BRANCHES))]
    boot = bootstrap_confusions(truth, predicted, n_reps=10000, seed=2026)
    accuracy = np.trace(boot, axis1=-2, axis2=-1) / n
    f1 = macro_f1(boot)
    gained = int((correct[:, 1] & ~correct[:, 0]).sum())
    lost = int((correct[:, 0] & ~correct[:, 1]).sum())
    discordant = gained + lost
    p_value = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1)) / 2**discordant)
    return {
        "n_test": n,
        "class_labels": CLASS_LABELS,
        "seed": SEED,
        "n_folds": N_FOLDS,
        "epochs_per_fold": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "bn_calibration": "Same 733 CV images for both branches, unaugmented and in manifest order.",
        "methods": {
            name: {
                "correct": int(correct[:, i].sum()),
                "accuracy": float(correct[:, i].mean()),
                "accuracy_wilson_95ci": wilson(int(correct[:, i].sum()), n),
                "macro_f1": float(macro_f1(confusions[i])),
                "confusion_matrix": confusions[i].tolist(),
            } for i, name in enumerate(BRANCHES)
        },
        "swa_minus_last": {
            "swa_correct_last_wrong": gained,
            "swa_wrong_last_correct": lost,
            "mcnemar_exact_two_sided_p": p_value,
            "accuracy_difference": (gained - lost) / n,
            "accuracy_difference_paired_95ci": np.quantile(accuracy[:, 1] - accuracy[:, 0], [0.025, 0.975]).tolist(),
            "macro_f1_difference": float(macro_f1(confusions[1]) - macro_f1(confusions[0])),
            "macro_f1_difference_paired_95ci": np.quantile(f1[:, 1] - f1[:, 0], [0.025, 0.975]).tolist(),
            "bootstrap": "10000 paired resamples, stratified by true class; seed 2026.",
        },
    }


def main():
    args = parse_args()

    import torch

    from herlev_cv_eval import build_cv_pool_train_loader, build_test_loader
    from train_baseline import set_global_seed

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    args.data_root = args.data_root.resolve(strict=True)
    search_root = Path(__file__).resolve().parent.parent
    args.seg_cache = locate_input_dir(args.seg_cache, EXPERT_CACHE, "--seg-cache", "seg_cache.zip", search_root)
    args.checkpoint_dir = locate_input_dir(
        args.checkpoint_dir, EXPERT_CV, "--checkpoint-dir", "checkpoints_herlev_cv.zip", search_root
    )
    test_ids, test_paths, truth = load_test_split(args.manifest, args.data_root)
    manifest_bytes = args.manifest.read_bytes()
    cv_ids, cv_paths, cv_labels = load_cv_pool(json.loads(manifest_bytes), args.data_root, test_ids)
    check_expert_cache(args.seg_cache, cv_ids + test_ids)
    source_paths = [args.checkpoint_dir / REGION_GRAY / f"fold{fold}.pth" for fold in range(N_FOLDS)]
    for path in source_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    root, cache = str(args.data_root), str(args.seg_cache)
    calibration_loader = build_test_loader(REGION_GRAY, cv_paths, cv_labels, root, cache, BATCH_SIZE)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = []
    for fold, source in enumerate(source_paths):
        fold_seed = SEED + fold * 997
        set_global_seed(fold_seed)
        train_loader = build_cv_pool_train_loader(REGION_GRAY, cv_paths, cv_labels, root, cache, BATCH_SIZE, fold_seed)
        info = {
            "fold": fold, "fold_seed": fold_seed, "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "source": str(source.resolve()), "source_mtime_ns": source.stat().st_mtime_ns,
            "data_root": root, "seg_cache": cache, "device": args.device,
        }
        output = args.out_dir / f"fold{fold}_matched.pth"
        print(f"Fold {fold + 1}/{N_FOLDS} | {EPOCHS} epochs | {source}", flush=True)
        train_fold(source, info, output, args.device, train_loader, calibration_loader)
        checkpoints.append(output)

    test_loader = build_test_loader(REGION_GRAY, test_paths, truth.tolist(), root, cache, BATCH_SIZE)
    probabilities = ensemble_predictions(checkpoints, test_loader, test_paths, truth, args.device)
    statistics = summarize(truth, probabilities)
    write_predictions(args.out_dir / "matched_swa_predictions.csv", test_ids, truth, probabilities)
    (args.out_dir / "matched_swa_statistics.json").write_text(json.dumps(statistics, indent=2) + "\n", encoding="utf-8")
    for name, row in statistics["methods"].items():
        print(f"{name}: {row['correct']}/{len(truth)} | macro-F1 {row['macro_f1']:.4f}")
    print(f"Saved matched comparisons to {args.out_dir.resolve()}.")


if __name__ == "__main__":
    main()
