"""Run only the remaining Herlev reviewer experiments on the fixed split."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import export_herlev_revision_predictions as expert
import run_herlev_matched_swa as matched


SPLIT_SEED = 42
BASE_METHODS = ("one_hot", "region_gray")
SWA_METHODS = ("finetune_last", "finetune_swa")
MEAN_METHOD = "region_mean"
LABELS = expert.CLASS_LABELS
N_CLASSES = len(LABELS)
N_FOLDS = expert.N_FOLDS


class RegionMeanTransform:
    """Keep each mask and its mean luminance while flattening spatial variation."""

    def __init__(self, original):
        self.original = original

    def __call__(self, image, masks):
        from cervical_cell_classify.seg_region_gray import rgb_to_luminance

        rgb, masks = self.original(image, masks)
        luminance = rgb_to_luminance(rgb).unsqueeze(0)
        area = masks.sum(dim=(1, 2), keepdim=True).clamp_min(1)
        region_mean = (masks * luminance).sum(dim=(1, 2), keepdim=True) / area
        return rgb, masks * region_mean


class TrainingProgress:
    def __init__(self, loader):
        self.loader = loader
        self.epoch = 0

    def __iter__(self):
        self.epoch += 1
        if self.epoch == 1 or self.epoch % 5 == 0:
            print(f"  Validating epoch {self.epoch}", flush=True)
        return iter(self.loader)


def region_representation(method):
    return "gray" if method == "region_gray" else "onehot"


def configure_transform(loader, method):
    if method == MEAN_METHOD:
        loader.dataset.transform = RegionMeanTransform(loader.dataset.transform)
    return loader


def write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_reference(path, ids, truth, methods, expected_counts=None):
    records = {method: {} for method in methods}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["method"] not in records:
                continue
            group = records[row["method"]]
            if row["image_id"] in group:
                raise ValueError(f"Duplicate image {row['image_id']} for {row['method']} in {path}")
            group[row["image_id"]] = (
                row["true_label"], [float(row[key]) for key in ("prob_normal", "prob_lsil", "prob_hsil_plus")]
            )
    result = {}
    for method, group in records.items():
        if set(group) != set(ids) or any(group[key][0] != LABELS[y] for key, y in zip(ids, truth)):
            raise ValueError(f"Predictions in {path} do not match the test manifest for {method}.")
        result[method] = np.array([group[key][1] for key in ids])
        if not np.isfinite(result[method]).all():
            raise ValueError(f"Invalid probabilities in {path} for {method}.")
        if expected_counts is not None and (result[method].argmax(axis=1) == truth).sum() != expected_counts[method]:
            raise ValueError(f"The seed-42 prediction counts do not match the archived result for {method}.")
    return result


def summarize(truth, probabilities, contrasts):
    names = list(probabilities)
    prediction = np.column_stack([probabilities[name].argmax(axis=1) for name in names])
    correct = prediction == truth[:, None]
    n = len(truth)
    measures = {}
    for idx, name in enumerate(names):
        cm = np.bincount(N_CLASSES * truth + prediction[:, idx], minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)
        hits = int(correct[:, idx].sum())
        measures[name] = {
            "correct": hits, "accuracy": hits / n, "accuracy_wilson_95ci": expert.wilson(hits, n),
            "macro_f1": float(expert.macro_f1(cm)), "confusion_matrix": cm.tolist(),
        }
    comparisons = {}
    if contrasts:
        boot = expert.bootstrap_confusions(truth, prediction, n_reps=10000, seed=2026)
        boot_accuracy = np.trace(boot, axis1=-2, axis2=-1) / n
        boot_f1 = expert.macro_f1(boot)
        for candidate, reference in contrasts:
            i, j = names.index(candidate), names.index(reference)
            gained = int((correct[:, i] & ~correct[:, j]).sum())
            lost = int((~correct[:, i] & correct[:, j]).sum())
            discordant = gained + lost
            p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1)) / 2**discordant)
            comparisons[f"{candidate}_vs_{reference}"] = {
                "gained": gained, "lost": lost, "mcnemar_exact_two_sided_p": p,
                "accuracy_difference": (gained - lost) / n,
                "accuracy_difference_paired_95ci": np.quantile(boot_accuracy[:, i] - boot_accuracy[:, j], [0.025, 0.975]).tolist(),
                "macro_f1_difference": measures[candidate]["macro_f1"] - measures[reference]["macro_f1"],
                "macro_f1_difference_paired_95ci": np.quantile(boot_f1[:, i] - boot_f1[:, j], [0.025, 0.975]).tolist(),
            }
    return {"n_test": n, "class_labels": LABELS, "methods": measures, "comparisons": comparisons}


class RevisionRun:
    def __init__(self, args):
        from sklearn.model_selection import StratifiedKFold

        self.args = args
        self.root = str(args.data_root.resolve(strict=True))
        self.ids, self.test_paths, self.truth = expert.load_test_split(args.manifest, Path(self.root))
        manifest = args.manifest.read_bytes()
        self.manifest_hash = hashlib.sha256(manifest).hexdigest()
        self.cv_ids, self.cv_paths, self.cv_labels = matched.load_cv_pool(json.loads(manifest), Path(self.root), self.ids)
        splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
        self.folds = list(splitter.split(self.cv_paths, self.cv_labels))
        self.args.out_dir.mkdir(parents=True, exist_ok=True)

    def save_results(self, destination, probabilities, contrasts):
        destination.mkdir(parents=True, exist_ok=True)
        stats = summarize(self.truth, probabilities, contrasts)
        expert.write_predictions(destination / "predictions.csv", self.ids, self.truth, probabilities)
        write_json(destination / "statistics.json", stats)
        for name, row in stats["methods"].items():
            print(f"{name}: {row['correct']}/{len(self.truth)} | macro-F1 {row['macro_f1']:.4f}", flush=True)
        return stats

    def train_cv(self, method, train_seed, cache, directory):
        from cervical_cell_classify.dataset_herlev import build_herlev_dataloaders
        from train_baseline import set_global_seed
        from train_herlev_cv import BATCH_SIZE, EPOCHS, IN_CH_SEG, LR, train_fold_baseline

        directory.mkdir(parents=True, exist_ok=True)
        settings = {
            "method": method, "train_seed": train_seed, "split_seed": SPLIT_SEED,
            "manifest_sha256": self.manifest_hash, "data_root": self.root, "seg_cache": str(cache),
            "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LR, "device": self.args.device,
        }
        settings_path = directory / "settings.json"
        if settings_path.exists():
            if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
                raise ValueError(f"Different training settings in {directory}; use a new --out-dir.")
        else:
            write_json(settings_path, settings)

        paths = []
        for fold, (train, val) in enumerate(self.folds):
            checkpoint = directory / f"fold{fold}.pth"
            paths.append(checkpoint)
            if checkpoint.is_file():
                print(f"Reusing {checkpoint}", flush=True)
                continue
            fold_seed = train_seed + 997 * fold
            set_global_seed(fold_seed)
            train_loader, val_loader = build_herlev_dataloaders(
                [self.cv_paths[i] for i in train], [self.cv_labels[i] for i in train],
                [self.cv_paths[i] for i in val], [self.cv_labels[i] for i in val],
                self.root, str(cache), BATCH_SIZE, 3, channel_perm_augment=False,
                use_seg_channels=True, seg_repr=region_representation(method), dataloader_seed=fold_seed,
            )
            configure_transform(train_loader, method)
            configure_transform(val_loader, method)
            print(f"{method}, seed {train_seed}, fold {fold + 1}/{N_FOLDS}: {len(train)} train / {len(val)} val", flush=True)
            temporary = checkpoint.with_suffix(".partial")
            summary = train_fold_baseline(
                train_loader, TrainingProgress(val_loader), IN_CH_SEG, EPOCHS, LR, self.args.device, str(temporary)
            )
            temporary.replace(checkpoint)
            print(f"  {summary}", flush=True)
        return paths

    def predict(self, method, cache, weights):
        import torch

        from cervical_cell_classify.dataset_herlev import build_herlev_eval_loader
        from cervical_cell_classify.herlev_swa import load_state_dict_flexible
        from herlev_cv_eval import build_model
        from train_herlev_cv import BATCH_SIZE

        loader = build_herlev_eval_loader(
            self.test_paths, self.truth.tolist(), self.root, str(cache), BATCH_SIZE, 3,
            channel_perm_augment=False, use_seg_channels=True, seg_repr=region_representation(method),
        )
        configure_transform(loader, method)
        model = build_model(expert.REGION_GRAY).to(self.args.device).eval()
        folds = []
        with torch.inference_mode():
            for weight in weights:
                load_state_dict_flexible(model, str(weight), self.args.device)
                seen = []
                scores = []
                for inputs, _, _, paths in loader:
                    scores.append(model(inputs.to(self.args.device)).softmax(1).cpu().numpy())
                    seen.extend(paths)
                if seen != self.test_paths:
                    raise RuntimeError("Test data order differs from the manifest.")
                folds.append(np.concatenate(scores))
        result = np.mean(folds, axis=0)
        if not np.isfinite(result).all():
            raise RuntimeError(f"Nonfinite test probabilities for {method}.")
        return result

    def matched_swa(self, seed, cache, weights, directory):
        from herlev_cv_eval import build_cv_pool_train_loader, build_test_loader
        from train_baseline import set_global_seed

        loader_args = (expert.REGION_GRAY, self.cv_paths, self.cv_labels, self.root, str(cache), matched.BATCH_SIZE)
        bn_loader = build_test_loader(*loader_args)
        directory.mkdir(parents=True, exist_ok=True)
        outputs = []
        for fold, source in enumerate(weights):
            fold_seed = seed + 997 * fold
            set_global_seed(fold_seed)
            loader = build_cv_pool_train_loader(*loader_args, fold_seed)
            settings = {
                "fold": fold, "fold_seed": fold_seed, "manifest_sha256": self.manifest_hash,
                "source": str(source.resolve()), "source_mtime_ns": source.stat().st_mtime_ns,
                "seg_cache": str(cache), "device": self.args.device,
            }
            path = directory / f"fold{fold}_matched.pth"
            print(f"SWA seed {seed}, fold {fold + 1}/{N_FOLDS}", flush=True)
            matched.train_fold(source, settings, path, self.args.device, loader, bn_loader)
            outputs.append(path)
        test_loader = build_test_loader(
            expert.REGION_GRAY, self.test_paths, self.truth.tolist(), self.root, str(cache), matched.BATCH_SIZE
        )
        return matched.ensemble_predictions(outputs, test_loader, self.test_paths, self.truth, self.args.device)

    def ablation(self, cache):
        references = read_reference(
            self.args.expert_predictions, self.ids, self.truth, BASE_METHODS, {"one_hot": 162, "region_gray": 168}
        )
        directory = self.args.out_dir / "ablation_s42"
        weights = self.train_cv(MEAN_METHOD, SPLIT_SEED, cache, directory / "region_mean")
        references[MEAN_METHOD] = self.predict(MEAN_METHOD, cache, weights)
        self.save_results(directory, references, [(MEAN_METHOD, "one_hot"), ("region_gray", MEAN_METHOD)])

    def multiseed(self, cache):
        prior = read_reference(
            self.args.expert_predictions, self.ids, self.truth, BASE_METHODS, {"one_hot": 162, "region_gray": 168}
        )
        prior.update(read_reference(self.args.matched_predictions, self.ids, self.truth, SWA_METHODS))
        contrasts = [("region_gray", "one_hot"), ("finetune_swa", "finetune_last")]
        stats = {42: summarize(self.truth, prior, contrasts)}
        for seed in (43, 44):
            directory = self.args.out_dir / f"seed{seed}"
            weights = {method: self.train_cv(method, seed, cache, directory / method) for method in BASE_METHODS}
            scores = {method: self.predict(method, cache, paths) for method, paths in weights.items()}
            scores.update(self.matched_swa(seed, cache, weights["region_gray"], directory / "matched_swa"))
            stats[seed] = self.save_results(directory, scores, contrasts)
        aggregate = {}
        for method in (*BASE_METHODS, *SWA_METHODS):
            aggregate[method] = {}
            for metric in ("accuracy", "macro_f1"):
                values = [stats[seed]["methods"][method][metric] for seed in (42, 43, 44)]
                aggregate[method][metric] = {
                    "values_s42_s43_s44": values, "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                }
        write_json(self.args.out_dir / "multiseed_summary.json", {"seeds": [42, 43, 44], "mean_sd": aggregate, "by_seed": stats})


def mask_metrics(reference, predicted):
    intersection = int(np.logical_and(reference, predicted).sum())
    union = int(np.logical_or(reference, predicted).sum())
    if not union:
        return None, None
    return 2 * intersection / (int(reference.sum()) + int(predicted.sum())), intersection / union


def pgu_overlap(run, expert_cache, pgu_cache, destination):
    import torch

    rows = []
    for image_id in run.ids:
        key = Path(image_id).with_suffix(".pt")
        reference = torch.load(expert_cache / key, map_location="cpu", weights_only=True).numpy()
        predicted = torch.load(pgu_cache / key, map_location="cpu", weights_only=True).numpy()
        if reference.shape != predicted.shape or reference.ndim != 3 or reference.shape[0] != 3:
            raise ValueError(f"Misaligned masks for {image_id}: {reference.shape} vs {predicted.shape}")
        if not np.isin(reference, (0, 1)).all() or not np.isin(predicted, (0, 1)).all():
            raise ValueError(f"Expected binary segmentation channels for {image_id}.")
        row = {"image_id": image_id}
        for name, channel in (("cytoplasm", 1), ("nucleus", 2)):
            row[f"{name}_dice"], row[f"{name}_iou"] = mask_metrics(reference[channel] == 1, predicted[channel] == 1)
        rows.append(row)
    fields = list(rows[0])
    with (destination / "pgu_overlap_per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for metric in fields[1:]:
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[metric] = {
            "n": len(values), "both_masks_empty": len(rows) - len(values),
            "mean": float(np.mean(values)) if values else None,
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }
    write_json(destination / "pgu_overlap_summary.json", {"n_test": len(rows), "scores": summary})
    print(f"Saved Dice and IoU for {len(rows)} held-out images.", flush=True)


def run_pgu(run, expert_cache):
    args = run.args
    if args.pgu_cache is None:
        raise ValueError("The PGU task needs --pgu-cache pointing to regenerated masks.")
    pgu_cache = args.pgu_cache.resolve(strict=True)
    if pgu_cache == expert_cache:
        raise ValueError("The expert and revised PGU cache must be distinct.")
    pgu_ids = run.ids if args.task == "pgu-overlap" else run.cv_ids + run.ids
    matched.check_expert_cache(pgu_cache, pgu_ids)
    directory = args.out_dir / "pgu_s42"
    directory.mkdir(parents=True, exist_ok=True)

    pgu_overlap(run, expert_cache, pgu_cache, directory)
    if args.task == "pgu-overlap":
        return

    default_swa = Path("../checkpoints/expert_swa")
    search = Path(__file__).resolve().parent.parent
    expert_cv = matched.locate_input_dir(args.expert_cv, matched.EXPERT_CV, "--expert-cv", "checkpoints_herlev_cv.zip", search)
    expert_swa = matched.locate_input_dir(args.expert_swa, default_swa, "--expert-swa", "checkpoints_herlev_gray_fold_swa.zip", search)
    rgb = read_reference(args.expert_predictions, run.ids, run.truth, ("rgb",), {"rgb": 159})

    old_weights = {
        "one_hot": [expert_cv / "resnet_rgb_seg" / f"fold{i}.pth" for i in range(N_FOLDS)],
        "region_gray": [expert_cv / expert.REGION_GRAY / f"fold{i}.pth" for i in range(N_FOLDS)],
        "original_swa": [expert_swa / expert.REGION_GRAY / f"fold{i}_swa.pth" for i in range(N_FOLDS)],
    }
    for group in old_weights.values():
        for path in group:
            if not path.is_file():
                raise FileNotFoundError(path)

    deployed = dict(rgb)
    for name, weights in old_weights.items():
        representation = "region_gray" if name == "original_swa" else name
        deployed[name] = run.predict(representation, pgu_cache, weights)
    run.save_results(directory / "expert_train_pgu_test", deployed, [("region_gray", "one_hot")])

    weights = {method: run.train_cv(method, SPLIT_SEED, pgu_cache, directory / method) for method in BASE_METHODS}
    scores = dict(rgb)
    scores.update({method: run.predict(method, pgu_cache, group) for method, group in weights.items()})
    scores.update(run.matched_swa(SPLIT_SEED, pgu_cache, weights["region_gray"], directory / "matched_swa"))
    run.save_results(directory / "pgu_train_pgu_test", scores, [("region_gray", "one_hot"), ("finetune_swa", "finetune_last")])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("ablation", "multiseed", "pgu-overlap", "pgu"), required=True)
    parser.add_argument("--manifest", type=Path, default=Path("../results/evaluation/splits/classify_split_manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/Herlev/images"))
    parser.add_argument("--expert-cache", type=Path)
    parser.add_argument("--pgu-cache", type=Path)
    parser.add_argument("--expert-cv", type=Path)
    parser.add_argument("--expert-swa", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("revision_remaining"))
    parser.add_argument("--expert-predictions", type=Path, default=Path("revision_expert_s42/expert_seed42_predictions.csv"))
    parser.add_argument("--matched-predictions", type=Path, default=Path("revision_swa_matched_s42/matched_swa_predictions.csv"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    run = RevisionRun(args)
    cache = matched.locate_input_dir(
        args.expert_cache, matched.EXPERT_CACHE, "--expert-cache", "seg_cache.zip", Path(__file__).resolve().parent.parent
    )
    expert_ids = run.cv_ids + run.ids if args.task in ("ablation", "multiseed") else run.ids
    matched.check_expert_cache(cache, expert_ids)
    if args.task == "ablation":
        run.ablation(cache)
    elif args.task == "multiseed":
        run.multiseed(cache)
    else:
        run_pgu(run, cache)
    print(f"Finished {args.task}; results are under {args.out_dir.resolve()}.", flush=True)


if __name__ == "__main__":
    main()
