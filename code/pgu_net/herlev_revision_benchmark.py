"""Measure Herlev inference latency and memory with the existing checkpoints."""

import argparse
import csv
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


PGU_ROOT = Path(__file__).resolve().parent
ROOT = PGU_ROOT.parent
sys.path.insert(1, str(ROOT))

METHODS = {"rgb": "resnet_rgb", "one_hot": "resnet_rgb_seg", "region_gray": "resnet_rgb_seg_gray"}
DEFAULT_PGU = PGU_ROOT / "weights/train_PG_256/best_model.pth"
CLASSIFIER_SIZE = (128, 128)
N_FOLDS = 5


def find_expert_weights(override):
    from run_herlev_matched_swa import EXPERT_CV, locate_input_dir

    return locate_input_dir(override, EXPERT_CV, "--expert-cv", "checkpoints_herlev_cv.zip", ROOT.parent)


def load_classifiers(directory, method, device, folds):
    from cervical_cell_classify.herlev_swa import load_state_dict_flexible
    from herlev_cv_eval import build_model

    name = METHODS[method]
    models = []
    for fold in range(folds):
        path = directory / name / f"fold{fold}.pth"
        if not path.is_file():
            raise FileNotFoundError(path)
        model = build_model(name).to(device)
        load_state_dict_flexible(model, str(path), str(device))
        models.append(model.eval())
    return models


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def ensemble_probability(models, batch):
    import torch

    scores = [model(batch).softmax(dim=1) for model in models]
    return scores[0] if len(scores) == 1 else torch.stack(scores).mean(dim=0)


def rgb_inputs(images, device):
    import torch
    from torchvision.transforms import functional as F

    rgb = [F.to_tensor(F.resize(image, CLASSIFIER_SIZE, interpolation=F.InterpolationMode.BILINEAR))
           for image in images]
    return torch.stack(rgb).to(device)


def classifier_inputs(rgb, method, masks=None):
    import torch
    from torchvision.transforms import functional as F

    from cervical_cell_classify.dataset_herlev import MEAN, STD

    rgb_normalized = F.normalize(rgb, MEAN, STD)
    if method == "rgb":
        return rgb_normalized
    if masks is None:
        raise ValueError("Segmentation masks are required for a six-channel input.")
    if method == "region_gray":
        from cervical_cell_classify.seg_region_gray import masks_to_region_gray_channels

        masks = torch.stack([masks_to_region_gray_channels(image, mask) for image, mask in zip(rgb, masks)])
    return torch.cat((rgb_normalized, masks), dim=1)


class PGUSegmenter:
    """In-memory PGU preprocessing and the deployed background/cytoplasm/nucleus mapping."""

    def __init__(self, weights, device):
        from checkpoint_io import load_pgu_model
        from datasets import data_PG

        self.model, self.size, stage = load_pgu_model(str(weights.resolve(strict=True)), str(device))
        if stage != 4 or self.size != 256:
            raise ValueError("Use a final-stage PGU checkpoint (256×256).")
        self.device = device
        self.mean = data_PG.mean
        self.std = data_PG.std

    def __call__(self, images):
        import torch
        from torch.nn import functional as nnf
        from torchvision.transforms import functional as F

        inputs = [F.to_tensor(F.resize(image, [self.size, self.size], interpolation=F.InterpolationMode.BILINEAR))
                  for image in images]
        batch = F.normalize(torch.stack(inputs).to(self.device), self.mean, self.std)
        classes = self.model(batch).argmax(dim=1)
        masks = torch.stack((classes == 0, classes == 1, (classes == 2) | (classes == 3)), dim=1).float()
        return nnf.interpolate(masks, size=CLASSIFIER_SIZE, mode="nearest")


def load_device():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run on the GPU server in the Herlev environment.")
    return torch.device("cuda:0")


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def read_optional_text(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cpu_cgroup_v2():
    for line in (read_optional_text(Path("/proc/self/cgroup")) or "").splitlines():
        if line.startswith("0::/"):
            return Path("/sys/fs/cgroup") / line.removeprefix("0::/")
    return None


def cpu_throttle_counters(cgroup):
    if cgroup is None:
        return {}
    raw = read_optional_text(cgroup / "cpu.stat")
    counters = dict(line.split() for line in raw.splitlines()) if raw else {}
    return {key: int(counters[key]) for key in ("nr_periods", "nr_throttled", "throttled_usec") if key in counters}


def timed_rows(call, samples, ids, warmup, name, device, cpu_group):
    import torch

    rows = []
    with torch.inference_mode():
        for i in range(warmup):
            call(samples[i % len(samples)])
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        cpu_before = cpu_throttle_counters(cpu_group)
        for image_id, sample in zip(ids, samples):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            result = call(sample)
            torch.cuda.synchronize(device)
            rows.append({"scenario": name, "image_id": image_id, "latency_ms": (time.perf_counter() - start) * 1000})
            del result
        cpu_after = cpu_throttle_counters(cpu_group)
    values = [row["latency_ms"] for row in rows]
    cpu_delta = {key: value - cpu_before[key] for key, value in cpu_after.items() if key in cpu_before}
    statistics = {
        "measured_images": len(rows), "median_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        "cpu_cgroup_throttling_delta": cpu_delta or None,
    }
    print(f"{name}: {statistics['median_ms']:.2f} ms median | {statistics['p95_ms']:.2f} ms P95", flush=True)
    if cpu_delta:
        print(f"{name}: CPU cgroup {cpu_delta}", flush=True)
    return rows, statistics


def benchmark(args):
    import torch

    torch.set_num_threads(args.cpu_threads)

    import torchvision

    from export_herlev_revision_predictions import load_test_split
    from herlev_cv_eval import build_test_loader
    from run_herlev_matched_swa import EXPERT_CACHE, check_expert_cache, locate_input_dir

    device = load_device()
    root = args.data_root.resolve(strict=True)
    caches = locate_input_dir(args.expert_cache, EXPERT_CACHE, "--expert-cache", "seg_cache.zip", ROOT.parent)
    expert_cv = find_expert_weights(args.expert_cv)
    ids, paths, truth = load_test_split(args.manifest, root)
    check_expert_cache(caches, ids)
    methods = (args.method,) if args.method else tuple(METHODS)
    pgu_weights = args.pgu_weights.resolve(strict=True) if any(method != "rgb" for method in methods) else None
    cpu_group = cpu_cgroup_v2()
    cpu_max = read_optional_text(cpu_group / "cpu.max") if cpu_group is not None else None
    print(f"CPU threads: {torch.get_num_threads()} | cgroup cpu.max: {cpu_max or 'unavailable'}", flush=True)
    if pgu_weights is not None:
        print(f"PGU checkpoint: {pgu_weights}", flush=True)

    loaded_images = [read_rgb(path) for path in paths]
    report, rows = {}, []
    for method in methods:
        print(f"Benchmarking {method}", flush=True)
        dataset = build_test_loader(METHODS[method], paths, truth.tolist(), str(root), str(caches), 1).dataset
        prepared = [dataset[i][0].unsqueeze(0).contiguous() for i in range(len(dataset))]
        for folds in (1, N_FOLDS):
            models = load_classifiers(expert_cv, method, device, folds)
            name = f"{method}_classifier_{folds}fold"
            batch_rows, metrics = timed_rows(
                lambda batch: ensemble_probability(models, batch.to(device)), prepared, ids, args.warmup, name, device, cpu_group
            )
            metrics.update({"classifier_models": folds, "classifier_parameters_total": sum(map(parameter_count, models)), "pgu_parameters": 0})
            report[name] = metrics
            rows.extend(batch_rows)
            del models
            gc.collect()
            torch.cuda.empty_cache()
        del prepared, dataset

        models = load_classifiers(expert_cv, method, device, N_FOLDS)
        segmenter = PGUSegmenter(pgu_weights, device) if method != "rgb" else None

        def end_to_end(image):
            rgb = rgb_inputs([image], device)
            masks = segmenter([image]) if segmenter is not None else None
            return ensemble_probability(models, classifier_inputs(rgb, method, masks))

        name = f"{method}_end_to_end_5fold"
        batch_rows, metrics = timed_rows(end_to_end, loaded_images, ids, args.warmup, name, device, cpu_group)
        metrics.update({"classifier_models": N_FOLDS, "classifier_parameters_total": sum(map(parameter_count, models)),
                        "pgu_parameters": parameter_count(segmenter.model) if segmenter else 0})
        report[name] = metrics
        rows.extend(batch_rows)
        del end_to_end, segmenter, models
        gc.collect()
        torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "inference_times_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("scenario", "image_id", "latency_ms"))
        writer.writeheader()
        writer.writerows(rows)
    config = {
        "gpu": torch.cuda.get_device_name(device), "python": platform.python_version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__, "torch_cuda": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cpu_threads": torch.get_num_threads(), "cpu_cgroup_v2_max": cpu_max,
        "pgu_checkpoint": str(pgu_weights) if pgu_weights is not None else None,
        "precision": "model/tensors FP32 without autocast", "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32, "batch_size": 1, "warmup_per_scenario": args.warmup,
        "classification_only_boundary": "prepared in-memory CPU batch to device, forward passes, softmax and probability averaging",
        "end_to_end_boundary": "decoded in-memory RGB, resize/normalization, PGU and mask conversion when applicable, classifier preprocessing and five-model average",
        "excluded": "disk I/O, model loading, warmup, and output-file writes",
        "memory": "maximum allocated CUDA tensor memory, including resident models",
    }
    (args.out_dir / "inference_benchmark_summary.json").write_text(
        json.dumps({"settings": config, "scenarios": report}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Finished timing; results saved to {args.out_dir.resolve()}.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT.parent / "results/evaluation/splits/classify_split_manifest.json")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/Herlev/images")
    p.add_argument("--expert-cache", type=Path)
    p.add_argument("--expert-cv", type=Path)
    p.add_argument("--pgu-weights", type=Path, default=DEFAULT_PGU)
    p.add_argument("--out-dir", type=Path, default=ROOT / "revision_remaining/inference_benchmark")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--cpu-threads", type=int, default=1, help="PyTorch CPU threads for the batch-size-1 benchmark")
    p.add_argument("--method", choices=METHODS, help="Time a single input method instead of all three")
    args = p.parse_args()
    if args.warmup < 1:
        p.error("--warmup must be positive")
    if args.cpu_threads < 1:
        p.error("--cpu-threads must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
