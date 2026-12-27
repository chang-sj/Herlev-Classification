"""
五折模型在固定 test 集上的集成评估（Herlev 三分类，三种 ResNet50 方法）。

依赖：已运行 train_herlev_cv.py 并保存各折权重
  checkpoints/expert/<method>/fold{k}.pth

用法：
  python eval_herlev_ensemble.py --seed 42 --test-size 0.2
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from cervical_cell_classify import config
from cervical_cell_classify.dataset_herlev import (
    MERGED_CLASS_NAMES,
    build_herlev_eval_loader,
    collect_herlev_samples,
)
from cervical_cell_classify.resnet50_seg import ResNet50MitosisClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 3
N_SEG = 3
IN_CH_SEG = 3 + N_SEG
BATCH_SIZE = 32

ALL_METHODS = ("resnet_rgb", "resnet_rgb_seg", "resnet_rgb_seg_gray")


def parse_methods(s: str) -> list[str]:
    if s.strip().lower() == "all":
        return list(ALL_METHODS)
    names = [x.strip() for x in s.split(",") if x.strip()]
    bad = [m for m in names if m not in ALL_METHODS]
    if bad:
        raise ValueError(f"未知方法: {bad}，可选: {ALL_METHODS}")
    return names


def method_spec(method: str) -> tuple[bool, str]:
    if method == "resnet_rgb":
        return False, "onehot"
    if method == "resnet_rgb_seg":
        return True, "onehot"
    if method == "resnet_rgb_seg_gray":
        return True, "gray"
    raise ValueError(method)


def build_model(method: str) -> nn.Module:
    use_seg, _ = method_spec(method)
    in_ch = IN_CH_SEG if use_seg else 3
    return ResNet50MitosisClassifier(num_classes=NUM_CLASSES, in_channels=in_ch, pretrained=False)


def load_checkpoint(model: nn.Module, path: str) -> None:
    try:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=DEVICE)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)


@torch.no_grad()
def eval_single_model(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct, total = 0, 0
    for images, labels, _, _ in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        pred = model(images).argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return correct / max(total, 1)


@torch.no_grad()
def eval_ensemble(
    fold_models: list[nn.Module],
    loader: DataLoader,
    strategy: str,
) -> float:
    for m in fold_models:
        m.eval()

    correct, total = 0, 0
    for images, labels, _, _ in tqdm(loader, desc=f"ensemble_{strategy}", leave=False):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        batch_probs = []
        for model in fold_models:
            batch_probs.append(torch.softmax(model(images), dim=1))
        prob_stack = torch.stack(batch_probs, dim=0)

        if strategy == "prob_avg":
            pred = prob_stack.mean(dim=0).argmax(1)
        elif strategy == "vote":
            pred = torch.mode(prob_stack.argmax(dim=2), dim=0).values
        else:
            raise ValueError(strategy)

        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return correct / max(total, 1)


def eval_method(
    method: str,
    test_paths: list[str],
    test_labels: list[int],
    data_root: str,
    seg_cache: str,
    ckpt_dir: str,
    n_folds: int,
    seed: int,
    batch_size: int,
    strategy: str,
) -> dict:
    use_seg, seg_repr = method_spec(method)
    test_loader = build_herlev_eval_loader(
        test_paths,
        test_labels,
        data_root,
        seg_cache,
        batch_size,
        N_SEG,
        channel_perm_augment=False,
        use_seg_channels=use_seg,
        seg_repr=seg_repr,
    )

    fold_models: list[nn.Module] = []
    fold_accs: list[float] = []
    missing: list[int] = []

    for k in range(n_folds):
        ckpt_path = os.path.join(ckpt_dir, method, f"fold{k}.pth")
        if not os.path.isfile(ckpt_path):
            alt = config.locate_file(ckpt_path)
            if alt.is_file():
                ckpt_path = str(alt)
        if not os.path.isfile(ckpt_path):
            missing.append(k)
            continue
        model = build_model(method).to(DEVICE)
        load_checkpoint(model, ckpt_path)
        acc_k = eval_single_model(model, test_loader)
        fold_accs.append(acc_k)
        fold_models.append(model)
        print(f"  {method} fold{k}: test Acc = {acc_k:.4f}  ({ckpt_path})")

    if missing:
        raise FileNotFoundError(
            f"{method} 缺少折权重: {missing}，请先运行 train_herlev_cv.py"
        )

    acc_ens = eval_ensemble(fold_models, test_loader, strategy)

    return {
        "method": method,
        "n_folds": n_folds,
        "fold_test_acc": fold_accs,
        "fold_test_acc_mean": float(np.mean(fold_accs)),
        "fold_test_acc_std": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
        "ensemble_strategy": strategy,
        "ensemble_test_acc": float(acc_ens),
    }


def parse_args():
    p = argparse.ArgumentParser(description="Herlev 五折集成 test 评估")
    p.add_argument("--methods", type=str, default="all")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--data-root", type=str, default=str(config.HERLEV_DATA_ROOT))
    p.add_argument("--seg-cache", type=str, default=str(config.HERLEV_SEG_CACHE_ROOT))
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(config.HERLEV_CV_CHECKPOINTS_DIR),
    )
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument(
        "--ensemble",
        choices=("prob_avg", "vote"),
        default="prob_avg",
    )
    return p.parse_args()


def main():
    args = parse_args()
    config.relocate_args(args, "data_root", "seg_cache", "checkpoint_dir")
    methods = parse_methods(args.methods)

    all_paths, all_labels = collect_herlev_samples(args.data_root)
    if args.test_size <= 0:
        raise ValueError("集成评估需要固定 test，请设置 --test-size 0.2")

    _cv_paths, test_paths, _cv_labels, test_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=all_labels,
    )

    print(f"设备: {DEVICE}")
    print(f"固定 test: n={len(test_paths)} ({args.test_size:.0%}) | seed={args.seed}")
    print(f"集成策略: {args.ensemble} | 方法: {methods}")
    print(f"权重目录: {args.checkpoint_dir}")

    results: dict[str, dict] = {}
    for method in methods:
        print(f"\n{'=' * 60}\n方法: {method}\n{'=' * 60}")
        results[method] = eval_method(
            method,
            test_paths,
            test_labels,
            args.data_root,
            args.seg_cache,
            args.checkpoint_dir,
            args.folds,
            args.seed,
            args.batch_size,
            args.ensemble,
        )

    out_path = os.path.join(
        args.checkpoint_dir,
        f"ensemble_{args.ensemble}.json",
    )
    payload = {
        "dataset": "Herlev",
        "class_names": MERGED_CLASS_NAMES,
        "n_test": len(test_paths),
        "test_size": args.test_size,
        "seed": args.seed,
        "ensemble": args.ensemble,
        "data_root": args.data_root,
        "seg_cache": args.seg_cache,
        "checkpoint_dir": args.checkpoint_dir,
        "methods": results,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("test 集结果汇总")
    print("=" * 60)
    print(f"{'方法':<22} {'折均test':>12} {'集成test':>12}")
    print("-" * 48)
    for method in methods:
        r = results[method]
        print(
            f"{method:<22} "
            f"{r['fold_test_acc_mean']:.4f}±{r['fold_test_acc_std']:.4f}  "
            f"{r['ensemble_test_acc']:.4f}"
        )
    print(f"\n结果已写入: {out_path}")


if __name__ == "__main__":
    main()
