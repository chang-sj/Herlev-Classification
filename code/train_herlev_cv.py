"""
Herlev 三分类：三种 ResNet50 方法的 K 折（默认 5 折）分层交叉验证。

方法：
  resnet_rgb           — 仅 RGB
  resnet_rgb_seg       — RGB + one-hot 分割通道
  resnet_rgb_seg_gray  — RGB + region-gray 分割通道

用法：
  python train_herlev_cv.py --test-size 0.2 --seed 42
  python train_herlev_cv.py --test-size 0.2 --seed 42 \\
    --seg-cache ../seg_cache/pgu \\
    --checkpoint-dir ../checkpoints/pgu
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.optim.lr_scheduler import CosineAnnealingLR

from cervical_cell_classify import config
from cervical_cell_classify.dataset_herlev import (
    MERGED_CLASS_NAMES,
    build_herlev_dataloaders,
    collect_herlev_samples,
)
from cervical_cell_classify.resnet50_seg import ResNet50MitosisClassifier
from train_baseline import FocalLoss, set_global_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 3
N_SEG = 3
IN_CH_SEG = 3 + N_SEG
BATCH_SIZE = 32
EPOCHS = 100
LR = 2e-4
EARLY_STOP = 30

ALL_METHODS = ("resnet_rgb", "resnet_rgb_seg", "resnet_rgb_seg_gray")


def label_counts(labels: list[int]) -> dict[str, int]:
    return {MERGED_CLASS_NAMES[i]: int(sum(1 for y in labels if y == i)) for i in range(NUM_CLASSES)}


def print_split_stats(title: str, labels: list[int], total: int) -> None:
    c = label_counts(labels)
    print(f"  {title}: n={len(labels)} ({100.0 * len(labels) / total:.1f}%)  {c}")


@dataclass(frozen=True)
class CvMethodSpec:
    use_seg: bool
    seg_repr: str


CV_SPECS: dict[str, CvMethodSpec] = {
    "resnet_rgb": CvMethodSpec(False, "onehot"),
    "resnet_rgb_seg": CvMethodSpec(True, "onehot"),
    "resnet_rgb_seg_gray": CvMethodSpec(True, "gray"),
}


def _acc(model: nn.Module, loader, device: str) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels, *_ in loader:
            images = images.to(device)
            labels = labels.to(device)
            pred = model(images).argmax(1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def _load_state(model: nn.Module, path: str, device: str) -> None:
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)


def _reused_fold_stats(ckpt_path: str) -> dict:
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        return {
            "best_val_acc": float(ckpt.get("val_acc", float("nan"))),
            "best_epoch": int(ckpt.get("epoch", 0) or 0),
            "stopped_epoch": int(ckpt.get("epoch", 0) or 0),
            "reused_checkpoint": True,
        }
    return {
        "best_val_acc": float("nan"),
        "best_epoch": 0,
        "stopped_epoch": 0,
        "reused_checkpoint": True,
    }


def train_fold_baseline(
    train_loader,
    val_loader,
    in_channels: int,
    epochs: int,
    lr: float,
    device: str,
    ckpt_path: str | None,
) -> dict:
    model = ResNet50MitosisClassifier(
        num_classes=NUM_CLASSES, in_channels=in_channels, pretrained=True
    ).to(device)
    criterion = FocalLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.999))
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    best_val = -1.0
    patience = 0
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        for images, labels, _, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        val_acc = _acc(model, val_loader, device)
        scheduler.step()

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch + 1
            patience = 0
            if ckpt_path:
                torch.save(
                    {"state_dict": model.state_dict(), "val_acc": best_val, "epoch": best_epoch},
                    ckpt_path,
                )
        else:
            patience += 1
            if patience >= EARLY_STOP:
                break

    if ckpt_path and os.path.isfile(ckpt_path):
        _load_state(model, ckpt_path, device)

    return {
        "best_val_acc": float(best_val),
        "best_epoch": best_epoch,
        "stopped_epoch": epoch + 1,
    }


def run_cv_for_method(
    method: str,
    paths: list[str],
    labels: list[int],
    data_root: str,
    seg_cache: str,
    n_folds: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    ckpt_dir: str,
    save_ckpt: bool,
    fold_start: int,
    fold_end: int,
    from_scratch: bool,
) -> dict:
    spec = CV_SPECS[method]
    in_ch = IN_CH_SEG if spec.use_seg else 3
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_results = []
    splits = list(skf.split(paths, labels))

    for fold in range(fold_start, min(fold_end, n_folds)):
        train_idx, val_idx = splits[fold]
        train_paths = [paths[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_paths = [paths[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]

        ckpt_path = None
        if save_ckpt:
            fold_dir = os.path.join(ckpt_dir, method)
            ckpt_path = os.path.join(fold_dir, f"fold{fold}.pth")
            if not os.path.isfile(ckpt_path):
                alt = config.locate_file(ckpt_path)
                if alt.is_file():
                    ckpt_path = str(alt)
            if ckpt_path and os.path.isfile(ckpt_path) and not from_scratch:
                print(f"已有折权重，跳过训练: {ckpt_path}")
                stats = _reused_fold_stats(ckpt_path)
                stats["fold"] = fold
                stats["n_train"] = len(train_paths)
                stats["n_val"] = len(val_paths)
                stats["checkpoint"] = ckpt_path
                fold_results.append(stats)
                if stats["best_val_acc"] == stats["best_val_acc"]:
                    print(f"折 {fold} 复用 Val Acc: {stats['best_val_acc']:.4f} (epoch {stats['best_epoch']})")
                continue

        fold_seed = seed + fold * 997
        set_global_seed(fold_seed)

        train_loader, val_loader = build_herlev_dataloaders(
            train_paths,
            train_labels,
            val_paths,
            val_labels,
            data_root,
            seg_cache,
            batch_size,
            N_SEG,
            channel_perm_augment=False,
            use_seg_channels=spec.use_seg,
            seg_repr=spec.seg_repr,
            dataloader_seed=fold_seed,
        )

        if save_ckpt and ckpt_path is not None:
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"方法={method} | 折 {fold + 1}/{n_folds} | train={len(train_paths)} val={len(val_paths)}")
        print(f"{'=' * 60}")

        stats = train_fold_baseline(train_loader, val_loader, in_ch, epochs, lr, DEVICE, ckpt_path)
        stats["fold"] = fold
        stats["n_train"] = len(train_paths)
        stats["n_val"] = len(val_paths)
        stats["checkpoint"] = ckpt_path
        fold_results.append(stats)
        print(f"折 {fold} 最佳 Val Acc: {stats['best_val_acc']:.4f} (epoch {stats['best_epoch']})")

    accs = [r["best_val_acc"] for r in fold_results]
    return {
        "method": method,
        "n_folds": len(fold_results),
        "folds": fold_results,
        "val_acc_mean": float(np.mean(accs)) if accs else None,
        "val_acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "val_acc_per_fold": accs,
    }


def parse_methods(s: str) -> list[str]:
    if s.strip().lower() == "all":
        return list(ALL_METHODS)
    names = [x.strip() for x in s.split(",") if x.strip()]
    bad = [m for m in names if m not in CV_SPECS]
    if bad:
        raise ValueError(f"未知方法: {bad}，可选: {ALL_METHODS}")
    return names


def parse_args():
    p = argparse.ArgumentParser(description="Herlev 三方法 K 折交叉验证")
    p.add_argument("--methods", type=str, default="all", help="逗号分隔或 all")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=str, default=str(config.HERLEV_DATA_ROOT))
    p.add_argument("--seg-cache", type=str, default=str(config.HERLEV_SEG_CACHE_ROOT))
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(config.HERLEV_CV_CHECKPOINTS_DIR),
    )
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--fold-start", type=int, default=0, help="起始折（含）")
    p.add_argument("--fold-end", type=int, default=None, help="结束折（不含），默认跑满 --folds")
    p.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="固定 test 占比（分层）。0 表示不保留 test，CV 使用全量",
    )
    p.add_argument("--no-save-checkpoints", action="store_true")
    p.add_argument(
        "--from-scratch",
        action="store_true",
        help="即使已有 fold{k}.pth 也重新训练并覆盖",
    )
    return p.parse_args()


def main():
    args = parse_args()
    methods = parse_methods(args.methods)
    fold_end = args.folds if args.fold_end is None else args.fold_end

    if not 0.0 <= args.test_size < 1.0:
        raise ValueError("--test-size 须在 [0, 1) 内")

    config.relocate_args(args, "data_root", "seg_cache", "checkpoint_dir")
    set_global_seed(args.seed)
    all_paths, all_labels = collect_herlev_samples(args.data_root)
    n_total = len(all_paths)

    test_paths: list[str] = []
    test_labels: list[int] = []
    cv_paths, cv_labels = all_paths, all_labels

    if args.test_size > 0:
        cv_paths, test_paths, cv_labels, test_labels = train_test_split(
            all_paths,
            all_labels,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=all_labels,
        )

    print(f"Herlev 样本总数: {n_total} | 类别: {MERGED_CLASS_NAMES}")
    print(f"设备: {DEVICE} | {args.folds} 折分层 CV | 方法: {methods}")
    if args.test_size > 0:
        print(f"划分: test={args.test_size:.0%} 固定不参与折 | CV 池={1 - args.test_size:.0%}")
        print("类别计数（分层近似保持全库比例）:")
        print_split_stats("全库", all_labels, n_total)
        print_split_stats("CV 池", cv_labels, n_total)
        print_split_stats("test", test_labels, n_total)
    else:
        print("划分: 无固定 test，CV 使用全库")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    results: dict[str, dict] = {}

    for method in methods:
        results[method] = run_cv_for_method(
            method,
            cv_paths,
            cv_labels,
            args.data_root,
            args.seg_cache,
            args.folds,
            args.seed,
            args.epochs,
            args.batch_size,
            args.lr,
            args.checkpoint_dir,
            save_ckpt=not args.no_save_checkpoints,
            fold_start=args.fold_start,
            fold_end=fold_end,
            from_scratch=args.from_scratch,
        )
        m = results[method]["val_acc_mean"]
        s = results[method]["val_acc_std"]
        print(f"\n>>> {method}: CV Val Acc = {m:.4f} ± {s:.4f}")

    tag = f"notest" if args.test_size <= 0 else None
    base = f"cv_summary_herlev_{args.folds}fold"
    out_name = f"{base}_notest.json" if tag else f"{base}.json"
    out_path = os.path.join(args.checkpoint_dir, out_name)
    payload = {
        "dataset": "Herlev",
        "num_classes": NUM_CLASSES,
        "class_names": MERGED_CLASS_NAMES,
        "n_samples": n_total,
        "n_cv_pool": len(cv_paths),
        "n_test": len(test_paths),
        "test_size": args.test_size,
        "n_folds": args.folds,
        "seed": args.seed,
        "data_root": args.data_root,
        "seg_cache": args.seg_cache,
        "label_counts_all": label_counts(all_labels),
        "label_counts_cv_pool": label_counts(cv_labels),
        "label_counts_test": label_counts(test_labels),
        "methods": results,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("交叉验证汇总（各折验证集准确率均值 ± 标准差）")
    print("=" * 60)
    for method in methods:
        r = results[method]
        print(f"  {method:22s}  CV val {r['val_acc_mean']:.4f} ± {r['val_acc_std']:.4f}")
    print(f"\n完整结果: {out_path}")


if __name__ == "__main__":
    main()
