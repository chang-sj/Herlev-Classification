"""
部署差距实验（完整版）：专家分割训练的分类权重不变，仅切换 **测试时** 分割缓存。

固定 test 集上，对三种推理配置分别评估「专家 GT 分割缓存 vs PGU 预测分割缓存」：

  1. resnet_rgb_seg           — one-hot 分割通道 + 五折概率集成
  2. resnet_rgb_seg_gray      — region-gray 分割通道 + 五折概率集成
  3. resnet_rgb_seg_gray_SWA  — region-gray + 每折 SWA 后再五折概率集成

用法：
  python eval_deploy_gap.py
  python eval_deploy_gap.py --seed 42 --test-size 0.2
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone

import torch.nn as nn
from sklearn.model_selection import train_test_split

from cervical_cell_classify import config
from cervical_cell_classify.dataset_herlev import MERGED_CLASS_NAMES, collect_herlev_samples
from train_herlev_cv import DEVICE
from herlev_cv_eval import (
    build_test_loader,
    eval_ensemble_on_test,
    load_fold_swa_models,
)

GRAY_METHOD = "resnet_rgb_seg_gray"


@dataclass(frozen=True)
class DeployVariant:
    key: str
    label: str
    method: str
    ensemble: str  # "fold" | "fold_swa"


DEPLOY_VARIANTS: tuple[DeployVariant, ...] = (
    DeployVariant(
        key="rgb_seg_fold",
        label="resnet_rgb_seg (one-hot, 折集成)",
        method="resnet_rgb_seg",
        ensemble="fold",
    ),
    DeployVariant(
        key="gray_fold",
        label="resnet_rgb_seg_gray (gray, 折集成)",
        method=GRAY_METHOD,
        ensemble="fold",
    ),
    DeployVariant(
        key="gray_swa",
        label="resnet_rgb_seg_gray_SWA (gray, 每折SWA集成)",
        method=GRAY_METHOD,
        ensemble="fold_swa",
    ),
)


def parse_args():
    p = argparse.ArgumentParser(description="部署差距：三种推理配置 × 专家/PGU 测试分割")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ensemble", choices=("prob_avg", "vote"), default="prob_avg")
    p.add_argument("--data-root", type=str, default=str(config.HERLEV_DATA_ROOT))
    p.add_argument("--expert-seg-cache", type=str, default=str(config.HERLEV_SEG_CACHE_ROOT))
    p.add_argument("--pgu-seg-cache", type=str, default=str(config.HERLEV_SEG_CACHE_PGU_ROOT))
    p.add_argument("--expert-ckpt-dir", type=str, default=str(config.HERLEV_CV_CHECKPOINTS_DIR))
    p.add_argument(
        "--expert-gray-swa-dir",
        type=str,
        default=str(config.HERLEV_GRAY_FOLD_SWA_DIR),
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="输出 JSON（默认 checkpoints/expert/deploy_gap_full.json）",
    )
    return p.parse_args()


def _eval_ensemble_on_cache(
    models: list[nn.Module],
    method: str,
    test_paths: list[str],
    test_labels: list[int],
    data_root: str,
    seg_cache: str,
    batch_size: int,
) -> float:
    loader = build_test_loader(method, test_paths, test_labels, data_root, seg_cache, batch_size)
    return float(eval_ensemble_on_test(models, loader))


def _eval_fold_variant(
    variant: DeployVariant,
    test_paths: list[str],
    test_labels: list[int],
    args,
) -> dict:
    from eval_herlev_ensemble import eval_method

    print(f"\n--- {variant.label} | 折集成 ---")
    print("  测试分割：专家 GT")
    r_expert = eval_method(
        variant.method,
        test_paths,
        test_labels,
        args.data_root,
        args.expert_seg_cache,
        args.expert_ckpt_dir,
        args.folds,
        args.seed,
        args.batch_size,
        args.ensemble,
    )
    print("  测试分割：PGU 预测")
    r_pgu = eval_method(
        variant.method,
        test_paths,
        test_labels,
        args.data_root,
        args.pgu_seg_cache,
        args.expert_ckpt_dir,
        args.folds,
        args.seed,
        args.batch_size,
        args.ensemble,
    )
    acc_e = r_expert["ensemble_test_acc"]
    acc_p = r_pgu["ensemble_test_acc"]
    gap = float(acc_e - acc_p) if acc_e is not None and acc_p is not None else None
    return {
        "variant": variant.key,
        "label": variant.label,
        "method": variant.method,
        "ensemble": variant.ensemble,
        "expert_seg_cache": args.expert_seg_cache,
        "pgu_seg_cache": args.pgu_seg_cache,
        "expert_seg_test_acc": acc_e,
        "pgu_seg_test_acc": acc_p,
        "gap": gap,
        "detail_expert": r_expert,
        "detail_pgu": r_pgu,
    }


def _eval_swa_variant(
    variant: DeployVariant,
    test_paths: list[str],
    test_labels: list[int],
    args,
) -> dict:
    print(f"\n--- {variant.label} ---")
    swa_models = load_fold_swa_models(
        variant.method, args.expert_gray_swa_dir, args.folds, args.seed
    )
    print("  测试分割：专家 GT")
    acc_e = _eval_ensemble_on_cache(
        swa_models,
        variant.method,
        test_paths,
        test_labels,
        args.data_root,
        args.expert_seg_cache,
        args.batch_size,
    )
    print(f"    expert seg: {acc_e:.4f}")
    print("  测试分割：PGU 预测")
    acc_p = _eval_ensemble_on_cache(
        swa_models,
        variant.method,
        test_paths,
        test_labels,
        args.data_root,
        args.pgu_seg_cache,
        args.batch_size,
    )
    print(f"    PGU seg:    {acc_p:.4f}")
    gap = float(acc_e - acc_p)
    return {
        "variant": variant.key,
        "label": variant.label,
        "method": variant.method,
        "ensemble": variant.ensemble,
        "expert_seg_cache": args.expert_seg_cache,
        "pgu_seg_cache": args.pgu_seg_cache,
        "expert_seg_test_acc": float(acc_e),
        "pgu_seg_test_acc": float(acc_p),
        "gap": gap,
        "expert_gray_swa_dir": args.expert_gray_swa_dir,
    }


def run_full_deploy_gap(args) -> dict:
    all_paths, all_labels = collect_herlev_samples(args.data_root)
    _cv, test_paths, _cv_y, test_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=all_labels,
    )
    test_paths = list(test_paths)
    test_labels = list(test_labels)

    print(f"部署差距（完整）| device={DEVICE} | test n={len(test_paths)}")
    print(f"训练权重（固定）: {args.expert_ckpt_dir}")
    print(f"专家测试分割: {args.expert_seg_cache}")
    print(f"PGU  测试分割: {args.pgu_seg_cache}")

    variants: dict[str, dict] = {}
    for spec in DEPLOY_VARIANTS:
        if spec.ensemble == "fold":
            variants[spec.key] = _eval_fold_variant(spec, test_paths, test_labels, args)
        elif spec.ensemble == "fold_swa":
            variants[spec.key] = _eval_swa_variant(spec, test_paths, test_labels, args)
        else:
            raise ValueError(spec.ensemble)

    return {
        "protocol": "deploy_gap_expert_weights_x_test_seg_cache",
        "description": (
            "Expert-trained classifiers; only test-time segmentation cache switches "
            "(expert GT vs PGU predicted). Three inference configs: onehot fold, "
            "gray fold, gray per-fold SWA ensemble."
        ),
        "seed": args.seed,
        "test_size": args.test_size,
        "n_test": len(test_paths),
        "n_folds": args.folds,
        "expert_ckpt_dir": args.expert_ckpt_dir,
        "expert_gray_swa_dir": args.expert_gray_swa_dir,
        "expert_seg_cache": args.expert_seg_cache,
        "pgu_seg_cache": args.pgu_seg_cache,
        "variants": variants,
        "class_names": MERGED_CLASS_NAMES,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def print_deploy_gap_full_table(payload: dict) -> None:
    print("\n" + "=" * 88)
    print("实验 B：部署差距 — 专家分割训练权重 × 测试分割缓存（专家 GT test vs PGU test，无 TTA）")
    print("=" * 88)
    print(f"{'配置':<42} {'专家seg test':>14} {'PGU seg test':>14} {'差距(E−P)':>12}")
    print("-" * 88)
    for spec in DEPLOY_VARIANTS:
        v = payload["variants"][spec.key]
        print(
            f"{v['label']:<42} "
            f"{_fmt(v['expert_seg_test_acc']):>14} "
            f"{_fmt(v['pgu_seg_test_acc']):>14} "
            f"{_fmt(v['gap']):>12}"
        )
    print("-" * 88)
    print(
        "说明：分类权重均来自专家 GT 分割训练（checkpoints/expert）；"
        "仅 test 时分割缓存切换。差距 = 专家seg test − PGU seg test。"
    )


def _fmt(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:.2f}%"


def main():
    args = parse_args()
    config.relocate_args(
        args,
        "data_root",
        "expert_seg_cache",
        "pgu_seg_cache",
        "expert_ckpt_dir",
        "expert_gray_swa_dir",
    )
    payload = run_full_deploy_gap(args)
    print_deploy_gap_full_table(payload)

    out_path = args.out or os.path.join(
        args.expert_ckpt_dir,
        "deploy_gap_full.json",
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nJSON: {out_path}")


if __name__ == "__main__":
    main()
