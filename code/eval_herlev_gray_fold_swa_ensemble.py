"""
resnet_rgb_seg_gray：五折各自 SWA 后，再对 SWA 模型做 test 集成。

流程（固定 test 20%，seed=42，与 train_herlev_cv 一致）：
  1) 加载 checkpoints 各折权重 fold{k}.pth；
  2) 每折在 **整个 CV 池** 上做 SWA（初始化=该折权重）；
  3) 五折 SWA 模型概率平均 → 集成 test；
  4) 对照：未 SWA 的折模型集成（与 eval_herlev_ensemble 相同）。

用法：
  python eval_herlev_gray_fold_swa_ensemble.py
  python eval_herlev_gray_fold_swa_ensemble.py \\
    --seg-cache ../seg_cache/pgu \\
    --reuse-cv-dir ../checkpoints/pgu \\
    --out-ckpt-dir ../checkpoints/pgu_swa \\
    --seg-source pgu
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

from cervical_cell_classify import config
from cervical_cell_classify.dataset_herlev import MERGED_CLASS_NAMES, collect_herlev_samples
from cervical_cell_classify.herlev_swa import evaluate_loader, load_state_dict_flexible, run_swa_squeeze
from herlev_cv_eval import (
    build_cv_pool_train_loader,
    build_model,
    build_test_loader,
    eval_ensemble_on_test,
    eval_fold_checkpoints_on_test,
)
from train_baseline import FocalLoss, set_global_seed
from train_herlev_cv import DEVICE

METHOD = "resnet_rgb_seg_gray"


def run_per_fold_swa(
    fold: int,
    cv_paths: list[str],
    cv_labels: list[int],
    test_paths: list[str],
    test_labels: list[int],
    data_root: str,
    seg_cache: str,
    fold_ckpt_dir: str,
    out_ckpt_dir: str,
    seed: int,
    batch_size: int,
    swa_epochs: int,
    swa_lr: float,
    save_ckpt: bool,
) -> tuple[nn.Module, dict]:
    path = os.path.join(fold_ckpt_dir, METHOD, f"fold{fold}.pth")
    if not os.path.isfile(path):
        alt = config.locate_file(path)
        if alt.is_file():
            path = str(alt)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    print(f"\n--- fold {fold}: SWA init ← {path} ---")
    model = build_model(METHOD).to(DEVICE)
    load_state_dict_flexible(model, path, DEVICE)

    train_loader = build_cv_pool_train_loader(
        METHOD, cv_paths, cv_labels, data_root, seg_cache, batch_size, seed + fold * 997
    )
    swa_model = run_swa_squeeze(
        model, train_loader, DEVICE, epochs=swa_epochs, lr=swa_lr, criterion=FocalLoss()
    )

    swa_ckpt = None
    if save_ckpt:
        os.makedirs(os.path.join(out_ckpt_dir, METHOD), exist_ok=True)
        swa_ckpt = os.path.join(out_ckpt_dir, METHOD, f"fold{fold}_swa.pth")
        torch.save(swa_model.state_dict(), swa_ckpt)

    test_loader = build_test_loader(
        METHOD, test_paths, test_labels, data_root, seg_cache, batch_size
    )
    acc, _, _ = evaluate_loader(swa_model, test_loader, DEVICE, desc=f"gray_swa_f{fold}")
    print(f"  fold{fold} SWA@test: {acc:.4f}")

    stats = {
        "fold": fold,
        "init_checkpoint": path,
        "swa_checkpoint": swa_ckpt,
        "fold_swa_test_acc": float(acc),
    }
    return swa_model, stats


def main():
    p = argparse.ArgumentParser(description="gray 每折 SWA 后集成评估")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--data-root", type=str, default=str(config.HERLEV_DATA_ROOT))
    p.add_argument("--seg-cache", type=str, default=str(config.HERLEV_SEG_CACHE_ROOT))
    p.add_argument(
        "--reuse-cv-dir",
        type=str,
        default=str(config.HERLEV_CV_CHECKPOINTS_DIR),
        help="五折预训练权重目录",
    )
    p.add_argument(
        "--out-ckpt-dir",
        type=str,
        default=str(config.HERLEV_GRAY_FOLD_SWA_DIR),
        help="各折 SWA 后权重保存目录",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--swa-epochs", type=int, default=15)
    p.add_argument("--swa-lr", type=float, default=1e-5)
    p.add_argument("--no-save-checkpoints", action="store_true")
    p.add_argument(
        "--seg-source",
        type=str,
        default="expert",
        choices=("expert", "pgu"),
        help="写入 JSON 的分割源标签（expert=GT, pgu=预测）",
    )
    args = p.parse_args()
    config.relocate_args(args, "data_root", "seg_cache", "reuse_cv_dir", "out_ckpt_dir")

    set_global_seed(args.seed)
    all_paths, all_labels = collect_herlev_samples(args.data_root)
    cv_paths, test_paths, cv_labels, test_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=all_labels,
    )
    cv_paths = list(cv_paths)
    cv_labels = list(cv_labels)
    test_paths = list(test_paths)
    test_labels = list(test_labels)

    print(f"方法: {METHOD} | device: {DEVICE}")
    print(f"CV池={len(cv_paths)} test={len(test_paths)} | 折权重: {args.reuse_cv_dir}")

    print("\n" + "#" * 60 + "\n# 对照：原始五折模型（无 SWA）\n" + "#" * 60)
    baseline = eval_fold_checkpoints_on_test(
        METHOD,
        test_paths,
        test_labels,
        args.data_root,
        args.seg_cache,
        args.reuse_cv_dir,
        args.folds,
        args.seed,
        args.batch_size,
        reuse_cv_dir=None,
    )
    baseline.pop("fold_models", None)
    baseline.pop("test_loader", None)

    test_loader = build_test_loader(
        METHOD, test_paths, test_labels, args.data_root, args.seg_cache, args.batch_size
    )

    print("\n" + "#" * 60 + "\n# 每折 SWA → 再集成\n" + "#" * 60)
    swa_models: list[nn.Module] = []
    per_fold: list[dict] = []
    for k in range(args.folds):
        swa_m, st = run_per_fold_swa(
            k,
            cv_paths,
            cv_labels,
            test_paths,
            test_labels,
            args.data_root,
            args.seg_cache,
            args.reuse_cv_dir,
            args.out_ckpt_dir,
            args.seed,
            args.batch_size,
            args.swa_epochs,
            args.swa_lr,
            save_ckpt=not args.no_save_checkpoints,
        )
        swa_models.append(swa_m)
        per_fold.append(st)

    fold_swa_accs = [x["fold_swa_test_acc"] for x in per_fold]
    ens_swa = eval_ensemble_on_test(swa_models, test_loader)

    result = {
        "method": METHOD,
        "seg_source": args.seg_source,
        "seg_cache": args.seg_cache,
        "reuse_cv_dir": args.reuse_cv_dir,
        "out_ckpt_dir": args.out_ckpt_dir,
        "protocol": "per_fold_swa_on_cv_pool_then_ensemble_on_fixed_test",
        "seed": args.seed,
        "test_size": args.test_size,
        "n_folds": args.folds,
        "n_cv_pool": len(cv_paths),
        "n_test": len(test_paths),
        "swa_epochs": args.swa_epochs,
        "swa_lr": args.swa_lr,
        "baseline_fold_eval": baseline,
        "per_fold_swa": per_fold,
        "fold_swa_test_acc_mean": float(np.mean(fold_swa_accs)),
        "fold_swa_test_acc_std": float(np.std(fold_swa_accs, ddof=1)) if len(fold_swa_accs) > 1 else 0.0,
        "ensemble_swa_test_acc": float(ens_swa),
    }

    out_path = os.path.join(
        args.out_ckpt_dir,
        "gray_fold_swa_ensemble.json",
    )
    os.makedirs(args.out_ckpt_dir, exist_ok=True)
    payload = {
        "dataset": "Herlev",
        "class_names": MERGED_CLASS_NAMES,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **result,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    print("\n" + "=" * 60)
    print("汇总 @ 固定 test")
    print("=" * 60)
    print(f"  原始折均 test     : {baseline['fold_test_acc_mean']:.4f} ± {baseline['fold_test_acc_std']:.4f}")
    print(f"  原始集成 test     : {baseline['ensemble_test_acc']:.4f}")
    print(f"  每折SWA 折均 test : {result['fold_swa_test_acc_mean']:.4f} ± {result['fold_swa_test_acc_std']:.4f}")
    print(f"  每折SWA 集成 test : {result['ensemble_swa_test_acc']:.4f}")
    print(f"\nJSON: {out_path}")


if __name__ == "__main__":
    main()
