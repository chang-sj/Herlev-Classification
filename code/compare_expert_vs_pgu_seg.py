"""
对比实验：专家分割 vs PGU 预测分割作为分类多通道输入。

实验 A — 分割源训练对比（同协议、同固定 test）：
  - 专家 GT 分割缓存训练的模型（checkpoints/expert）
  - PGU 预测分割缓存训练的模型（checkpoints/pgu）
  在同一固定 test 上比较 CV val / 折集成 test / gray+SWA 集成 test（无池重训、无 TTA）。

实验 B — 部署差距（专家分割训练的分类权重固定，仅切换测试时分割缓存）：
  - 专家 GT 分割 test 缓存 vs PGU 预测分割 test 缓存
  - 三种推理配置：resnet_rgb_seg / resnet_rgb_seg_gray / resnet_rgb_seg_gray_SWA

用法：
  python compare_expert_vs_pgu_seg.py --seed 42
  python compare_expert_vs_pgu_seg.py --seed 42 --run-deploy-gap
  python eval_deploy_gap.py --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from cervical_cell_classify import config

SEG_METHODS = ("resnet_rgb", "resnet_rgb_seg", "resnet_rgb_seg_gray")
GRAY_SWA_LABEL = "resnet_rgb_seg_gray_SWA"
GRAY_SWA_METHOD = "resnet_rgb_seg_gray"


def _default_swa_json(swa_dir: str, seed: int, test_size: float) -> str:
    return os.path.join(swa_dir, "gray_fold_swa_ensemble.json")


def _default_deploy_gap_json(ckpt_dir: str, seed: int, test_size: float) -> str:
    return os.path.join(ckpt_dir, "deploy_gap_full.json")


def load_json(path: str) -> dict:
    if not os.path.isfile(path):
        alt = config.locate_file(path)
        if alt.is_file():
            path = str(alt)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"缺少结果文件: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt_pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:.2f}%"


def fmt_cv(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "—"
    if std is None:
        return fmt_pct(mean)
    return f"{100.0 * mean:.2f}% ± {100.0 * std:.2f}%"


def _method_block(cv: dict | None, ens: dict | None, method: str) -> dict:
    out: dict = {
        "cv_val_mean": None,
        "cv_val_std": None,
        "ensemble_test_acc": None,
    }
    if cv and method in cv.get("methods", {}):
        m = cv["methods"][method]
        out["cv_val_mean"] = m.get("val_acc_mean")
        out["cv_val_std"] = m.get("val_acc_std")
    if ens and method in ens.get("methods", {}):
        out["ensemble_test_acc"] = ens["methods"][method].get("ensemble_test_acc")
    return out


def _gray_swa_block(swa: dict | None) -> dict:
    out = {"ensemble_swa_test_acc": None}
    if swa:
        out["ensemble_swa_test_acc"] = swa.get("ensemble_swa_test_acc")
    return out


def print_experiment_a_unified_table(
    expert_rows: dict,
    pgu_rows: dict,
    expert_swa: dict,
    pgu_swa: dict,
    methods: tuple[str, ...],
) -> None:
    """实验 A 汇总：rgb / onehot / gray / gray+SWA，专家 vs PGU 训练源对比（无 TTA、无池重训）。"""
    print("\n" + "=" * 92)
    print("实验 A：专家 vs PGU 分割训练对比 @ 固定 test（折集成 / SWA，无池重训、无 TTA）")
    print("=" * 92)
    hdr = (
        f"{'配置':<28} {'分割源':<8} {'CV val':>18} "
        f"{'折集成test':>12} {'SWA集成test':>14}"
    )
    print(hdr)
    print("-" * 92)

    for method in methods:
        for src_name, block in (("expert", expert_rows[method]), ("pgu", pgu_rows[method])):
            print(
                f"{method:<28} {src_name:<8} "
                f"{fmt_cv(block['cv_val_mean'], block['cv_val_std']):>18} "
                f"{fmt_pct(block['ensemble_test_acc']):>12} "
                f"{'—':>14}"
            )
        e, p = expert_rows[method], pgu_rows[method]
        if e["ensemble_test_acc"] is not None and p["ensemble_test_acc"] is not None:
            gap = e["ensemble_test_acc"] - p["ensemble_test_acc"]
            print(f"{'':28} {'Δ(E−P)':<8} {'':>18} {fmt_pct(gap):>12}")
        print("-" * 92)

    for src_name, block in (("expert", expert_swa), ("pgu", pgu_swa)):
        print(
            f"{GRAY_SWA_LABEL:<28} {src_name:<8} "
            f"{'—':>18} "
            f"{'—':>12} "
            f"{fmt_pct(block['ensemble_swa_test_acc']):>14}"
        )
    e, p = expert_swa, pgu_swa
    if e["ensemble_swa_test_acc"] is not None and p["ensemble_swa_test_acc"] is not None:
        gap = e["ensemble_swa_test_acc"] - p["ensemble_swa_test_acc"]
        print(f"{'':28} {'Δ(E−P)':<8} {'':>18} {'':>12} {fmt_pct(gap):>14}")
    print("-" * 92)
    print("说明：训练分割源不同（专家 GT vs PGU 预测）；测试集与折集成协议相同。")


def print_deploy_gap_full_table(gap_full: dict) -> None:
    from eval_deploy_gap import print_deploy_gap_full_table as _print

    _print(gap_full)


def print_tables_summary() -> None:
    print(
        "\n对照说明：\n"
        "  表 A — 训练时分割源不同（专家 GT vs PGU 预测），权重各自独立训练。\n"
        "  表 B — 权重均为专家 GT 分割训练；仅 test 时分割缓存切换（专家 seg vs PGU seg）。"
    )


def run_deploy_gap(args) -> dict:
    from argparse import Namespace

    from eval_deploy_gap import run_full_deploy_gap

    gap_args = Namespace(
        seed=args.seed,
        test_size=args.test_size,
        folds=args.folds,
        batch_size=args.batch_size,
        ensemble=args.ensemble,
        data_root=args.data_root,
        expert_seg_cache=args.expert_seg_cache,
        pgu_seg_cache=args.pgu_seg_cache,
        expert_ckpt_dir=args.expert_ckpt_dir,
        expert_gray_swa_dir=args.expert_gray_swa_dir,
        out=args.deploy_gap_json,
    )
    return run_full_deploy_gap(gap_args)


def parse_args():
    p = argparse.ArgumentParser(description="专家分割 vs PGU 预测分割 分类对比")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--methods", type=str, default="resnet_rgb,resnet_rgb_seg,resnet_rgb_seg_gray")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ensemble", choices=("prob_avg", "vote"), default="prob_avg")
    p.add_argument("--data-root", type=str, default=str(config.HERLEV_DATA_ROOT))
    p.add_argument("--expert-seg-cache", type=str, default=str(config.HERLEV_SEG_CACHE_ROOT))
    p.add_argument("--pgu-seg-cache", type=str, default=str(config.HERLEV_SEG_CACHE_PGU_ROOT))
    p.add_argument("--expert-ckpt-dir", type=str, default=str(config.HERLEV_CV_CHECKPOINTS_DIR))
    p.add_argument("--pgu-ckpt-dir", type=str, default=str(config.HERLEV_CV_CHECKPOINTS_PGU_DIR))
    p.add_argument(
        "--expert-gray-swa-dir",
        type=str,
        default=str(config.HERLEV_GRAY_FOLD_SWA_DIR),
    )
    p.add_argument(
        "--pgu-gray-swa-dir",
        type=str,
        default=str(config.HERLEV_GRAY_FOLD_SWA_PGU_DIR),
    )
    p.add_argument("--expert-gray-swa-json", type=str, default=None)
    p.add_argument("--pgu-gray-swa-json", type=str, default=None)
    p.add_argument(
        "--expert-cv-json",
        type=str,
        default=None,
        help="默认 checkpoints/expert/cv_summary_herlev_5fold.json",
    )
    p.add_argument("--expert-ens-json", type=str, default=None)
    p.add_argument("--pgu-cv-json", type=str, default=None)
    p.add_argument("--pgu-ens-json", type=str, default=None)
    p.add_argument(
        "--run-deploy-gap",
        action="store_true",
        help="实验 B：专家训练权重 × 专家/PGU 测试分割（三种 seg 配置）",
    )
    p.add_argument("--deploy-gap-json", type=str, default=None)
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="对比结果 JSON（默认写到 expert ckpt 目录）",
    )
    return p.parse_args()


def _default_json(ckpt_dir: str, kind: str, seed: int, test_size: float) -> str:
    if kind == "cv":
        name = "cv_summary_herlev_5fold.json"
    else:
        name = "ensemble_prob_avg.json"
    return os.path.join(ckpt_dir, name)


def main():
    args = parse_args()
    config.relocate_args(
        args,
        "data_root",
        "expert_seg_cache",
        "pgu_seg_cache",
        "expert_ckpt_dir",
        "pgu_ckpt_dir",
        "expert_gray_swa_dir",
        "pgu_gray_swa_dir",
    )
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())

    expert_cv_path = args.expert_cv_json or _default_json(
        args.expert_ckpt_dir, "cv", args.seed, args.test_size
    )
    expert_ens_path = args.expert_ens_json or _default_json(
        args.expert_ckpt_dir, "ens", args.seed, args.test_size
    )
    pgu_cv_path = args.pgu_cv_json or _default_json(
        args.pgu_ckpt_dir, "cv", args.seed, args.test_size
    )
    pgu_ens_path = args.pgu_ens_json or _default_json(
        args.pgu_ckpt_dir, "ens", args.seed, args.test_size
    )

    payload: dict = {
        "seed": args.seed,
        "test_size": args.test_size,
        "experiment_a_train_source": {},
        "experiment_a_gray_swa": {},
        "experiment_b_deploy_gap_full": None,
        "paths": {
            "expert_cv": expert_cv_path,
            "expert_ens": expert_ens_path,
            "pgu_cv": pgu_cv_path,
            "pgu_ens": pgu_ens_path,
            "expert_gray_swa": args.expert_gray_swa_json
            or _default_swa_json(args.expert_gray_swa_dir, args.seed, args.test_size),
            "pgu_gray_swa": args.pgu_gray_swa_json
            or _default_swa_json(args.pgu_gray_swa_dir, args.seed, args.test_size),
            "deploy_gap_full": args.deploy_gap_json
            or _default_deploy_gap_json(args.expert_ckpt_dir, args.seed, args.test_size),
            "expert_seg_cache": args.expert_seg_cache,
            "pgu_seg_cache": args.pgu_seg_cache,
            "expert_ckpt_dir": args.expert_ckpt_dir,
            "pgu_ckpt_dir": args.pgu_ckpt_dir,
            "expert_gray_swa_dir": args.expert_gray_swa_dir,
            "pgu_gray_swa_dir": args.pgu_gray_swa_dir,
        },
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    # 实验 A：若 JSON 齐全则汇总；缺文件时提示但不中断（可只跑 B）
    expert_rows: dict = {}
    pgu_rows: dict = {}
    expert_swa_block: dict = _gray_swa_block(None)
    pgu_swa_block: dict = _gray_swa_block(None)
    try:
        expert_cv = load_json(expert_cv_path)
        expert_ens = load_json(expert_ens_path) if config.locate_file(expert_ens_path).is_file() else None
        pgu_cv = load_json(pgu_cv_path)
        pgu_ens = load_json(pgu_ens_path) if config.locate_file(pgu_ens_path).is_file() else None
        for method in methods:
            expert_rows[method] = _method_block(expert_cv, expert_ens, method)
            pgu_rows[method] = _method_block(pgu_cv, pgu_ens, method)
            payload["experiment_a_train_source"][method] = {
                "expert": expert_rows[method],
                "pgu": pgu_rows[method],
            }
    except FileNotFoundError as e:
        print(f"[实验 A 跳过] {e}")
        print("[实验 A 跳过] 请先分别用专家 / PGU seg-cache 跑完 train_herlev_cv 与 eval_herlev_ensemble。")

    expert_swa_path = payload["paths"]["expert_gray_swa"]
    pgu_swa_path = payload["paths"]["pgu_gray_swa"]
    try:
        expert_swa_block = _gray_swa_block(load_json(expert_swa_path))
        pgu_swa_block = _gray_swa_block(load_json(pgu_swa_path))
        payload["experiment_a_gray_swa"] = {
            "expert": expert_swa_block,
            "pgu": pgu_swa_block,
        }
    except FileNotFoundError as e:
        print(f"[实验 A SWA 跳过] {e}")
        print(
            "请先运行 eval_herlev_gray_fold_swa_ensemble.py（专家）"
            "与 PGU 版（pipeline eval_pgu_swa 步骤）。"
        )

    if expert_rows and pgu_rows:
        print_experiment_a_unified_table(
            expert_rows, pgu_rows, expert_swa_block, pgu_swa_block, methods
        )

    run_b = args.run_deploy_gap
    deploy_gap_path = payload["paths"]["deploy_gap_full"]

    if run_b:
        gap_full = run_deploy_gap(args)
        payload["experiment_b_deploy_gap_full"] = gap_full
        print_deploy_gap_full_table(gap_full)
        Path(deploy_gap_path).parent.mkdir(parents=True, exist_ok=True)
        Path(deploy_gap_path).write_text(
            json.dumps(gap_full, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"\n实验 B 完整明细: {deploy_gap_path}")
    elif config.locate_file(deploy_gap_path).is_file():
        gap_full = load_json(deploy_gap_path)
        payload["experiment_b_deploy_gap_full"] = gap_full
        print_deploy_gap_full_table(gap_full)
    else:
        print(
            "\n[实验 B] 未找到 deploy_gap JSON。请加 --run-deploy-gap 运行完整部署差距评估，"
            "或先执行 eval_deploy_gap.py。"
        )

    print_tables_summary()

    out_path = args.out or os.path.join(
        args.expert_ckpt_dir,
        "compare_expert_vs_pgu_seg.json",
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n对比汇总: {out_path}")


if __name__ == "__main__":
    main()
