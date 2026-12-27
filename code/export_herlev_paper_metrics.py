"""
固定 test 集上导出逐类指标 JSON，并生成论文用混淆矩阵 / 对照图。

不接入 run_herlev_experiment；评估完成后单独运行即可。

默认三块内容（混淆矩阵各一张；柱状图按大类各一张，y 轴从 0 起）：
  1. 专家：fig_cm_expert_*.png + fig_accuracy_expert.png + fig_f1_expert.png
  2. PGU：fig_cm_pgu_*.png + fig_accuracy_pgu.png + fig_f1_pgu.png
  3. 表 A：fig_table_a_accuracy.png | 表 B：fig_deploy_gap_accuracy.png + fig_cm_deploy_*

用法（分类项目根目录）：
  python export_herlev_paper_metrics.py

远程示例（GPU1）：
  cd .../New_Cervical_Cell_Classify_v4
  CUDA_VISIBLE_DEVICES=1 /opt/conda/envs/py311_torch2.6/bin/python export_herlev_paper_metrics.py \\
    --data-root .../Herlev_Classify/data/Herlev/images \\
    --seg-cache ../seg_cache/expert \\
    --pgu-seg-cache ../seg_cache/pgu \\
    --checkpoint-dir ../checkpoints/expert \\
    --pgu-checkpoint-dir ../checkpoints/pgu \\
    --gray-swa-dir ../checkpoints/expert_swa \\
    --pgu-gray-swa-dir ../checkpoints/pgu_swa
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from cervical_cell_classify import config
from cervical_cell_classify.dataset_herlev import collect_herlev_samples
from cervical_cell_classify.herlev_swa import load_state_dict_flexible
from eval_deploy_gap import DEPLOY_VARIANTS, DeployVariant
from herlev_cv_eval import (
    build_model,
    build_test_loader,
    load_fold_swa_models,
)
from train_herlev_cv import ALL_METHODS, DEVICE

FOLD_METHODS = ALL_METHODS
SWA_METHOD_KEY = "resnet_rgb_seg_gray_SWA"
SWA_BASE_METHOD = "resnet_rgb_seg_gray"

DEFAULT_CLASS_LABELS = ("Normal", "LSIL", "HSIL+")

# 与 paper_assets/fig_main_results.png、fig_f1_comparison.png 一致
PAPER_BLUE_LIGHT = "#8ecae6"  # RGB / Expert / CV val
PAPER_BLUE_MID = "#219ebc"    # RGB+one-hot
PAPER_BLUE_DARK = "#023047"   # RGB+region-gray
PAPER_GREEN = "#588157"       # RGB+gray+SWA / Ensemble test / PGU

METHOD_PLOT_SHORT = {
    "resnet_rgb": "RGB",
    "resnet_rgb_seg": "RGB+one-hot",
    "resnet_rgb_seg_gray": "RGB+region-gray",
    SWA_METHOD_KEY: "RGB+gray+SWA",
}

METHOD_PLOT_COLORS = {
    "resnet_rgb": PAPER_BLUE_LIGHT,
    "resnet_rgb_seg": PAPER_BLUE_MID,
    "resnet_rgb_seg_gray": PAPER_BLUE_DARK,
    SWA_METHOD_KEY: PAPER_GREEN,
}

COMPARE_COLORS = {
    "expert": PAPER_BLUE_LIGHT,
    "pgu": PAPER_GREEN,
}

METRIC_COLORS = {
    "precision": PAPER_BLUE_MID,
    "recall": PAPER_BLUE_LIGHT,
    "f1": PAPER_GREEN,
}

BAR_WIDTH_SINGLE = 0.52
BAR_WIDTH_PAIR = 0.30
BAR_WIDTH_GROUP = 0.17
BAR_EDGE = "white"
BAR_EDGE_LW = 0.6

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    }
)

DEPLOY_VARIANT_SHORT = {
    "rgb_seg_fold": "one-hot",
    "gray_fold": "region-gray",
    "gray_swa": "gray+SWA",
}

METHOD_FILE_SLUG = {
    "resnet_rgb": "rgb",
    "resnet_rgb_seg": "rgb_seg",
    "resnet_rgb_seg_gray": "rgb_seg_gray",
    SWA_METHOD_KEY: "swa",
}


@dataclass(frozen=True)
class EvalPaths:
    seg_cache: str
    checkpoint_dir: str
    gray_swa_dir: str


def parse_args():
    code_root = Path(__file__).resolve().parent
    paper_assets = code_root.parent / "paper_assets"
    p = argparse.ArgumentParser(
        description="导出 Herlev 专家/PGU/部署差距逐类指标与论文图",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--data-root", type=str, default=str(config.HERLEV_DATA_ROOT))
    p.add_argument(
        "--seg-cache",
        type=str,
        default=str(config.HERLEV_SEG_CACHE_ROOT),
        help="专家 GT 分割缓存",
    )
    p.add_argument(
        "--pgu-seg-cache",
        type=str,
        default=str(config.HERLEV_SEG_CACHE_PGU_ROOT),
        help="PGU 预测分割缓存",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(config.HERLEV_CV_CHECKPOINTS_DIR),
        help="专家 GT 训练分类权重",
    )
    p.add_argument(
        "--pgu-checkpoint-dir",
        type=str,
        default=str(config.HERLEV_CV_CHECKPOINTS_PGU_DIR),
        help="PGU 分割训练分类权重",
    )
    p.add_argument(
        "--gray-swa-dir",
        type=str,
        default=str(config.HERLEV_GRAY_FOLD_SWA_DIR),
        help="专家 gray SWA 权重",
    )
    p.add_argument(
        "--pgu-gray-swa-dir",
        type=str,
        default=str(config.HERLEV_GRAY_FOLD_SWA_PGU_DIR),
        help="PGU gray SWA 权重",
    )
    p.add_argument(
        "--methods",
        type=str,
        default="all",
        help="all 或逗号分隔：resnet_rgb,resnet_rgb_seg,resnet_rgb_seg_gray,swa",
    )
    p.add_argument(
        "--class-labels",
        type=str,
        default=",".join(DEFAULT_CLASS_LABELS),
        help="绘图/JSON 类别显示名（顺序 0,1,2）",
    )
    p.add_argument(
        "--out-json",
        type=str,
        default=str(paper_assets / "per_class_metrics.json"),
        help="专家侧逐类 JSON（兼容论文 VerbatimInput）",
    )
    p.add_argument(
        "--out-json-pgu",
        type=str,
        default=str(paper_assets / "per_class_metrics_pgu.json"),
    )
    p.add_argument(
        "--out-json-deploy",
        type=str,
        default=str(paper_assets / "deploy_gap_metrics.json"),
    )
    p.add_argument(
        "--out-json-combined",
        type=str,
        default=str(paper_assets / "paper_metrics.json"),
        help="专家 + PGU + 部署差距汇总 JSON",
    )
    p.add_argument("--out-dir", type=str, default=str(paper_assets))
    p.add_argument("--skip-pgu", action="store_true", help="跳过 PGU 表 A 导出")
    p.add_argument("--skip-deploy-gap", action="store_true", help="跳过表 B 部署差距")
    p.add_argument("--no-plot-swa", action="store_true", help="不生成 SWA 相关图")
    p.add_argument(
        "--no-plot-all",
        action="store_true",
        help="不生成 RGB / one-hot / region-gray 相关图（仍保留 SWA）",
    )
    p.add_argument("--no-plot-bars", action="store_true", help="不生成柱状图（仅混淆矩阵）")
    p.add_argument("--no-plot-table-a", action="store_true", help="不生成表 A 逐方法准确率柱图")
    p.add_argument("--no-plot-deploy", action="store_true", help="不生成部署差距图")
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args()


def parse_method_keys(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return [*FOLD_METHODS, SWA_METHOD_KEY]
    keys: list[str] = []
    alias = {"swa": SWA_METHOD_KEY, "gray_swa": SWA_METHOD_KEY}
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        name = alias.get(name.lower(), name)
        if name not in (*FOLD_METHODS, SWA_METHOD_KEY):
            raise ValueError(f"未知方法: {name}")
        if name not in keys:
            keys.append(name)
    return keys


def load_fold_checkpoints(
    method: str,
    ckpt_dir: str,
    n_folds: int,
    seed: int,
) -> list[nn.Module]:
    models: list[nn.Module] = []
    missing: list[int] = []
    for k in range(n_folds):
        path = os.path.join(ckpt_dir, method, f"fold{k}.pth")
        if not os.path.isfile(path):
            alt = config.locate_file(path)
            if alt.is_file():
                path = str(alt)
        if not os.path.isfile(path):
            missing.append(k)
            continue
        model = build_model(method).to(DEVICE)
        load_state_dict_flexible(model, path, DEVICE)
        models.append(model)
    if missing:
        raise FileNotFoundError(f"{method} 缺少折权重 fold {missing} @ {ckpt_dir}")
    return models


def load_models_for_method(
    method_key: str,
    paths: EvalPaths,
    n_folds: int,
    seed: int,
) -> tuple[list[nn.Module], str]:
    if method_key == SWA_METHOD_KEY:
        return (
            load_fold_swa_models(SWA_BASE_METHOD, paths.gray_swa_dir, n_folds, seed),
            SWA_BASE_METHOD,
        )
    return load_fold_checkpoints(method_key, paths.checkpoint_dir, n_folds, seed), method_key


@torch.no_grad()
def predict_ensemble(
    fold_models: list[nn.Module],
    test_loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray]:
    for m in fold_models:
        m.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels, *_ in tqdm(test_loader, desc="ensemble_prob_avg", leave=False):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        batch_probs = [torch.softmax(m(images), dim=1) for m in fold_models]
        prob_stack = torch.stack(batch_probs, dim=0)
        pred = prob_stack.mean(dim=0).argmax(1)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(pred.cpu().tolist())
    return np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)


def confusion_matrix_counts(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_metrics_from_cm(cm: np.ndarray, class_labels: tuple[str, ...]) -> dict:
    n_classes = cm.shape[0]
    total = int(cm.sum())
    per_class: dict[str, dict] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    specificities: list[float] = []
    f1s: list[float] = []

    for i, label in enumerate(class_labels):
        tp = int(cm[i, i])
        row_sum = int(cm[i, :].sum())
        col_sum = int(cm[:, i].sum())
        fn = row_sum - tp
        fp = col_sum - tp
        tn = total - tp - fn - fp

        precision = tp / col_sum if col_sum else 0.0
        recall = tp / row_sum if row_sum else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        per_class[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1": float(f1),
            "support": row_sum,
        }
        precisions.append(precision)
        recalls.append(recall)
        specificities.append(specificity)
        f1s.append(f1)

    accuracy = float(np.trace(cm) / total) if total else 0.0
    return {
        "accuracy": accuracy,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_specificity": float(np.mean(specificities)),
        "macro_f1": float(np.mean(f1s)),
    }


def evaluate_method(
    method_key: str,
    test_paths: list[str],
    test_labels: list[int],
    data_root: str,
    paths: EvalPaths,
    class_labels: tuple[str, ...],
    n_folds: int,
    seed: int,
    batch_size: int,
) -> dict:
    fold_models, loader_method = load_models_for_method(method_key, paths, n_folds, seed)
    loader = build_test_loader(
        loader_method,
        test_paths,
        test_labels,
        data_root,
        paths.seg_cache,
        batch_size,
    )
    y_true, y_pred = predict_ensemble(fold_models, loader)
    metrics = per_class_metrics_from_cm(
        confusion_matrix_counts(y_true, y_pred, len(class_labels)),
        class_labels,
    )
    metrics["ensemble_test_acc_from_eval"] = metrics["accuracy"]
    return metrics


def evaluate_all_methods(
    method_keys: list[str],
    test_paths: list[str],
    test_labels: list[int],
    data_root: str,
    paths: EvalPaths,
    class_labels: tuple[str, ...],
    n_folds: int,
    seed: int,
    batch_size: int,
    label: str,
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for method_key in method_keys:
        print(f"\n>>> [{label}] {method_key}")
        results[method_key] = evaluate_method(
            method_key,
            test_paths,
            test_labels,
            data_root,
            paths,
            class_labels,
            n_folds,
            seed,
            batch_size,
        )
        m = results[method_key]
        print(
            f"    acc={m['accuracy']:.4f}  macro-F1={m['macro_f1']:.4f}  "
            f"cm={m['confusion_matrix']}"
        )
    return results


def evaluate_deploy_variant(
    variant: DeployVariant,
    test_paths: list[str],
    test_labels: list[int],
    data_root: str,
    expert_paths: EvalPaths,
    pgu_seg_cache: str,
    class_labels: tuple[str, ...],
    n_folds: int,
    seed: int,
    batch_size: int,
) -> dict:
    if variant.ensemble == "fold":
        fold_models = load_fold_checkpoints(
            variant.method,
            expert_paths.checkpoint_dir,
            n_folds,
            seed,
        )
        loader_method = variant.method
    elif variant.ensemble == "fold_swa":
        fold_models = load_fold_swa_models(
            variant.method,
            expert_paths.gray_swa_dir,
            n_folds,
            seed,
        )
        loader_method = variant.method
    else:
        raise ValueError(variant.ensemble)

    print(f"\n>>> [deploy] {variant.label}")
    expert_loader = build_test_loader(
        loader_method,
        test_paths,
        test_labels,
        data_root,
        expert_paths.seg_cache,
        batch_size,
    )
    pgu_loader = build_test_loader(
        loader_method,
        test_paths,
        test_labels,
        data_root,
        pgu_seg_cache,
        batch_size,
    )
    y_true_e, y_pred_e = predict_ensemble(fold_models, expert_loader)
    y_true_p, y_pred_p = predict_ensemble(fold_models, pgu_loader)

    metrics_expert = per_class_metrics_from_cm(
        confusion_matrix_counts(y_true_e, y_pred_e, len(class_labels)),
        class_labels,
    )
    metrics_pgu = per_class_metrics_from_cm(
        confusion_matrix_counts(y_true_p, y_pred_p, len(class_labels)),
        class_labels,
    )
    acc_e = metrics_expert["accuracy"]
    acc_p = metrics_pgu["accuracy"]
    print(f"    expert seg test={acc_e:.4f}  PGU seg test={acc_p:.4f}  gap={acc_e - acc_p:.4f}")

    return {
        "variant": variant.key,
        "label": variant.label,
        "method": variant.method,
        "ensemble": variant.ensemble,
        "expert_seg_cache": expert_paths.seg_cache,
        "pgu_seg_cache": pgu_seg_cache,
        "expert_seg_test_acc": acc_e,
        "pgu_seg_test_acc": acc_p,
        "gap": float(acc_e - acc_p),
        "expert_test_metrics": metrics_expert,
        "pgu_test_metrics": metrics_pgu,
    }


def build_side_payload(
    results: dict[str, dict],
    seg_source: str,
    paths: EvalPaths,
    n_test: int,
    seed: int,
    class_labels: tuple[str, ...],
) -> dict:
    return {
        "dataset": "Herlev",
        "seg_source": seg_source,
        "n_test": n_test,
        "seed": seed,
        "class_labels": list(class_labels),
        "seg_cache": paths.seg_cache,
        "checkpoint_dir": paths.checkpoint_dir,
        "gray_swa_dir": paths.gray_swa_dir,
        "methods": results,
    }


def _style_percent_axis(ax, ylabel: str = "Score (%)") -> None:
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.set_axisbelow(True)


def _annotate_bar_values(ax, x_positions, values: list[float], offset: float = 1.2) -> None:
    for x, v in zip(x_positions, values):
        if v <= 0:
            continue
        ax.text(
            x,
            min(v + offset, 99.5),
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#333333",
        )


def _legend_kwargs(*, below: bool = False, ncol: int = 3) -> dict:
    if below:
        return {
            "loc": "upper center",
            "bbox_to_anchor": (0.5, -0.12),
            "ncol": ncol,
            "frameon": False,
            "fontsize": 9,
            "handlelength": 1.3,
            "columnspacing": 1.1,
        }
    return {
        "loc": "upper left",
        "bbox_to_anchor": (1.02, 1.0),
        "borderaxespad": 0.0,
        "frameon": False,
        "fontsize": 9,
        "handlelength": 1.3,
    }


def _draw_bars(ax, x, heights, color, width=BAR_WIDTH_SINGLE):
    return ax.bar(
        x,
        heights,
        width=width,
        color=color,
        edgecolor=BAR_EDGE,
        linewidth=BAR_EDGE_LW,
        zorder=3,
    )


def plot_confusion_matrix_only(
    metrics: dict,
    class_labels: tuple[str, ...],
    title: str,
    out_path: Path,
    dpi: int,
) -> None:
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    acc_pct = metrics["accuracy"] * 100.0

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_labels)))
    ax.set_yticks(range(len(class_labels)))
    ax.set_xticklabels(class_labels)
    ax.set_yticklabels(class_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title}\nacc = {acc_pct:.2f}%")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() * 0.55 else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color, fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_prf_bars(
    metrics: dict,
    class_labels: tuple[str, ...],
    title: str,
    out_path: Path,
    dpi: int,
) -> None:
    """单方法：各类 Precision / Recall / F1（一张柱图）。"""
    per_class = metrics["per_class"]
    x = np.arange(len(class_labels))
    width = BAR_WIDTH_GROUP
    prec = [per_class[l]["precision"] * 100 for l in class_labels]
    rec = [per_class[l]["recall"] * 100 for l in class_labels]
    f1 = [per_class[l]["f1"] * 100 for l in class_labels]

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _draw_bars(ax, x - width, prec, METRIC_COLORS["precision"], width=width)
    _draw_bars(ax, x, rec, METRIC_COLORS["recall"], width=width)
    _draw_bars(ax, x + width, f1, METRIC_COLORS["f1"], width=width)
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    _style_percent_axis(ax)
    acc_pct = metrics["accuracy"] * 100.0
    ax.set_title(f"{title}\nensemble acc = {acc_pct:.2f}%")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=METRIC_COLORS[k]) for k in ("precision", "recall", "f1")
    ]
    ax.legend(handles, ["Precision", "Recall", "F1"], **_legend_kwargs(below=True))
    fig.subplots_adjust(bottom=0.24)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_method_accuracy_bars(
    results: dict[str, dict],
    method_keys: list[str],
    title: str,
    out_path: Path,
    dpi: int,
) -> None:
    """同侧多种方法：集成 test 准确率（一张柱图）。"""
    keys = [k for k in method_keys if k in results]
    if not keys:
        return
    labels = [METHOD_PLOT_SHORT[k] for k in keys]
    vals = [results[k]["accuracy"] * 100 for k in keys]
    colors = [METHOD_PLOT_COLORS.get(k, PAPER_BLUE_MID) for k in keys]

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    x = np.arange(len(keys))
    _draw_bars(ax, x, vals, colors, width=BAR_WIDTH_SINGLE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    _style_percent_axis(ax, "Ensemble test accuracy (%)")
    _annotate_bar_values(ax, x, vals)
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_f1_comparison_all_methods(
    results: dict[str, dict],
    method_keys: list[str],
    class_labels: tuple[str, ...],
    title: str,
    out_path: Path,
    dpi: int,
) -> None:
    """同侧多种方法：逐类 F1 对比（一张柱图）。"""
    keys = [k for k in method_keys if k in results]
    if not keys:
        return
    n_methods = len(keys)
    x = np.arange(len(class_labels))
    group_width = 0.72
    bar_width = group_width / n_methods

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for i, method_key in enumerate(keys):
        offset = (i - (n_methods - 1) / 2) * bar_width
        f1_vals = [results[method_key]["per_class"][label]["f1"] * 100 for label in class_labels]
        _draw_bars(
            ax,
            x + offset,
            f1_vals,
            METHOD_PLOT_COLORS.get(method_key, PAPER_BLUE_MID),
            width=bar_width * 0.92,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    _style_percent_axis(ax, "F1 (%)")
    ax.set_title(title)
    ax.legend(
        [METHOD_PLOT_SHORT[k] for k in keys],
        **_legend_kwargs(below=True, ncol=len(keys)),
    )
    fig.subplots_adjust(bottom=0.24)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_table_a_accuracy_combined(
    expert_results: dict[str, dict],
    pgu_results: dict[str, dict],
    method_keys: list[str],
    out_path: Path,
    dpi: int,
) -> None:
    """表 A：四种方法 Expert vs PGU 准确率（一张柱图）。"""
    keys = [k for k in method_keys if k in expert_results and k in pgu_results]
    if not keys:
        return
    labels = [METHOD_PLOT_SHORT[k] for k in keys]
    x = np.arange(len(keys))
    width = BAR_WIDTH_PAIR
    expert_acc = [expert_results[k]["accuracy"] * 100 for k in keys]
    pgu_acc = [pgu_results[k]["accuracy"] * 100 for k in keys]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    _draw_bars(ax, x - width / 2, expert_acc, COMPARE_COLORS["expert"], width=width)
    _draw_bars(ax, x + width / 2, pgu_acc, COMPARE_COLORS["pgu"], width=width)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    _style_percent_axis(ax, "Ensemble test accuracy (%)")
    _annotate_bar_values(ax, x - width / 2, expert_acc, offset=1.0)
    _annotate_bar_values(ax, x + width / 2, pgu_acc, offset=1.0)
    ax.set_title("Table A: training segmentation source comparison")
    ax.legend(["Expert GT seg", "PGU seg"], **_legend_kwargs(below=True))
    fig.subplots_adjust(bottom=0.24)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_deploy_gap_accuracy_combined(
    deploy_variants: dict[str, dict],
    out_path: Path,
    dpi: int,
) -> None:
    """表 B：三种配置 Expert vs PGU test 准确率（一张柱图）。"""
    keys = [v.key for v in DEPLOY_VARIANTS if v.key in deploy_variants]
    if not keys:
        return
    labels = [DEPLOY_VARIANT_SHORT[k] for k in keys]
    x = np.arange(len(keys))
    width = BAR_WIDTH_PAIR
    expert_acc = [deploy_variants[k]["expert_seg_test_acc"] * 100 for k in keys]
    pgu_acc = [deploy_variants[k]["pgu_seg_test_acc"] * 100 for k in keys]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    _draw_bars(ax, x - width / 2, expert_acc, COMPARE_COLORS["expert"], width=width)
    _draw_bars(ax, x + width / 2, pgu_acc, COMPARE_COLORS["pgu"], width=width)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    _style_percent_axis(ax, "Ensemble test accuracy (%)")
    _annotate_bar_values(ax, x - width / 2, expert_acc, offset=1.0)
    _annotate_bar_values(ax, x + width / 2, pgu_acc, offset=1.0)
    for i, gap in enumerate(deploy_variants[k]["gap"] * 100 for k in keys):
        ymax = max(expert_acc[i], pgu_acc[i])
        ax.text(i, min(ymax + 5.5, 98), f"Δ={gap:+.2f}", ha="center", fontsize=8.5, color="#444444")
    ax.set_title("Table B: deploy gap (expert-trained weights)")
    ax.legend(["Expert test seg", "PGU test seg"], **_legend_kwargs(below=True))
    fig.subplots_adjust(bottom=0.24)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _method_keys_in_results(results: dict[str, dict]) -> list[str]:
    return [k for k in (*FOLD_METHODS, SWA_METHOD_KEY) if k in results]


def _plotted_method_keys(results: dict[str, dict], args) -> list[str]:
    return [k for k in _method_keys_in_results(results) if _should_plot_method(k, args)]


def _should_plot_method(method_key: str, args) -> bool:
    if method_key == SWA_METHOD_KEY:
        return not args.no_plot_swa
    return not args.no_plot_all


def plot_side_figures(
    results: dict[str, dict],
    class_labels: tuple[str, ...],
    out_dir: Path,
    dpi: int,
    side_prefix: str,
    args,
    title_prefix: str = "",
) -> None:
    plotted_keys = _plotted_method_keys(results, args)
    for method_key in plotted_keys:
        slug = METHOD_FILE_SLUG[method_key]
        short = METHOD_PLOT_SHORT[method_key]
        title = f"{title_prefix}{short}"
        metrics = results[method_key]

        cm_path = out_dir / f"fig_cm_{side_prefix}_{slug}.png"
        plot_confusion_matrix_only(metrics, class_labels, title, cm_path, dpi)
        print(f"图  : {cm_path}")

        if side_prefix == "expert" and method_key == SWA_METHOD_KEY:
            legacy_cm = out_dir / "fig_confusion_swa.png"
            plot_confusion_matrix_only(metrics, class_labels, title, legacy_cm, dpi)
            print(f"图  : {legacy_cm} (legacy)")

    if args.no_plot_bars or not plotted_keys:
        return

    acc_path = out_dir / f"fig_accuracy_{side_prefix}.png"
    plot_method_accuracy_bars(
        results,
        plotted_keys,
        f"{title_prefix}Ensemble test accuracy".strip(),
        acc_path,
        dpi,
    )
    print(f"图  : {acc_path}")

    f1_path = out_dir / f"fig_f1_{side_prefix}.png"
    plot_f1_comparison_all_methods(
        results,
        plotted_keys,
        class_labels,
        f"{title_prefix}Per-class F1 comparison".strip(),
        f1_path,
        dpi,
    )
    print(f"图  : {f1_path}")

    if side_prefix == "expert" and SWA_METHOD_KEY in plotted_keys:
        swa_metrics = results[SWA_METHOD_KEY]
        legacy_metrics = out_dir / "fig_metrics_swa.png"
        plot_per_class_prf_bars(
            swa_metrics,
            class_labels,
            METHOD_PLOT_SHORT[SWA_METHOD_KEY],
            legacy_metrics,
            dpi,
        )
        print(f"图  : {legacy_metrics} (legacy SWA P/R/F1)")
        legacy_f1 = out_dir / "fig_f1_comparison.png"
        plot_f1_comparison_all_methods(
            results,
            plotted_keys,
            class_labels,
            "Per-class F1 comparison (all methods)",
            legacy_f1,
            dpi,
        )
        print(f"图  : {legacy_f1} (legacy)")


def plot_deploy_side_figures(
    deploy_variants: dict[str, dict],
    class_labels: tuple[str, ...],
    out_dir: Path,
    dpi: int,
    args,
) -> None:
    for spec in DEPLOY_VARIANTS:
        if spec.key not in deploy_variants:
            continue
        variant = deploy_variants[spec.key]
        vslug = spec.key

        for side_key, side_slug, side_title in (
            ("expert_test_metrics", "expert_seg", "Expert test seg"),
            ("pgu_test_metrics", "pgu_seg", "PGU test seg"),
        ):
            metrics = variant[side_key]
            title = f"Deploy | {DEPLOY_VARIANT_SHORT[vslug]} | {side_title}"
            cm_path = out_dir / f"fig_cm_deploy_{vslug}_{side_slug}.png"
            plot_confusion_matrix_only(metrics, class_labels, title, cm_path, dpi)
            print(f"图  : {cm_path}")

    if not args.no_plot_bars:
        acc_path = out_dir / "fig_deploy_gap_accuracy.png"
        plot_deploy_gap_accuracy_combined(deploy_variants, acc_path, dpi)
        print(f"图  : {acc_path}")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON: {path}")


def main() -> int:
    args = parse_args()
    config.relocate_args(
        args,
        "data_root",
        "seg_cache",
        "pgu_seg_cache",
        "checkpoint_dir",
        "pgu_checkpoint_dir",
        "gray_swa_dir",
        "pgu_gray_swa_dir",
    )
    method_keys = parse_method_keys(args.methods)
    class_labels = tuple(x.strip() for x in args.class_labels.split(",") if x.strip())
    if len(class_labels) != 3:
        raise ValueError("--class-labels 需要 3 个类别名")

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

    expert_paths = EvalPaths(args.seg_cache, args.checkpoint_dir, args.gray_swa_dir)
    pgu_paths = EvalPaths(args.pgu_seg_cache, args.pgu_checkpoint_dir, args.pgu_gray_swa_dir)
    out_dir = Path(args.out_dir)

    print("=" * 72)
    print("Herlev 逐类指标导出 + 论文图（专家 / PGU / 部署差距）")
    print("=" * 72)
    print(f"device             : {DEVICE}")
    print(f"test n             : {len(test_paths)} (seed={args.seed})")
    print(f"expert seg-cache   : {expert_paths.seg_cache}")
    print(f"pgu seg-cache      : {pgu_paths.seg_cache}")
    print(f"expert ckpt        : {expert_paths.checkpoint_dir}")
    print(f"pgu ckpt           : {pgu_paths.checkpoint_dir}")
    print("=" * 72)

    # --- 表 A 专家 ---
    expert_results = evaluate_all_methods(
        method_keys,
        test_paths,
        test_labels,
        args.data_root,
        expert_paths,
        class_labels,
        args.folds,
        args.seed,
        args.batch_size,
        "expert",
    )
    expert_payload = build_side_payload(
        expert_results,
        "expert_gt",
        expert_paths,
        len(test_paths),
        args.seed,
        class_labels,
    )
    expert_payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    write_json(Path(args.out_json), expert_payload)
    plot_side_figures(expert_results, class_labels, out_dir, args.dpi, "expert", args)

    # --- 表 A PGU ---
    pgu_results: dict[str, dict] | None = None
    if not args.skip_pgu:
        try:
            pgu_results = evaluate_all_methods(
                method_keys,
                test_paths,
                test_labels,
                args.data_root,
                pgu_paths,
                class_labels,
                args.folds,
                args.seed,
                args.batch_size,
                "pgu",
            )
            pgu_payload = build_side_payload(
                pgu_results,
                "pgu_pred",
                pgu_paths,
                len(test_paths),
                args.seed,
                class_labels,
            )
            pgu_payload["updated_at"] = datetime.now(timezone.utc).isoformat()
            write_json(Path(args.out_json_pgu), pgu_payload)
            plot_side_figures(
                pgu_results,
                class_labels,
                out_dir,
                args.dpi,
                "pgu",
                args,
                title_prefix="PGU | ",
            )
            if not args.no_plot_table_a:
                table_a_png = out_dir / "fig_table_a_accuracy.png"
                plot_table_a_accuracy_combined(
                    expert_results,
                    pgu_results,
                    _plotted_method_keys(expert_results, args),
                    table_a_png,
                    args.dpi,
                )
                print(f"图  : {table_a_png}")
        except FileNotFoundError as exc:
            print(f"[warn] PGU 评估跳过: {exc}")

    # --- 表 B 部署差距 ---
    deploy_variants: dict[str, dict] | None = None
    if not args.skip_deploy_gap:
        deploy_variants = {}
        for spec in DEPLOY_VARIANTS:
            deploy_variants[spec.key] = evaluate_deploy_variant(
                spec,
                test_paths,
                test_labels,
                args.data_root,
                expert_paths,
                args.pgu_seg_cache,
                class_labels,
                args.folds,
                args.seed,
                args.batch_size,
            )
        deploy_payload = {
            "protocol": "deploy_gap_expert_weights_x_test_seg_cache",
            "description": (
                "Expert-trained classifiers; only test-time segmentation cache switches. "
                "Includes full per-class metrics and confusion matrices."
            ),
            "seed": args.seed,
            "test_size": args.test_size,
            "n_test": len(test_paths),
            "n_folds": args.folds,
            "expert_ckpt_dir": expert_paths.checkpoint_dir,
            "expert_gray_swa_dir": expert_paths.gray_swa_dir,
            "expert_seg_cache": expert_paths.seg_cache,
            "pgu_seg_cache": args.pgu_seg_cache,
            "variants": deploy_variants,
            "class_labels": list(class_labels),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json(Path(args.out_json_deploy), deploy_payload)

        if not args.no_plot_deploy:
            plot_deploy_side_figures(deploy_variants, class_labels, out_dir, args.dpi, args)

    combined = {
        "dataset": "Herlev",
        "n_test": len(test_paths),
        "seed": args.seed,
        "class_labels": list(class_labels),
        "expert": expert_payload,
        "pgu": None,
        "deploy_gap": deploy_variants,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if pgu_results is not None:
        combined["pgu"] = build_side_payload(
            pgu_results,
            "pgu_pred",
            pgu_paths,
            len(test_paths),
            args.seed,
            class_labels,
        )
    write_json(Path(args.out_json_combined), combined)

    print("\n完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
