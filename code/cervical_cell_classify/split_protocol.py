"""
Herlev 分类项目统一划分协议（与 train_herlev_cv / eval_herlev_ensemble 一致）。

协议（默认 seed=42, test_size=0.2）：
  1) 全库按三分类标签分层留出固定 test（默认 20%）；
  2) 剩余为 CV 池（默认 80%）。

分类主实验在 CV 池上使用 StratifiedKFold（默认 5 折，每折约 1/5 作验证），
见 train_herlev_cv.py；这与论文正文「五折交叉验证」一致。

本模块 holdout_split() 另可将 CV 池按 val_frac（默认 0.25）再划一次
train/val，仅用于导出与 PGU-net 对齐的 split_manifest（单次 holdout），
不是五折 CV 的折内验证比例。

导出的 split_manifest.json 可供 PGU-net prepare / 预测缓存转换复用，
保证分割与分类使用同一批 test 样本。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split

from .dataset_herlev import MERGED_CLASS_NAMES, collect_herlev_samples

# 与 train_herlev_cv.CV_POOL_VAL_FRAC 保持一致
DEFAULT_CV_POOL_VAL_FRAC = 0.25


def holdout_split(
    all_paths: list[str],
    all_labels: list[int],
    *,
    test_size: float = 0.2,
    seed: int = 42,
    cv_pool_val_frac: float = DEFAULT_CV_POOL_VAL_FRAC,
) -> dict[str, Any]:
    """返回 train / val / test / cv_pool 路径与标签。"""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size 须在 (0, 1) 内")
    if not 0.0 < cv_pool_val_frac < 1.0:
        raise ValueError("cv_pool_val_frac 须在 (0, 1) 内")

    cv_paths, test_paths, cv_labels, test_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=test_size,
        random_state=seed,
        stratify=all_labels,
    )
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        cv_paths,
        cv_labels,
        test_size=cv_pool_val_frac,
        random_state=seed,
        stratify=cv_labels,
    )
    return {
        "train_paths": train_paths,
        "train_labels": train_labels,
        "val_paths": val_paths,
        "val_labels": val_labels,
        "test_paths": test_paths,
        "test_labels": test_labels,
        "cv_paths": cv_paths,
        "cv_labels": cv_labels,
    }


def _rel_key(path: str, data_root: str) -> str:
    return os.path.normpath(os.path.relpath(path, data_root)).replace("\\", "/")


def build_split_manifest(
    data_root: str,
    *,
    test_size: float = 0.2,
    seed: int = 42,
    cv_pool_val_frac: float = DEFAULT_CV_POOL_VAL_FRAC,
) -> dict[str, Any]:
    """扫描 Herlev 并生成可序列化的划分清单。"""
    data_root = os.path.abspath(data_root)
    all_paths, all_labels = collect_herlev_samples(data_root)
    split = holdout_split(
        all_paths,
        all_labels,
        test_size=test_size,
        seed=seed,
        cv_pool_val_frac=cv_pool_val_frac,
    )

    def pack(paths: list[str], labels: list[int]) -> list[dict[str, Any]]:
        rows = []
        for p, y in zip(paths, labels):
            rel = _rel_key(p, data_root)
            stem = Path(rel).with_suffix("").as_posix()
            class_folder = Path(rel).parts[0]
            rows.append(
                {
                    "rel_image": rel,
                    "rel_stem": stem,
                    "class_folder": class_folder,
                    "merged_label": int(y),
                    "merged_class": MERGED_CLASS_NAMES[int(y)],
                    "abs_image": os.path.abspath(p),
                }
            )
        return rows

    return {
        "protocol": "classify_v4_holdout",
        "description": (
            "Matches New_Cervical_Cell_Classify_v4: stratified holdout test, "
            "then stratified train/val on CV pool (same as pool-retrain)."
        ),
        "data_root": data_root,
        "seed": seed,
        "test_size": test_size,
        "cv_pool_val_frac": cv_pool_val_frac,
        "class_names": list(MERGED_CLASS_NAMES),
        "n_total": len(all_paths),
        "n_train": len(split["train_paths"]),
        "n_val": len(split["val_paths"]),
        "n_test": len(split["test_paths"]),
        "n_cv_pool": len(split["cv_paths"]),
        "train": pack(split["train_paths"], split["train_labels"]),
        "val": pack(split["val_paths"], split["val_labels"]),
        "test": pack(split["test_paths"], split["test_labels"]),
        "cv_pool": pack(split["cv_paths"], split["cv_labels"]),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def save_split_manifest(manifest: dict[str, Any], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"划分清单不存在: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
