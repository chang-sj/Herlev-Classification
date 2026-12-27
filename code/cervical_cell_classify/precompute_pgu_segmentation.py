"""
将 PGU-net 预测的 class-id 分割图转为分类项目可用的 3 通道 one-hot .pt 缓存。

PGU 类别 → 分类 3 类：
  0 background          → 0 background
  1 cytoplasm           → 1 cytoplasm
  2 large_nucleus       → 2 nucleus
  3 small_nucleus       → 2 nucleus

输入二选一：
  A) Pdata 编号图 + split_manifest（prepare --align-classify-split 写出的 pdata_index.json）
  B) 已按 Herlev 相对路径排布的预测 PNG（class_folder/stem.png）

用法（分类项目根目录）：
  python -m cervical_cell_classify.precompute_pgu_segmentation \\
    --pred-root pgu_net/outputs/aux_seg_classid \\
    --pdata-index pgu_net/data/Pdata/pdata_index.json \\
    --cache-root ../seg_cache/pgu
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from cervical_cell_classify import config

N_CLUSTERS = 3
# PGU 4-class → classify 3-class
PGU_TO_CLS = np.array([0, 1, 2, 2], dtype=np.int64)


def parse_args():
    p = argparse.ArgumentParser(description="PGU 预测分割 → seg_cache .pt（3 类 one-hot）")
    p.add_argument(
        "--pred-root",
        type=str,
        required=True,
        help="PGU --for-cls 输出根目录（含 train/val/test 子目录或扁平目录）",
    )
    p.add_argument(
        "--pdata-index",
        type=str,
        default=None,
        help="prepare_herlev_data 写出的 pdata_index.json（编号图 → 原始相对路径）",
    )
    p.add_argument(
        "--cache-root",
        type=str,
        default=str(config.HERLEV_SEG_CACHE_PGU_ROOT),
        help="输出 .pt 根目录（Herlev 相对路径布局）",
    )
    p.add_argument(
        "--size",
        type=int,
        default=256,
        help="缓存空间分辨率（与专家 GT 缓存一致，默认 256）",
    )
    p.add_argument(
        "--flat-herlev-layout",
        action="store_true",
        help="pred-root 下已是 class_folder/stem.png，无需 pdata_index",
    )
    return p.parse_args()


def classid_to_onehot(mask: np.ndarray, n_clusters: int = N_CLUSTERS) -> torch.Tensor:
    """mask: HxW uint8，值为分类 3 类 id。"""
    h, w = mask.shape
    onehot = np.zeros((n_clusters, h, w), dtype=np.float32)
    for c in range(n_clusters):
        onehot[c] = (mask == c).astype(np.float32)
    return torch.from_numpy(onehot)


def load_pgu_mask(path: Path, size: int) -> np.ndarray:
    arr = np.array(Image.open(path), dtype=np.int64)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    # 兼容 *80 旧格式
    if arr.max() > 3:
        arr = np.round(arr.astype(np.float64) / 80.0).astype(np.int64)
    arr = np.clip(arr, 0, 3)
    cls3 = PGU_TO_CLS[arr].astype(np.uint8)
    if cls3.shape[0] != size or cls3.shape[1] != size:
        cls3 = np.array(
            Image.fromarray(cls3, mode="L").resize((size, size), resample=Image.NEAREST),
            dtype=np.uint8,
        )
    return cls3


def save_onehot(cache_root: str, rel_stem: str, onehot: torch.Tensor) -> str:
    rel_stem = rel_stem.replace("\\", "/")
    out_path = os.path.join(cache_root, rel_stem + ".pt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(onehot, out_path)
    return out_path


def iter_from_pdata_index(pred_root: Path, index_path: Path):
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for split_name, entries in index.get("splits", {}).items():
        for e in entries:
            pdata_name = e["pdata_name"]
            rel_stem = e["rel_stem"]
            cand = [
                pred_root / split_name / pdata_name,
                pred_root / pdata_name,
            ]
            pred_file = next((c for c in cand if c.is_file()), None)
            if pred_file is None:
                raise FileNotFoundError(
                    f"未找到预测图: split={split_name} name={pdata_name} under {pred_root}"
                )
            yield pred_file, rel_stem, split_name


def iter_flat_herlev(pred_root: Path):
    for png in sorted(pred_root.rglob("*.png")):
        rel = png.relative_to(pred_root).as_posix()
        rel_stem = str(Path(rel).with_suffix("")).replace("\\", "/")
        yield png, rel_stem, "flat"


def main():
    args = parse_args()
    config.relocate_args(args, "pred_root", "pdata_index", "cache_root")
    pred_root = Path(args.pred_root)
    cache_root = args.cache_root
    if not pred_root.exists():
        raise FileNotFoundError(f"预测目录不存在: {pred_root}")

    if args.flat_herlev_layout:
        items = list(iter_flat_herlev(pred_root))
    else:
        if not args.pdata_index:
            raise ValueError("非 --flat-herlev-layout 时必须提供 --pdata-index")
        items = list(iter_from_pdata_index(pred_root, Path(args.pdata_index)))

    os.makedirs(cache_root, exist_ok=True)
    n_ok = 0
    for pred_file, rel_stem, _split in tqdm(items, desc="PGU→.pt"):
        mask = load_pgu_mask(pred_file, args.size)
        onehot = classid_to_onehot(mask)
        save_onehot(cache_root, rel_stem, onehot)
        n_ok += 1

    meta = {
        "source": "pgu_predicted",
        "pred_root": str(pred_root.resolve()),
        "pdata_index": args.pdata_index,
        "n_cached": n_ok,
        "n_clusters": N_CLUSTERS,
        "size": args.size,
        "pgu_to_cls": {"0": 0, "1": 1, "2": 2, "3": 2},
    }
    meta_path = Path(cache_root) / "cache_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成：共 {n_ok} 张 → {os.path.abspath(cache_root)}")
    print(f"元信息: {meta_path.resolve()}")


if __name__ == "__main__":
    main()
