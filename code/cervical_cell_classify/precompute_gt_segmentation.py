"""
离线解析人工标注分割图（-d.bmp）并缓存为 .pt 文件。
适配 Herlev 数据集，颜色语义与 PGU prepare_herlev_data（CHAMP）一致：
  - 背景   : 红、黑、灰（CHAMP unknown → background）
  - 细胞质 : 深蓝
  - 细胞核 : 亮蓝

请用取色器确认 -d.bmp 中典型区域的 RGB 值，并更新下方列表。

用法：
  python -m cervical_cell_classify.precompute_gt_segmentation
  python -m cervical_cell_classify.precompute_gt_segmentation --data-root /path/to/data/Herlev/images --cache-root /path/to/seg_cache_herlev
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from cervical_cell_classify import config
from cervical_cell_classify.dataset_herlev import HERLEV_SUBDIR_NAMES

# ====================== 颜色配置（与 PGU CHAMP_INDEX_TO_CLASS 语义一致）======================
BACKGROUND_COLORS = [
    [255, 0, 0],       # red
    [200, 0, 0],
    [0, 0, 0],         # black
    [128, 128, 128],   # gray (CHAMP unknown)
    [100, 100, 100],
]
CYTOPLASM_COLORS = [
    [0, 0, 128],       # dark blue
]
NUCLEUS_COLORS = [
    [0, 0, 255],       # bright blue
    [0, 0, 200],
]

CLASS_COLORS = [BACKGROUND_COLORS, CYTOPLASM_COLORS, NUCLEUS_COLORS]
N_CLUSTERS = 3


def segment_from_visualization(vis_pil: Image.Image, n_clusters: int = 3):
    img = np.array(vis_pil.resize((256, 256))).astype(np.float32)
    h, w = img.shape[:2]

    all_colors = []
    color_to_class = []
    for class_idx, color_list in enumerate(CLASS_COLORS):
        for c in color_list:
            all_colors.append(c)
            color_to_class.append(class_idx)
    all_colors = np.array(all_colors, dtype=np.float32)
    color_to_class = np.array(color_to_class, dtype=np.int64)

    pixels = img.reshape(-1, 3)
    dists = np.linalg.norm(pixels[:, None, :] - all_colors[None, :, :], axis=2)
    best_idx = np.argmin(dists, axis=1)
    labels = color_to_class[best_idx].reshape(h, w).astype(np.uint8)

    onehot = np.zeros((n_clusters, h, w), dtype=np.float32)
    for c in range(n_clusters):
        onehot[c] = (labels == c).astype(np.float32)

    return labels, torch.from_numpy(onehot)


def parse_args():
    p = argparse.ArgumentParser(description="Herlev GT 分割 → seg_cache .pt")
    p.add_argument(
        "--data-root",
        type=str,
        default=str(config.HERLEV_DATA_ROOT),
        help="Herlev 图像根目录（默认与 config.HERLEV_DATA_ROOT 一致）",
    )
    p.add_argument(
        "--cache-root",
        type=str,
        default=str(config.HERLEV_SEG_CACHE_ROOT),
        help="输出 .pt 根目录（默认上一级 seg_cache/expert）",
    )
    p.add_argument("--viz-sample", action="store_true", help="处理第一张成功样本时弹窗可视化")
    return p.parse_args()


def main():
    args = parse_args()
    config.relocate_args(args, "data_root", "cache_root")
    data_root = args.data_root
    cache_root = args.cache_root
    total_imgs = 0
    first_done = not args.viz_sample

    for cls_name in HERLEV_SUBDIR_NAMES:
        cls_dir = os.path.join(data_root, cls_name)
        if not os.path.isdir(cls_dir):
            print(f"警告：目录 {cls_dir} 不存在，跳过")
            continue

        all_files = os.listdir(cls_dir)
        img_files = [f for f in all_files if f.lower().endswith(".bmp") and not f.lower().endswith("-d.bmp")]
        print(f"处理类别 {cls_name}，原始图像 {len(img_files)} 张")

        for img_name in tqdm(img_files, desc=cls_name):
            img_path = os.path.join(cls_dir, img_name)
            try:
                img_pil = Image.open(img_path).convert("RGB")
            except OSError as e:
                print(f"无法打开原始图像 {img_path}：{e}")
                continue

            base_name = os.path.splitext(img_name)[0]
            d_candidates = [base_name + "-d.bmp", base_name + "-d.BMP"]
            d_path = None
            for cand in d_candidates:
                cand_full = os.path.join(cls_dir, cand)
                if os.path.isfile(cand_full):
                    d_path = cand_full
                    break
            if d_path is None:
                print(f"未找到对应 -d.bmp：{img_name}，跳过")
                continue

            try:
                d_pil = Image.open(d_path).convert("RGB")
            except OSError as e:
                print(f"无法打开分割图 {d_path}：{e}")
                continue

            _seg_map, onehot = segment_from_visualization(d_pil, N_CLUSTERS)

            cache_dir = os.path.join(cache_root, cls_name)
            os.makedirs(cache_dir, exist_ok=True)
            cache_file = os.path.join(cache_dir, os.path.splitext(img_name)[0] + ".pt")
            torch.save(onehot, cache_file)
            total_imgs += 1

            if args.viz_sample and not first_done:
                fig, axes = plt.subplots(1, 5, figsize=(18, 4))
                axes[0].imshow(img_pil)
                axes[0].set_title("Original")
                axes[1].imshow(d_pil)
                axes[1].set_title("GT Vis")
                axes[2].imshow(_seg_map == 0, cmap="gray")
                axes[2].set_title("Background")
                axes[3].imshow(_seg_map == 1, cmap="gray")
                axes[3].set_title("Cytoplasm")
                axes[4].imshow(_seg_map == 2, cmap="gray")
                axes[4].set_title("Nucleus")
                plt.suptitle(f"Sample GT segmentation: {cls_name}/{img_name}")
                plt.tight_layout()
                plt.show()
                first_done = True

    print(f"\n分割缓存完成，共 {total_imgs} 张，保存至 {os.path.abspath(cache_root)}")


if __name__ == "__main__":
    main()
