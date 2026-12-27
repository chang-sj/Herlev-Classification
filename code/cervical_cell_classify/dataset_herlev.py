"""
Herlev 数据集：7 个原始文件夹映射为 3 分类，并使用 GT 分割缓存（seg_cache_herlev）。

三分类定义：
  0 — 正常：normal_columnar, normal_intermediate, normal_superficiel
  1 — 低级别病变：light_dysplastic
  2 — 高级别 + 癌：moderate_dysplastic, severe_dysplastic, carcinoma_in_situ
"""
from __future__ import annotations

import itertools
import os
import random
from functools import partial
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as F

from .seg_region_gray import masks_to_region_gray_channels

# 磁盘上的子目录名（与 Herlev 发布一致；normal_superficiel 常见拼写）
HERLEV_SUBDIR_NAMES = [
    "carcinoma_in_situ",
    "light_dysplastic",
    "moderate_dysplastic",
    "normal_columnar",
    "normal_intermediate",
    "normal_superficiel",
    "normal_superficial",
    "severe_dysplastic",
]

DIR_TO_MERGED_LABEL: dict[str, int] = {
    "normal_columnar": 0,
    "normal_intermediate": 0,
    "normal_superficiel": 0,
    "normal_superficial": 0,
    "light_dysplastic": 1,
    "moderate_dysplastic": 2,
    "severe_dysplastic": 2,
    "carcinoma_in_situ": 2,
}

MERGED_CLASS_NAMES = ["NORMAL", "LOW_GRADE", "HIGH_PLUS_CANCER"]


def _dataloader_worker_init_fn(base_seed: int, worker_id: int) -> None:
    s = int(base_seed) + int(worker_id)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


class SyncAugmentation:
    def __init__(self, size=(128, 128), augmentation=True):
        self.size = size
        self.augmentation = augmentation

    def __call__(self, img_pil, seg_tensor):
        img_pil = F.resize(img_pil, self.size, interpolation=F.InterpolationMode.BILINEAR)
        seg_tensor = F.resize(
            seg_tensor.unsqueeze(0), self.size, interpolation=F.InterpolationMode.NEAREST
        ).squeeze(0)

        if not self.augmentation:
            return F.to_tensor(img_pil), seg_tensor

        if random.random() < 0.5:
            img_pil = F.hflip(img_pil)
            seg_tensor = F.hflip(seg_tensor)

        angle = random.uniform(-90, 90)
        img_pil = F.rotate(img_pil, angle, interpolation=F.InterpolationMode.BILINEAR)
        seg_tensor = F.rotate(seg_tensor, angle, interpolation=F.InterpolationMode.NEAREST)

        return F.to_tensor(img_pil), seg_tensor


CHANNEL_PERMUTATIONS = list(itertools.permutations(range(3)))
NUM_PERMS = len(CHANNEL_PERMUTATIONS)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def _load_seg_tensor(cache_file: str) -> torch.Tensor:
    try:
        return torch.load(cache_file, weights_only=True)
    except TypeError:
        return torch.load(cache_file)


class MitosisDatasetHerlev(Dataset):
    """Herlev：RGB 通道置换扩增 + GT 分割 one-hot（与 train.py 主流程一致）。"""

    def __init__(
        self,
        img_paths,
        labels,
        seg_cache_root: str,
        data_root: str,
        transform=None,
        n_seg_clusters: int = 3,
        seg_repr: str = "onehot",
    ):
        self.img_paths = img_paths
        self.labels = labels
        self.seg_cache_root = os.path.abspath(seg_cache_root)
        self.data_root = os.path.abspath(data_root)
        self.transform = transform
        self.n_seg = n_seg_clusters
        self.seg_repr = seg_repr
        if seg_repr not in ("onehot", "gray"):
            raise ValueError("seg_repr 须为 'onehot' 或 'gray'")
        self.rgb_normalize = transforms.Normalize(mean=MEAN, std=STD)

    def __len__(self):
        return len(self.img_paths) * NUM_PERMS

    def __getitem__(self, idx):
        orig_idx = idx // NUM_PERMS
        perm_idx = idx % NUM_PERMS
        perm = CHANNEL_PERMUTATIONS[perm_idx]

        img_path = self.img_paths[orig_idx]
        label = self.labels[orig_idx]
        perm_label = perm_idx

        img_pil = Image.open(img_path).convert("RGB")

        img_rel = os.path.relpath(img_path, self.data_root)
        cache_file = os.path.join(self.seg_cache_root, img_rel)
        cache_file = os.path.splitext(cache_file)[0] + ".pt"

        if not os.path.isfile(cache_file):
            from cervical_cell_classify import config as _config

            alt = _config.locate_file(cache_file)
            if alt.is_file():
                cache_file = str(alt)
        if not os.path.isfile(cache_file):
            raise FileNotFoundError(
                f"缓存文件未找到: {cache_file}，请先运行: python -m cervical_cell_classify.precompute_gt_segmentation"
            )
        seg_onehot = _load_seg_tensor(cache_file)

        img_np = np.array(img_pil)
        img_np = img_np[:, :, list(perm)]
        img_pil = Image.fromarray(img_np)

        if self.transform:
            img_tensor, seg_tensor = self.transform(img_pil, seg_onehot)
        else:
            img_tensor = F.to_tensor(img_pil)
            seg_tensor = seg_onehot

        if self.seg_repr == "gray":
            seg_tensor = masks_to_region_gray_channels(img_tensor, seg_tensor)

        img_tensor = self.rgb_normalize(img_tensor)
        combined = torch.cat([img_tensor, seg_tensor], dim=0)

        return combined, label, perm_label, img_path


class MitosisDatasetHerlevNoChannelPerm(MitosisDatasetHerlev):
    """无 RGB 通道置换扩增（每图一条样本），用于 baseline resnet_rgb_seg / resnet_rgb。"""

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        return super().__getitem__(idx * NUM_PERMS)


class MitosisDatasetHerlevRGBOnly(MitosisDatasetHerlevNoChannelPerm):
    """仅 RGB（仍依赖分割缓存文件存在；送入网络前丢弃分割通道）。"""

    def __getitem__(self, idx):
        combined, label, perm_label, img_path = super().__getitem__(idx)
        return combined[:3], label, perm_label, img_path


def collect_herlev_samples(data_root: str) -> tuple[list[str], list[int]]:
    """扫描 data_root 下各子类目录，返回 (图像路径列表, 三分类标签列表)。"""
    all_img_paths: list[str] = []
    all_labels: list[int] = []

    for sub in HERLEV_SUBDIR_NAMES:
        cls_dir = os.path.join(data_root, sub)
        if not os.path.isdir(cls_dir):
            continue
        merged = DIR_TO_MERGED_LABEL.get(sub)
        if merged is None:
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith(".bmp") and not fname.lower().endswith("-d.bmp"):
                all_img_paths.append(os.path.join(cls_dir, fname))
                all_labels.append(merged)

    if len(all_img_paths) == 0:
        raise ValueError(f"数据目录 {data_root} 下未找到任何 Herlev 原始 .bmp 图像")
    return all_img_paths, all_labels


def build_herlev_dataloaders(
    train_paths: list[str],
    train_labels: list[int],
    val_paths: list[str],
    val_labels: list[int],
    data_root: str,
    seg_cache_root: str,
    batch_size: int = 16,
    n_seg: int = 3,
    *,
    channel_perm_augment: bool = True,
    use_seg_channels: bool = True,
    seg_repr: str = "onehot",
    dataloader_seed: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    """由显式 train/val 路径列表构建 DataLoader（用于交叉验证等）。"""
    if not use_seg_channels and channel_perm_augment:
        raise ValueError("仅 RGB 模式应设置 channel_perm_augment=False")

    train_sync = SyncAugmentation(size=(128, 128), augmentation=True)
    val_sync = SyncAugmentation(size=(128, 128), augmentation=False)

    if use_seg_channels:
        ds_cls = MitosisDatasetHerlev if channel_perm_augment else MitosisDatasetHerlevNoChannelPerm
    else:
        ds_cls = MitosisDatasetHerlevRGBOnly

    ds_kw = dict(n_seg_clusters=n_seg, seg_repr=seg_repr)
    train_dataset = ds_cls(
        train_paths, train_labels, seg_cache_root, data_root, transform=train_sync, **ds_kw
    )
    val_dataset = ds_cls(
        val_paths, val_labels, seg_cache_root, data_root, transform=val_sync, **ds_kw
    )

    dl_common: dict[str, Any] = {"batch_size": batch_size, "num_workers": 4, "pin_memory": True}
    if dataloader_seed is not None:
        ds = int(dataloader_seed)
        g = torch.Generator()
        g.manual_seed(ds)
        dl_common["worker_init_fn"] = partial(_dataloader_worker_init_fn, ds)
        train_loader = DataLoader(train_dataset, shuffle=True, generator=g, **dl_common)
        val_loader = DataLoader(val_dataset, shuffle=False, **dl_common)
    else:
        train_loader = DataLoader(train_dataset, shuffle=True, **dl_common)
        val_loader = DataLoader(val_dataset, shuffle=False, **dl_common)

    return train_loader, val_loader


def build_herlev_eval_loader(
    paths: list[str],
    labels: list[int],
    data_root: str,
    seg_cache_root: str,
    batch_size: int = 16,
    n_seg: int = 3,
    *,
    channel_perm_augment: bool = False,
    use_seg_channels: bool = True,
    seg_repr: str = "onehot",
) -> DataLoader:
    """单组评估用 DataLoader（无随机增强、不打乱）。"""
    if not use_seg_channels and channel_perm_augment:
        raise ValueError("仅 RGB 模式应设置 channel_perm_augment=False")

    val_sync = SyncAugmentation(size=(128, 128), augmentation=False)
    if use_seg_channels:
        ds_cls = MitosisDatasetHerlev if channel_perm_augment else MitosisDatasetHerlevNoChannelPerm
    else:
        ds_cls = MitosisDatasetHerlevRGBOnly

    dataset = ds_cls(
        paths,
        labels,
        seg_cache_root,
        data_root,
        transform=val_sync,
        n_seg_clusters=n_seg,
        seg_repr=seg_repr,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


def get_train_val_test_dataloaders_herlev(
    data_root: str,
    seg_cache_root: str,
    batch_size: int = 16,
    n_seg: int = 3,
    *,
    channel_perm_augment: bool = True,
    use_seg_channels: bool = True,
    seg_repr: str = "onehot",
    data_split_seed: int = 42,
    dataloader_seed: int | None = None,
):
    all_img_paths, all_labels = collect_herlev_samples(data_root)

    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        all_img_paths,
        all_labels,
        test_size=0.2,
        random_state=data_split_seed,
        stratify=all_labels,
    )
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=0.25,
        random_state=data_split_seed,
        stratify=train_val_labels,
    )

    train_loader, val_loader = build_herlev_dataloaders(
        train_paths,
        train_labels,
        val_paths,
        val_labels,
        data_root,
        seg_cache_root,
        batch_size,
        n_seg,
        channel_perm_augment=channel_perm_augment,
        use_seg_channels=use_seg_channels,
        seg_repr=seg_repr,
        dataloader_seed=dataloader_seed,
    )
    test_loader = build_herlev_eval_loader(
        test_paths,
        test_labels,
        data_root,
        seg_cache_root,
        batch_size,
        n_seg,
        channel_perm_augment=False,
        use_seg_channels=use_seg_channels,
        seg_repr=seg_repr,
    )

    return train_loader, val_loader, test_loader, MERGED_CLASS_NAMES
