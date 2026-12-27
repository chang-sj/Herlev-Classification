"""
将分割掩码（背景 / 细胞质 / 细胞核）与 RGB 合成为「区域灰度」三通道。

每个通道 c：该类的 0/1 掩码 × 原图亮度（ITU-R BT.601），掩码外为 0。
与 one-hot 不同，网络看到的是各区域内的真实灰度纹理，而非纯 0/1。
"""
from __future__ import annotations

import torch


def rgb_to_luminance(rgb_chw: torch.Tensor) -> torch.Tensor:
    """rgb_chw: (3, H, W)，值域 [0, 1]。返回 (H, W)。"""
    if rgb_chw.shape[0] != 3:
        raise ValueError(f"期望 3 通道 RGB，得到 {rgb_chw.shape[0]}")
    r, g, b = rgb_chw[0], rgb_chw[1], rgb_chw[2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def masks_to_region_gray_channels(rgb_chw: torch.Tensor, masks_chw: torch.Tensor) -> torch.Tensor:
    """
    rgb_chw: (3, H, W) float [0, 1]，与几何增强后的 RGB 一致。
    masks_chw: (C, H, W)，每通道为该类区域的掩码（通常 0/1，允许 soft）。
    返回 (C, H, W)，第 c 通道为「仅在该类掩码内保留亮度」的灰度图。
    """
    if masks_chw.ndim != 3:
        raise ValueError(f"masks 应为 (C,H,W)，得到 {masks_chw.shape}")
    if rgb_chw.shape[-2:] != masks_chw.shape[-2:]:
        raise ValueError(f"RGB 与 masks 空间尺寸不一致: {rgb_chw.shape} vs {masks_chw.shape}")

    gray = rgb_to_luminance(rgb_chw)
    return masks_chw * gray.unsqueeze(0)
