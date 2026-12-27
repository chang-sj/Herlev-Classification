"""
基准 ResNet50 训练脚本（FocalLoss / set_global_seed 亦被 CV 流水线复用）。

用法：
  python train_baseline.py --variant resnet_rgb_seg --seed 42
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from cervical_cell_classify import config
from cervical_cell_classify.dataset_herlev import get_train_val_test_dataloaders_herlev
from cervical_cell_classify.resnet50_seg import ResNet50MitosisClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = str(config.HERLEV_DATA_ROOT)
SEG_CACHE_ROOT = str(config.HERLEV_SEG_CACHE_ROOT)
BATCH_SIZE = 32
EPOCHS = 100
NUM_CLASSES = 3
N_SEG_CLUSTERS = 3

# 6 通道时 conv1 的后几路为 kaiming 初始化，需要更大步长；骨干宜小步长微调。
_SEG_CONV1_LR_MULT = 8.0
_SEG_MID_LR_MULT = 0.2
_SEG_FC_LR_MULT = 2.0
_SEG_WARMUP_EPOCHS = 10
_SEG_DEFAULT_LR = 2e-4
_SEG_DEFAULT_WD = 8e-5
_RGB_DEFAULT_LR = 2e-4
_RGB_DEFAULT_WD = 1e-4
_ETA_MIN = 1e-7


def set_global_seed(seed: int) -> None:
    """统一 Python / NumPy / PyTorch（含 CUDA）与 cudnn 行为，便于两种 baseline 在相同 seed 下可复现。"""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean() if self.reduction == "mean" else focal_loss.sum()


def evaluate(model: nn.Module, loader, device: str) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels, _, _ in tqdm(loader, desc="评估中"):
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            pred = logits.argmax(1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    return correct / total


def _split_resnet50_backbone_params(backbone: nn.Module):
    conv1, mid, fc = [], [], []
    for name, p in backbone.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("conv1"):
            conv1.append(p)
        elif name.startswith("fc"):
            fc.append(p)
        else:
            mid.append(p)
    return conv1, mid, fc


def build_optimizer_baseline(model: ResNet50MitosisClassifier, variant: str, lr: float, weight_decay: float):
    if variant == "resnet_rgb":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999)), None

    conv1, mid, fc = _split_resnet50_backbone_params(model.backbone)
    optimizer = optim.AdamW(
        [
            {"params": conv1, "lr": lr * _SEG_CONV1_LR_MULT, "weight_decay": weight_decay},
            {"params": mid, "lr": lr * _SEG_MID_LR_MULT, "weight_decay": weight_decay},
            {"params": fc, "lr": lr * _SEG_FC_LR_MULT, "weight_decay": weight_decay},
        ],
        betas=(0.9, 0.999),
    )
    group_target_lrs = [g["lr"] for g in optimizer.param_groups]
    return optimizer, group_target_lrs


def set_epoch_learning_rates(
    optimizer: optim.Optimizer,
    variant: str,
    epoch: int,
    epochs: int,
    warmup_epochs: int,
    group_target_lrs: list[float] | None,
):
    if variant == "resnet_rgb":
        den = max(1, epochs - 1)
        cos_factor = 0.5 * (1.0 + math.cos(math.pi * epoch / den))
        for g in optimizer.param_groups:
            base = g.get("initial_lr", g["lr"])
            g["lr"] = _ETA_MIN + (base - _ETA_MIN) * cos_factor
        return

    assert group_target_lrs is not None
    if warmup_epochs > 0 and epoch < warmup_epochs:
        alpha = (epoch + 1) / warmup_epochs
        for g, tlr in zip(optimizer.param_groups, group_target_lrs):
            g["lr"] = tlr * alpha
        return

    t_eff = epoch - warmup_epochs
    den = max(1, epochs - warmup_epochs - 1)
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * t_eff / den))
    for g, tlr in zip(optimizer.param_groups, group_target_lrs):
        g["lr"] = _ETA_MIN + (tlr - _ETA_MIN) * cos_factor


def parse_args():
    p = argparse.ArgumentParser(description="训练 cervical 分类基准 ResNet50")
    p.add_argument(
        "--variant",
        choices=("resnet_rgb_seg", "resnet_rgb"),
        default="resnet_rgb_seg",
        help="resnet_rgb_seg: 6 通道 RGB+分割; resnet_rgb: 仅 RGB",
    )
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument(
        "--lr",
        type=float,
        default=None,
        help="学习率；默认 resnet_rgb=2e-4，resnet_rgb_seg=2e-4（配合分组倍率）",
    )
    p.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="权重衰减；默认 resnet_rgb=1e-4，resnet_rgb_seg=8e-5",
    )
    p.add_argument(
        "--warmup-epochs",
        type=int,
        default=None,
        help="仅 resnet_rgb_seg：线性 warmup 轮数；默认 10。resnet_rgb 忽略。",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default="",
        help="覆盖默认保存目录（默认 checkpoints_baseline）",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子：划分 train/val/test、DataLoader 打乱、增强与模型中与 seed 相关的初始化；两种 variant 应使用相同值",
    )
    p.add_argument(
        "--seg-repr",
        choices=("onehot", "gray"),
        default="onehot",
        help="后 3 通道：onehot=0/1 掩码；gray=原图亮度×各类掩码的区域灰度图",
    )
    return p.parse_args()


def main():
    args = parse_args()
    set_global_seed(args.seed)

    use_seg = args.variant == "resnet_rgb_seg"
    in_ch = 3 + N_SEG_CLUSTERS if use_seg else 3

    if args.lr is None:
        args.lr = _SEG_DEFAULT_LR if use_seg else _RGB_DEFAULT_LR
    if args.weight_decay is None:
        args.weight_decay = _SEG_DEFAULT_WD if use_seg else _RGB_DEFAULT_WD
    warmup_epochs = 0
    if use_seg:
        warmup_epochs = _SEG_WARMUP_EPOCHS if args.warmup_epochs is None else args.warmup_epochs

    ckpt_root = (
        args.checkpoint_dir
        if args.checkpoint_dir
        else str(config.CODE_ROOT / "checkpoints_baseline")
    )
    os.makedirs(ckpt_root, exist_ok=True)
    seg_tag = f"_{args.seg_repr}" if args.seg_repr != "onehot" else ""
    best_path = os.path.join(ckpt_root, f"best_baseline_{args.variant}{seg_tag}.pth")
    metrics_path = os.path.join(ckpt_root, f"metrics_baseline_{args.variant}{seg_tag}.json")

    print(f"设备: {DEVICE} | 基线: {args.variant} | 分割表示: {args.seg_repr} | 输入通道: {in_ch} | seed={args.seed}")
    print(f"数据: {DATA_ROOT}")
    print(f"分割缓存: {SEG_CACHE_ROOT}")
    print(f"检查点: {best_path}")
    print(f"超参: lr={args.lr}, weight_decay={args.weight_decay}", end="")
    if use_seg:
        print(
            f", warmup={warmup_epochs}, "
            f"分组LR倍率 conv1×{_SEG_CONV1_LR_MULT} / 骨干×{_SEG_MID_LR_MULT} / fc×{_SEG_FC_LR_MULT}"
        )
    else:
        print(", 调度: 单组 cosine（按 epoch）")

    train_loader, val_loader, test_loader, classes = get_train_val_test_dataloaders_herlev(
        DATA_ROOT,
        SEG_CACHE_ROOT,
        args.batch_size,
        n_seg=N_SEG_CLUSTERS,
        channel_perm_augment=False,
        use_seg_channels=use_seg,
        seg_repr=args.seg_repr if use_seg else "onehot",
        data_split_seed=args.seed,
        dataloader_seed=args.seed,
    )

    model = ResNet50MitosisClassifier(
        num_classes=NUM_CLASSES, in_channels=in_ch, pretrained=True
    ).to(DEVICE)

    criterion = FocalLoss()
    optimizer, group_target_lrs = build_optimizer_baseline(
        model, args.variant, args.lr, args.weight_decay
    )
    for g in optimizer.param_groups:
        g["initial_lr"] = g["lr"]

    best_val_acc = 0.0
    patience_counter = 0
    early_stopping_patience = 40 if use_seg else 30

    for epoch in range(args.epochs):
        set_epoch_learning_rates(optimizer, args.variant, epoch, args.epochs, warmup_epochs, group_target_lrs)

        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} Train")
        for images, labels, _, _ in pbar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item()
            pred = logits.argmax(1)
            train_correct += (pred == labels).sum().item()
            train_total += labels.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.3f}", "acc": f"{train_correct / train_total:.4f}"})

        train_acc = train_correct / train_total
        train_loss_avg = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{args.epochs} Val")
            for images, labels, _, _ in pbar:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item()
                pred = logits.argmax(1)
                val_correct += (pred == labels).sum().item()
                val_total += labels.size(0)
                pbar.set_postfix({"acc": f"{val_correct / val_total:.4f}"})

        val_acc = val_correct / val_total
        val_loss_avg = val_loss / len(val_loader)

        print(
            f"\nEpoch {epoch + 1}: Train Loss={train_loss_avg:.4f} Acc={train_acc:.4f}, "
            f"Val Loss={val_loss_avg:.4f} Acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "variant": args.variant,
                    "in_channels": in_ch,
                    "classes": classes,
                    "state_dict": model.state_dict(),
                    "val_acc": best_val_acc,
                    "epoch": epoch + 1,
                    "seed": args.seed,
                    "train_hparams": {
                        "lr": args.lr,
                        "weight_decay": args.weight_decay,
                        "warmup_epochs": warmup_epochs,
                        "seg_lr_mults": (
                            {
                                "conv1": _SEG_CONV1_LR_MULT,
                                "mid": _SEG_MID_LR_MULT,
                                "fc": _SEG_FC_LR_MULT,
                            }
                            if use_seg
                            else None
                        ),
                    },
                },
                best_path,
            )
            print(f"已保存最佳基线 Val Acc={best_val_acc:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"早停计数: {patience_counter}/{early_stopping_patience}")
            if patience_counter >= early_stopping_patience:
                print("早停触发")
                break

    print("\n" + "=" * 50)
    print("基线 — 训练 / 验证 / 测试 准确率")
    print("=" * 50)

    try:
        ckpt = torch.load(best_path, map_location=DEVICE, weights_only=True)
    except TypeError:
        ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    train_acc_final = evaluate(model, train_loader, DEVICE)
    val_acc_final = evaluate(model, val_loader, DEVICE)
    test_acc_final = evaluate(model, test_loader, DEVICE)

    print(f"训练集: {train_acc_final:.4f}")
    print(f"验证集: {val_acc_final:.4f}")
    print(f"测试集: {test_acc_final:.4f}")
    print("=" * 50)

    payload = {
        "variant": args.variant,
        "in_channels": in_ch,
        "classes": classes,
        "train_acc": train_acc_final,
        "val_acc": val_acc_final,
        "test_acc": test_acc_final,
        "best_val_acc_checkpoint": best_val_acc,
        "checkpoint": best_path,
        "seed": args.seed,
        "seg_repr": args.seg_repr,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_epochs": warmup_epochs,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"指标已写入: {metrics_path}")


if __name__ == "__main__":
    main()
