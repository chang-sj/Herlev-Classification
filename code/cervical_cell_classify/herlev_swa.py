"""Herlev ResNet 分类：SWA 抛光与 checkpoint 加载。"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader
from tqdm import tqdm


def forward_logits(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    return model(images)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    *,
    desc: str = "eval",
) -> tuple[float, torch.Tensor, torch.Tensor]:
    model.eval()
    correct, total = 0, 0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels, *_ in tqdm(loader, desc=desc, leave=False):
        images = images.to(device)
        labels = labels.to(device)
        logits = forward_logits(model, images)
        pred = logits.argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(pred.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = correct / max(total, 1)
    return acc, torch.tensor(all_preds), torch.tensor(all_labels)


def run_swa_squeeze(
    model: nn.Module,
    train_loader: DataLoader,
    device: str,
    *,
    epochs: int = 15,
    lr: float = 1e-5,
    criterion: nn.Module | None = None,
) -> AveragedModel:
    """在 CV 池上从给定权重做 SWA 抛光。"""
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    model = model.to(device)
    swa_model = AveragedModel(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    swa_scheduler = SWALR(optimizer, swa_lr=lr)

    for epoch in range(epochs):
        model.train()
        running = 0.0
        n = 0
        for images, labels, *_ in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = forward_logits(model, images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += loss.item() * images.size(0)
            n += images.size(0)

        swa_model.update_parameters(model)
        swa_scheduler.step()
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"    SWA epoch {epoch + 1}/{epochs} loss={running / max(n, 1):.4f}")

    torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
    return swa_model


def load_state_dict_flexible(model: nn.Module, path: str, device: str) -> None:
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=device)

    state = ckpt
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]

    if isinstance(state, dict):
        clean = {}
        for k, v in state.items():
            if k == "n_averaged":
                continue
            nk = k.replace("module.", "") if k.startswith("module.") else k
            clean[nk] = v
        state = clean

    model.load_state_dict(state, strict=True)


def build_baseline_model(in_channels: int, num_classes: int = 3) -> nn.Module:
    from .resnet50_seg import ResNet50MitosisClassifier

    return ResNet50MitosisClassifier(
        num_classes=num_classes, in_channels=in_channels, pretrained=False
    )


def clone_model_for_eval(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model)
    m.eval()
    return m
