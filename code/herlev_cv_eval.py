"""五折 CV 评估辅助：test loader、折集成、每折 SWA 权重加载（表 A/B 流水线）。"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from cervical_cell_classify import config
from cervical_cell_classify.dataset_herlev import build_herlev_dataloaders, build_herlev_eval_loader
from cervical_cell_classify.herlev_swa import build_baseline_model, load_state_dict_flexible
from train_herlev_cv import CV_SPECS, DEVICE, IN_CH_SEG, N_SEG, NUM_CLASSES


def method_spec(method: str) -> tuple[bool, str]:
    spec = CV_SPECS[method]
    return spec.use_seg, spec.seg_repr


def build_model(method: str) -> nn.Module:
    use_seg, _seg_repr = method_spec(method)
    in_ch = IN_CH_SEG if use_seg else 3
    return build_baseline_model(in_ch, NUM_CLASSES)


def build_test_loader(
    method: str,
    test_paths: list[str],
    test_labels: list[int],
    data_root: str,
    seg_cache: str,
    batch_size: int,
) -> DataLoader:
    use_seg, seg_repr = method_spec(method)
    return build_herlev_eval_loader(
        test_paths,
        test_labels,
        data_root,
        seg_cache,
        batch_size,
        N_SEG,
        channel_perm_augment=False,
        use_seg_channels=use_seg,
        seg_repr=seg_repr,
    )


def build_cv_pool_train_loader(
    method: str,
    cv_paths: list[str],
    cv_labels: list[int],
    data_root: str,
    seg_cache: str,
    batch_size: int,
    seed: int,
) -> DataLoader:
    use_seg, seg_repr = method_spec(method)
    dummy_n = min(1, len(cv_paths))
    loader, _ = build_herlev_dataloaders(
        cv_paths,
        cv_labels,
        cv_paths[:dummy_n],
        cv_labels[:dummy_n],
        data_root,
        seg_cache,
        batch_size,
        N_SEG,
        channel_perm_augment=False,
        use_seg_channels=use_seg,
        seg_repr=seg_repr,
        dataloader_seed=seed,
    )
    return loader


@torch.no_grad()
def eval_ensemble_on_test(
    fold_models: list[nn.Module],
    test_loader: DataLoader,
    *,
    strategy: str = "prob_avg",
) -> float:
    for m in fold_models:
        m.eval()

    correct, total = 0, 0
    for images, labels, *_ in tqdm(test_loader, desc=f"ensemble_{strategy}", leave=False):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        batch_probs = []
        for model in fold_models:
            logits = model(images)
            batch_probs.append(torch.softmax(logits, dim=1))

        stack = torch.stack(batch_probs, dim=0)
        if strategy == "prob_avg":
            pred = stack.mean(dim=0).argmax(1)
        elif strategy == "vote":
            pred = torch.mode(stack.argmax(dim=2), dim=0).values
        else:
            raise ValueError(strategy)

        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return correct / max(total, 1)


def load_fold_swa_models(
    method: str,
    swa_ckpt_dir: str,
    n_folds: int,
    seed: int,
) -> list[nn.Module]:
    models: list[nn.Module] = []
    missing: list[int] = []
    for k in range(n_folds):
        path = os.path.join(swa_ckpt_dir, method, f"fold{k}_swa.pth")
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
        raise FileNotFoundError(
            f"{method} 缺少 SWA 折权重 fold {missing}，目录: {swa_ckpt_dir}"
        )
    return models


def eval_fold_checkpoints_on_test(
    method: str,
    test_paths: list[str],
    test_labels: list[int],
    data_root: str,
    seg_cache: str,
    ckpt_dir: str,
    n_folds: int,
    seed: int,
    batch_size: int,
    reuse_cv_dir: str | None,
) -> dict:
    from cervical_cell_classify.herlev_swa import evaluate_loader

    test_loader = build_test_loader(method, test_paths, test_labels, data_root, seg_cache, batch_size)
    fold_accs: list[float] = []
    fold_models: list[nn.Module] = []
    missing: list[int] = []

    for k in range(n_folds):
        path = os.path.join(ckpt_dir, method, f"fold{k}.pth")
        if not os.path.isfile(path) and reuse_cv_dir:
            alt = os.path.join(reuse_cv_dir, method, f"fold{k}.pth")
            if os.path.isfile(alt):
                path = alt
        if not os.path.isfile(path):
            alt = config.locate_file(path)
            if alt.is_file():
                path = str(alt)
        if not os.path.isfile(path):
            missing.append(k)
            continue

        model = build_model(method).to(DEVICE)
        load_state_dict_flexible(model, path, DEVICE)
        acc, _, _ = evaluate_loader(model, test_loader, DEVICE, desc=f"{method}_f{k}")
        fold_accs.append(acc)
        fold_models.append(model)
        print(f"  {method} fold{k}: test={acc:.4f}")

    if missing:
        raise FileNotFoundError(f"{method} 缺少折权重 fold {missing}，请先训练或指定 --reuse-cv-dir")

    return {
        "fold_test_acc": fold_accs,
        "fold_test_acc_mean": float(np.mean(fold_accs)),
        "fold_test_acc_std": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
        "ensemble_test_acc": eval_ensemble_on_test(fold_models, test_loader),
        "fold_models": fold_models,
        "test_loader": test_loader,
    }
