"""Refit PGU-net+ on Herlev; select the final-stage checkpoint on validation data."""

from __future__ import annotations

import argparse
import math
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms

import config
from datasets import data_PG, joint_transforms
from eval_PG import _prepare_batch, adjust_learning_rate, train_net
from train_PG import (
    STAGE_INPUT_SIZE,
    _worker_init_fn,
    build_unet,
    clear_cuda_cache,
    ee_for_epoch,
    maybe_switch_stage,
    set_seed,
    unwrap_model,
    wrap_model,
)


FINAL_STAGE = 4
SELECTION_METRIC = "validation_nucleus_dice_at_256"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--epochs", type=int, default=config.TOTAL_EPOCHS)
    parser.add_argument("--epochs-per-stage", type=int, default=config.EPOCHS_PER_STAGE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-parallel", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume this run from its own last checkpoint.")
    args = parser.parse_args()

    if args.epochs_per_stage <= 0 or args.epochs <= 3 * args.epochs_per_stage:
        parser.error("Training must include at least one epoch in the final PGU stage.")
    if args.batch_size < 2 or args.num_workers < 0 or args.lr <= 0:
        parser.error("Use batch size >= 2, num-workers >= 0 and a positive learning rate.")
    return args


def build_loaders(data_dir, batch_size, num_workers, seed, pin_memory):
    normalize = transforms.Normalize(mean=data_PG.mean, std=data_PG.std)
    tensor_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_dataset = data_PG.CamVid(
        data_dir,
        "train",
        joint_transform=transforms.Compose([joint_transforms.JointRandomHorizontalFlip()]),
        transform=tensor_transform,
    )
    val_dataset = data_PG.CamVid(data_dir, "val", transform=tensor_transform)
    if len(train_dataset) < batch_size or len(val_dataset) == 0:
        raise ValueError("Pdata must contain at least one full training batch and a nonempty validation set.")

    generator = torch.Generator().manual_seed(seed)
    loader_options = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=True,
        generator=generator,
        worker_init_fn=partial(_worker_init_fn, seed),
        **loader_options,
    )
    val_loader = torch.utils.data.DataLoader(val_dataset, shuffle=False, **loader_options)
    return train_loader, val_loader, generator


@torch.no_grad()
def validation_nucleus_dice(model, loader, size, device):
    model.eval()
    dice_sum = 0.0
    image_count = 0
    for images, labels in loader:
        images, labels = _prepare_batch(images, labels, size, device, config.N_CLASSES)
        pred = model(images).argmax(dim=1).ge(2)
        target = labels.ge(2)
        overlap = (pred & target).sum(dim=(1, 2))
        total_area = pred.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
        dice = 2 * overlap / total_area.clamp_min(1)
        dice_sum += dice.sum().item()
        image_count += labels.shape[0]
    return dice_sum / image_count


def save_checkpoint(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def rng_state(generator, use_cuda):
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if use_cuda else [],
        "loader": generator.get_state(),
    }


def restore_rng_state(state, generator, use_cuda):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if use_cuda:
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["loader"])


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run on the GPU server with the PGU environment active.")

    data_dir = Path(config.resolve_path(args.data_dir)).resolve(strict=True)
    weights_dir = args.weights_dir.resolve()
    best_path = weights_dir / "best_model.pth"
    last_path = weights_dir / "last_checkpoint.pth"
    settings = {
        "data_dir": str(data_dir),
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "lr": args.lr,
        "epochs": args.epochs,
        "epochs_per_stage": args.epochs_per_stage,
        "seed": args.seed,
        "device": args.device,
        "data_parallel": args.data_parallel,
        "cuda_devices": torch.cuda.device_count() if use_cuda else 0,
    }

    checkpoint = None
    if args.resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if checkpoint.get("selection_metric") != SELECTION_METRIC or checkpoint.get("settings") != settings:
            raise ValueError("Resume requires the checkpoint and arguments from the same revision run.")
    train_loader, val_loader, generator = build_loaders(
        data_dir, args.batch_size, args.num_workers, args.seed, use_cuda
    )
    print(f"Data: {data_dir} | train={len(train_loader.dataset)} | val={len(val_loader.dataset)}")
    print(f"Epochs={args.epochs} | seed={args.seed} | device={device} | selection={SELECTION_METRIC}")
    print(f"Checkpoints: {weights_dir}")

    stage = checkpoint["EE"] if checkpoint is not None else 1
    size = STAGE_INPUT_SIZE[stage]
    model = wrap_model(build_unet(stage), args.device, args.data_parallel)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    criterion = nn.NLLLoss(weight=data_PG.class_weight.to(device)).to(device)

    start_epoch, best_epoch, best_dice = 1, None, -math.inf
    if checkpoint is not None:
        unwrap_model(model).load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng_state(checkpoint["rng"], generator, use_cuda)
        start_epoch = checkpoint["epoch"] + 1
        best_epoch = checkpoint["best_epoch"]
        best_dice = checkpoint["best_val_dice"]
        del checkpoint
        if best_path.exists():
            best = torch.load(best_path, map_location="cpu", weights_only=True)
            if best.get("selection_metric") != SELECTION_METRIC or best.get("settings") != settings:
                raise ValueError("The best checkpoint belongs to a different run.")
            best_epoch, best_dice = best["epoch"], best["val_dice"]
            del best
        elif best_epoch is not None:
            raise FileNotFoundError(best_path)
        print(f"Resuming from {last_path} at epoch {start_epoch}")
    else:
        weights_dir.mkdir(parents=True, exist_ok=False)

    for epoch in range(start_epoch, args.epochs + 1):
        next_stage = ee_for_epoch(epoch, args.epochs_per_stage)
        model, optimizer, stage, size = maybe_switch_stage(
            model, optimizer, args.device, args, next_stage, stage, size
        )
        train_loss, _train_error, _train_dice = train_net(
            model, train_loader, criterion, optimizer, size, device, config.N_CLASSES
        )
        val_dice = validation_nucleus_dice(model, val_loader, size, device)
        if not math.isfinite(val_dice):
            raise RuntimeError(f"Nonfinite validation Dice at epoch {epoch}.")
        print(f"Epoch {epoch}/{args.epochs} | EE={stage} | train loss={train_loss:.5f} | val nucleus Dice={val_dice:.5f}")

        snapshot = {
            "epoch": epoch,
            "EE": stage,
            "EE_size": size,
            "model": unwrap_model(model).state_dict(),
            "selection_metric": SELECTION_METRIC,
            "settings": settings,
        }
        if stage == FINAL_STAGE and val_dice > best_dice:
            best_epoch, best_dice = epoch, val_dice
            save_checkpoint({**snapshot, "val_dice": val_dice}, best_path)
            print(f"Saved validation-best checkpoint: {best_path}")

        adjust_learning_rate(args.lr, config.LR_DECAY, optimizer, epoch, config.DECAY_EVERY_N_EPOCHS)
        save_checkpoint(
            {
                **snapshot,
                "best_epoch": best_epoch,
                "best_val_dice": best_dice,
                "optimizer": optimizer.state_dict(),
                "rng": rng_state(generator, use_cuda),
            },
            last_path,
        )
        del snapshot
        clear_cuda_cache()

    print(f"Training done. Best validation nucleus Dice={best_dice:.5f} at epoch {best_epoch}.")
    print(f"Use for inference: {best_path}")


if __name__ == "__main__":
    main()
