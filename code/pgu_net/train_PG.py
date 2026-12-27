"""
Train PGU-net+ (progressive growing U-net+) — best method in the paper.

Usage:
  python train_PG.py --data-dir ./data/Pdata
  python train_PG.py --data-dir ./data/Pdata --epochs 160 --batch-size 8

Resume:
  python train_PG.py --resume weights/train_PG_256/last_checkpoint.pth
  python train_PG.py --resume weights/train_PG_256/best_model.pth --start-epoch 71 --best-dice 0.8871
"""
import argparse
import gc
import random
from functools import partial
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torchvision.transforms as transforms

import config
from checkpoint_io import load_checkpoint
from datasets import data_PG
from datasets import joint_transforms
from eval_PG import (
    adjust_learning_rate,
    eval_net,
    save_weights_dice,
    train_net,
    view_sample_predictions,
    weight_transform_256,
)
from unet.unet_model import UNet1, UNet2, UNet3, UNet4

STAGE_INPUT_SIZE = {1: 32, 2: 64, 3: 128, 4: 256}


def parse_args():
    p = argparse.ArgumentParser(description="Train PGU-net+ on Herlev")
    p.add_argument("--data-dir", type=Path, default=config.DATA_ROOT)
    p.add_argument("--weights-dir", type=Path, default=config.WEIGHTS_DIR)
    p.add_argument("--pred-dir", type=Path, default=config.PRED_DIR)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=config.LR)
    p.add_argument("--epochs", type=int, default=config.TOTAL_EPOCHS)
    p.add_argument("--epochs-per-stage", type=int, default=config.EPOCHS_PER_STAGE)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--data-parallel",
        action="store_true",
        help="Use nn.DataParallel (only when multiple GPUs are available)",
    )
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from last_checkpoint.pth or best_model.pth",
    )
    p.add_argument(
        "--start-epoch",
        type=int,
        default=None,
        help="Required when resuming from best_model.pth (e.g. 71 after killed at epoch 70)",
    )
    p.add_argument(
        "--best-dice",
        type=float,
        default=None,
        help="Previous best test Dice when resuming from best_model.pth only",
    )
    p.add_argument("--seed", type=int, default=42, help="随机种子（划分/DataLoader/增强/CUDA）")
    p.add_argument(
        "--from-scratch",
        action="store_true",
        help="忽略已有 best_model/last_checkpoint，从头训练并覆盖",
    )
    return p.parse_args()


def set_seed(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    cudnn.deterministic = True
    cudnn.benchmark = False


def _worker_init_fn(base_seed: int, worker_id: int) -> None:
    s = int(base_seed) + int(worker_id)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def wrap_model(model, device, use_data_parallel):
    model = model.to(device)
    if (
        use_data_parallel
        and device.startswith("cuda")
        and torch.cuda.device_count() > 1
    ):
        print(f"Using DataParallel on {torch.cuda.device_count()} GPUs")
        return nn.DataParallel(model)
    return model


def unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def ee_for_epoch(epoch, epochs_per_stage):
    if int(epoch / epochs_per_stage) < 4:
        return ceil(epoch / epochs_per_stage)
    return 4


def build_unet(ee):
    builders = {
        1: UNet1,
        2: UNet2,
        3: UNet3,
        4: UNet4,
    }
    return builders[ee](n_channels=config.N_CHANNELS, n_classes=config.N_CLASSES)


def build_loaders(data_dir: Path, batch_size: int, num_workers: int, seed: int):
    normalize = transforms.Normalize(mean=data_PG.mean, std=data_PG.std)
    train_tf = transforms.Compose([joint_transforms.JointRandomHorizontalFlip()])
    train_dset = data_PG.CamVid(
        data_dir, "train",
        joint_transform=train_tf,
        transform=transforms.Compose([transforms.ToTensor(), normalize]),
    )
    val_dset = data_PG.CamVid(
        data_dir, "val",
        transform=transforms.Compose([transforms.ToTensor(), normalize]),
    )
    test_dset = data_PG.CamVid(
        data_dir, "test",
        transform=transforms.Compose([transforms.ToTensor(), normalize]),
    )
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    g = torch.Generator()
    g.manual_seed(int(seed))
    train_loader = torch.utils.data.DataLoader(
        train_dset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=g,
        worker_init_fn=partial(_worker_init_fn, int(seed)),
        **loader_kwargs,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dset, batch_size=batch_size, shuffle=False, **loader_kwargs
    )
    test_loader = torch.utils.data.DataLoader(
        test_dset, batch_size=batch_size, shuffle=False, **loader_kwargs
    )
    return train_loader, val_loader, test_loader


def clear_cuda_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def lr_for_epoch(base_lr, epoch, decay, every_n):
    return base_lr * (decay ** ((epoch - 1) // every_n))


def set_optimizer_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def save_last_checkpoint(path, epoch, ee, ee0, ee_size, best_dice, model, optimizer):
    torch.save(
        {
            "epoch": epoch,
            "EE": ee,
            "EE0": ee0,
            "EE_size": ee_size,
            "best_dice": best_dice,
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        str(path),
    )


def load_resume_state(resume_path, device, args):
    resume_path = Path(resume_path)
    if not resume_path.exists():
        raise FileNotFoundError(f"Resume file not found: {resume_path}")

    payload = load_checkpoint(resume_path, map_location=device)

    if isinstance(payload, dict) and "model" in payload:
        epoch = int(payload["epoch"])
        ee = int(payload["EE"])
        ee0 = int(payload["EE0"])
        ee_size = int(payload["EE_size"])
        best_dice = float(payload["best_dice"])
        start_epoch = epoch + 1
        model = build_unet(ee)
        model.load_state_dict(payload["model"], strict=True)
        model = wrap_model(model, device, args.data_parallel)
        optimizer = torch.optim.RMSprop(
            model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY
        )
        optimizer.load_state_dict(payload["optimizer"])
        print(f"Resumed full checkpoint: {resume_path}")
        print(f"  completed epoch={epoch}, resume from epoch={start_epoch}")
        print(f"  EE={ee}, size={ee_size}, best_dice={best_dice:.4f}")
        return model, optimizer, start_epoch, ee, ee0, ee_size, best_dice

    if args.start_epoch is None:
        raise ValueError(
            "Resuming from best_model.pth requires --start-epoch "
            "(e.g. --start-epoch 71 if killed after epoch 70)."
        )

    start_epoch = int(args.start_epoch)
    ee = ee_for_epoch(start_epoch, args.epochs_per_stage)
    ee0 = ee
    ee_size = STAGE_INPUT_SIZE[ee]
    best_dice = float(args.best_dice or 0.0)

    if isinstance(payload, nn.Module):
        model = wrap_model(payload, device, args.data_parallel)
    else:
        model = build_unet(ee)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        cleaned = {}
        for k, v in state.items():
            cleaned[k.replace("module.", "", 1) if k.startswith("module.") else k] = v
        model.load_state_dict(cleaned, strict=False)
        model = wrap_model(model, device, args.data_parallel)

    optimizer = torch.optim.RMSprop(
        model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY
    )
    set_optimizer_lr(
        optimizer,
        lr_for_epoch(args.lr, start_epoch, config.LR_DECAY, config.DECAY_EVERY_N_EPOCHS),
    )
    print(f"Resumed weights only: {resume_path}")
    print(f"  start_epoch={start_epoch}, EE={ee}, size={ee_size}, best_dice={best_dice:.4f}")
    return model, optimizer, start_epoch, ee, ee0, ee_size, best_dice


def maybe_switch_stage(model, optimizer, device, args, ee, ee0, ee_size):
    if ee == ee0 or ee == 1:
        return model, optimizer, ee0, ee_size

    model1 = build_unet(ee)
    ee_size = STAGE_INPUT_SIZE[ee]
    clear_cuda_cache()
    pretrained_dict0 = unwrap_model(model).state_dict()
    pretrained_dict = model1.state_dict()
    pretrained_dict = weight_transform_256(pretrained_dict, pretrained_dict0, ee)
    model1.load_state_dict(pretrained_dict)

    old_lr = optimizer.param_groups[0]["lr"]
    model = wrap_model(model1, device, args.data_parallel)
    optimizer = torch.optim.RMSprop(
        model.parameters(),
        lr=1e-4 if ee < 4 else 1e-4,
        weight_decay=config.WEIGHT_DECAY,
    )
    set_optimizer_lr(optimizer, old_lr)
    print(f"Switched to stage {ee}, input size {ee_size}")
    return model, optimizer, ee, ee_size


def _keep_existing_weights(args) -> bool:
    """已有训练权重时不要从头训。返回 True 表示调用方应直接结束。"""
    if args.from_scratch or args.resume is not None:
        return False
    args.weights_dir = config.resolve_path(Path(args.weights_dir))
    last = args.weights_dir / "last_checkpoint.pth"
    best = args.weights_dir / "best_model.pth"
    if not last.is_file():
        found = config.resolve_path(last)
        if found.is_file():
            last = found
            args.weights_dir = found.parent
    if not best.is_file():
        found = config.resolve_path(best)
        if found.is_file():
            best = found
            args.weights_dir = found.parent
    kept = best if best.is_file() else last
    if not kept.is_file():
        return False
    print(f"已有 PGU 权重，跳过从头训练: {kept}")
    print("续训请使用 --resume；强制重训请使用 --from-scratch。")
    return True


def main():
    args = parse_args()
    set_seed(args.seed)
    if args.resume is not None:
        args.resume = config.resolve_path(Path(args.resume))
    if _keep_existing_weights(args):
        return
    args.data_dir = config.resolve_path(Path(args.data_dir))
    if not args.from_scratch:
        args.weights_dir = config.resolve_path(Path(args.weights_dir))
    if not args.data_dir.exists():
        raise FileNotFoundError(
            f"Data not found: {args.data_dir}\n"
            "Prepare data first:\n"
            "  python tools/prepare_herlev_data.py --raw-dir <path_to_raw_herlev>"
        )

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use --device cpu or fix your GPU driver.")

    if args.device.startswith("cuda"):
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA memory (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

    print(f"Random seed: {args.seed} | cudnn.deterministic={cudnn.deterministic}")

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    args.pred_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = args.weights_dir / "last_checkpoint.pth"

    train_loader, val_loader, test_loader = build_loaders(
        args.data_dir, args.batch_size, args.num_workers, args.seed
    )
    print("Train:", len(train_loader.dataset.imgs))
    print("Val:", len(val_loader.dataset.imgs))
    print("Test:", len(test_loader.dataset.imgs))
    print("Batch size:", args.batch_size)

    device = torch.device(args.device)
    criterion = nn.NLLLoss(weight=data_PG.class_weight.to(device)).to(device)
    test_img_dir = str(args.data_dir / "test")

    if args.resume is not None:
        model, optimizer, start_epoch, EE, EE0, EE_size, best_dice = load_resume_state(
            args.resume, device, args
        )
    else:
        EE = 1
        EE0 = 1
        EE_size = 32
        start_epoch = 1
        best_dice = 0.0
        model = wrap_model(build_unet(1), device, args.data_parallel)
        optimizer = torch.optim.RMSprop(
            model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY
        )

    for epoch in range(start_epoch, args.epochs + 1):
        EE = ee_for_epoch(epoch, args.epochs_per_stage)
        print("--------------- EE =", EE, "size =", STAGE_INPUT_SIZE.get(EE, 256))

        model, optimizer, EE0, EE_size = maybe_switch_stage(
            model, optimizer, device, args, EE, EE0, EE_size
        )

        trn_loss, trn_err, train_dice = train_net(
            model, train_loader, criterion, optimizer, EE_size, device, config.N_CLASSES
        )
        print(
            f"Epoch {epoch} | Train Loss: {trn_loss:.4f}, Acc: {1-trn_err:.4f}, Dice: {train_dice:.4f}"
        )

        val_loss, val_err, val_dice = eval_net(
            model, val_loader, criterion, EE_size, device, config.N_CLASSES
        )
        print(f"Val Loss: {val_loss:.4f}, Acc: {1-val_err:.4f}, Dice: {val_dice:.4f}")

        test_dice = view_sample_predictions(
            model,
            test_loader,
            test_img_dir,
            str(args.pred_dir),
            EE_size,
            device,
            config.N_CLASSES,
        )
        print(f"Test Dice: {test_dice:.4f} (best: {best_dice:.4f})")

        if test_dice > best_dice:
            best_dice = test_dice
            best_path = args.weights_dir / "best_model.pth"
            torch.save(unwrap_model(model), str(best_path))
            save_weights_dice(
                args.weights_dir, model, epoch, train_dice, val_dice, test_dice, EE
            )
            print(f"Saved best model -> {best_path}")

        save_last_checkpoint(
            last_ckpt_path, epoch, EE, EE0, EE_size, best_dice, model, optimizer
        )
        print(f"Saved last checkpoint -> {last_ckpt_path}")

        adjust_learning_rate(args.lr, config.LR_DECAY, optimizer, epoch, config.DECAY_EVERY_N_EPOCHS)
        clear_cuda_cache()

    print(f"Training done. Best test nucleus Dice: {best_dice:.4f}")
    print(f"Run inference: python predict.py --weights {args.weights_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()
