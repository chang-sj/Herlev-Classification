"""Load local PGU-net checkpoints (PyTorch 2.6+ compatible)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

import config
from unet.unet_model import UNet1, UNet2, UNet3, UNet4

STAGE_INPUT_SIZE = {1: 32, 2: 64, 3: 128, 4: 256}

_UNET_BUILDERS = {
    1: UNet1,
    2: UNet2,
    3: UNet3,
    4: UNet4,
}

# inc.conv.conv.0.weight out_channels -> PGU stage (EE)
_INC_OUT_CHANNELS_TO_EE = {
    512: 1,
    256: 2,
    128: 3,
    64: 4,
}


def load_checkpoint(path, map_location=None):
    """Load state_dict or full nn.Module checkpoints from trusted local files."""
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def build_unet(ee: int) -> nn.Module:
    if ee not in _UNET_BUILDERS:
        raise ValueError(f"Unknown PGU stage EE={ee}, expected 1..4")
    return _UNET_BUILDERS[ee](n_channels=config.N_CHANNELS, n_classes=config.N_CLASSES)


def infer_ee_from_state(state: dict) -> int:
    key = "inc.conv.conv.0.weight"
    if key not in state:
        raise KeyError(f"Cannot infer PGU stage: missing {key}")
    out_ch = int(state[key].shape[0])
    ee = _INC_OUT_CHANNELS_TO_EE.get(out_ch)
    if ee is None:
        raise ValueError(f"Cannot infer PGU stage from inc out_channels={out_ch}")
    return ee


def infer_ee_from_module(model: nn.Module) -> int:
    name = model.__class__.__name__
    mapping = {"UNet1": 1, "UNet2": 2, "UNet3": 3, "UNet4": 4}
    if name not in mapping:
        raise ValueError(f"Unknown PGU module class: {name}")
    return mapping[name]


def _clean_state_dict(state: dict) -> dict:
    cleaned = {}
    for k, v in state.items():
        cleaned[k.replace("module.", "", 1) if k.startswith("module.") else k] = v
    return cleaned


def load_pgu_model(
    weights_path: str | Path,
    device: str,
    *,
    input_size: int | None = None,
) -> tuple[nn.Module, int, int]:
    """
    Load PGU-net+ for inference.

    Supports:
      - last_checkpoint.pth  (dict with model + EE + EE_size)
      - best_model.pth       (often full nn.Module from an earlier best stage)
      - legacy .pkl / raw state_dict

    Returns (model, input_size, ee).
    """
    weights_path = Path(weights_path)
    payload = load_checkpoint(weights_path, map_location=device)

    ee: int
    ee_size: int | None = None
    model: nn.Module

    if isinstance(payload, nn.Module):
        model = payload
        ee = infer_ee_from_module(model)
    elif isinstance(payload, dict) and "model" in payload:
        ee = int(payload["EE"])
        ee_size = int(payload.get("EE_size", STAGE_INPUT_SIZE[ee]))
        model = build_unet(ee)
        model.load_state_dict(payload["model"], strict=True)
    else:
        if isinstance(payload, dict) and "state_dict" in payload:
            state = payload["state_dict"]
        else:
            state = payload
        if not isinstance(state, dict):
            raise TypeError(f"Unsupported checkpoint format: {weights_path}")
        state = _clean_state_dict(state)
        ee = infer_ee_from_state(state)
        model = build_unet(ee)
        model.load_state_dict(state, strict=True)

    if ee_size is None:
        ee_size = STAGE_INPUT_SIZE[ee]

    if input_size is not None:
        ee_size = int(input_size)

    model.to(device)
    model.eval()
    return model, ee_size, ee
