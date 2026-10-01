"""Shared utilities: device selection, seeding, params, checkpoints, memory."""

import os
import random
import torch
import numpy as np


def select_device(requested: str = "auto") -> torch.device:
    r = (requested or "auto").lower()
    if r == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        xpu_avail = False
        try:
            xpu_avail = hasattr(torch, "xpu") and torch.xpu.is_available()
        except Exception:
            xpu_avail = False
        if xpu_avail:
            return torch.device("xpu")
        return torch.device("cpu")
    if r == "xpu":
        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            print("WARNING: XPU requested but unavailable; falling back to CPU")
            return torch.device("cpu")
        return torch.device("xpu")
    if r == "cuda":
        if not torch.cuda.is_available():
            print("WARNING: CUDA requested but unavailable; falling back to CPU")
            return torch.device("cpu")
        return torch.device("cuda")
    if r == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown device {requested!r}; use auto|cuda|xpu|cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def format_int(n: int) -> str:
    return f"{n:,}"


def peak_memory_mb(device: torch.device) -> str:
    try:
        if device.type == "cuda" and torch.cuda.is_available():
            return f"{torch.cuda.max_memory_allocated() / 1e6:.1f} MB"
        if device.type == "xpu" and hasattr(torch, "xpu"):
            try:
                return f"{torch.xpu.max_memory_allocated() / 1e6:.1f} MB"
            except Exception:
                return "n/a"
    except Exception:
        pass
    return "n/a"


def save_checkpoint(path: str, model, optimizer, step: int, config: dict,
                    tokenizer_path: str | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"step": step,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
                "config": config,
                "tokenizer_path": tokenizer_path}, path)


def load_checkpoint(path: str, model, optimizer=None) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt
