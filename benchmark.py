"""Benchmark: parameter count + forward-pass throughput.

Usage:
    python benchmark.py --config configs/hdc_v0.yaml [--device auto] [--steps 50]
"""

import argparse
import time
import torch
import yaml

from model import HDCLanguageModel
from utils import select_device, count_parameters, format_int


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hdc_v0.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    mcfg = cfg["model"]
    device = select_device(args.device or cfg["system"].get("device", "auto"))
    model = HDCLanguageModel(vocab_size=int(cfg.get("vocab_size_probe", 64)),
                             dimension=int(mcfg["dimension"]),
                             context_length=int(mcfg["context_length"]),
                             num_layers=int(mcfg["num_layers"]),
                             memory_size=int(mcfg["memory_size"]))
    model.to(device).eval()
    total, trainable = count_parameters(model)
    print(f"Parameters:\n  total: {format_int(total)}\n  trainable: {format_int(trainable)}")
    B, T = 8, int(mcfg["context_length"])
    x = torch.randint(0, 64, (B, T), device=device)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(args.steps):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
    print(f"device: {device} | fwd/s: {args.steps / dt:.1f} | "
          f"tokens/s: {args.steps * B * T / dt:.0f}")


if __name__ == "__main__":
    main()
