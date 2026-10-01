"""Train HDC-LM with standard causal next-token cross entropy.

Usage:
    python train.py --config configs/hdc_v0.yaml [--data path/to/file.txt] [--device auto]
"""

import argparse
import os
import time
import yaml
import torch
from torch.utils.data import DataLoader

from model import HDCLanguageModel
from dataset import build_datasets
from tokenizer import CharTokenizer
from utils import (select_device, set_seed, count_parameters, format_int,
                   peak_memory_mb, save_checkpoint, load_checkpoint)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_demo_data(path: str) -> str:
    if path and os.path.exists(path):
        return path
    demo = ("The hyperdimensional computer binds and bundles vectors. "
            "Position is encoded by permutation. Language is predicted one token at a time. " * 60)
    with open("data.txt", "w", encoding="utf-8") as f:
        f.write(demo)
    print("No --data file found; wrote demo corpus to ./data.txt")
    return "data.txt"


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = HDCLanguageModel.causal_loss(model(x), y)
        tot += loss.item()
        n += 1
    model.train()
    return tot / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hdc_v0.yaml")
    ap.add_argument("--data", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg, tcfg, dcfg, scfg = cfg["model"], cfg["training"], cfg["data"], cfg["system"]
    device = select_device(args.device or scfg.get("device", "auto"))
    set_seed(int(tcfg.get("seed", 42)))

    data_path = ensure_demo_data(args.data or dcfg.get("path", "data.txt"))
    tok, train_ds, val_ds = build_datasets(
        data_path, int(mcfg["context_length"]), float(dcfg.get("validation_split", 0.1)))
    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True,
                              drop_last=True)
    val_loader = (DataLoader(val_ds, batch_size=int(tcfg["batch_size"]))
                  if val_ds is not None else None)

    model = HDCLanguageModel(vocab_size=tok.vocab_size,
                             dimension=int(mcfg["dimension"]),
                             context_length=int(mcfg["context_length"]),
                             num_layers=int(mcfg["num_layers"]),
                             memory_size=int(mcfg["memory_size"]),
                             reasoning_steps=int(mcfg.get("reasoning_steps", 1)),
                             binding=mcfg.get("binding", "elementwise"),
                             bundling=mcfg.get("bundling", "sum"),
                             positional_encoding=mcfg.get("positional_encoding", "permutation"))
    model.to(device)
    total, trainable = count_parameters(model)
    print(f"Parameters:\n  total: {format_int(total)}\n  trainable: {format_int(trainable)}")
    print(f"device: {device} | vocab: {tok.vocab_size} | "
          f"train_blocks: {len(train_ds)} | val_blocks: {len(val_ds) if val_ds else 0}")

    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["learning_rate"]),
                            weight_decay=float(tcfg.get("weight_decay", 0.01)))
    start_step = 0
    ckpt_dir = tcfg.get("checkpoint_dir", "experiments/checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    tok_path = os.path.join(ckpt_dir, "tokenizer.json")
    tok.save(tok_path)
    if args.resume and os.path.exists(args.resume):
        ckpt = load_checkpoint(args.resume, model, opt)
        start_step = int(ckpt.get("step", 0))
        print(f"resumed from {args.resume} at step {start_step}")

    use_amp = (scfg.get("precision", "fp32") == "amp" and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    max_steps = int(tcfg["max_steps"])
    eval_interval = int(tcfg.get("eval_interval", 200))
    ckpt_interval = int(tcfg.get("checkpoint_interval", 500))
    max_grad = float(tcfg.get("max_grad_norm", 1.0))

    model.train()
    t0 = time.time()
    tokens_seen = 0
    data_iter = iter(train_loader)
    for step in range(start_step + 1, max_steps + 1):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, y = next(data_iter)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = HDCLanguageModel.causal_loss(model(x), y)
            scaler.scale(loss).backward()  # type: ignore[union-attr]
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad)
            scaler.step(opt)
            scaler.update()
        else:
            loss = HDCLanguageModel.causal_loss(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad)
            opt.step()
        tokens_seen += x.numel()
        if step % 20 == 0 or step == 1:
            dt = time.time() - t0
            tps = tokens_seen / max(dt, 1e-6)
            msg = (f"step {step}/{max_steps} loss {loss.item():.4f} "
                   f"tok/s {tps:.0f} elapsed {dt:.1f}s peak_mem {peak_memory_mb(device)}")
            if step % eval_interval == 0 and val_loader is not None:
                vl = evaluate(model, val_loader, device)
                msg += f" val_loss {vl:.4f}"
            print(msg, flush=True)
        if step % eval_interval == 0 and val_loader is not None and step % 20 != 0:
            vl = evaluate(model, val_loader, device)
            print(f"step {step}/{max_steps} val_loss {vl:.4f}", flush=True)
        if step % ckpt_interval == 0 or step == max_steps:
            p = os.path.join(ckpt_dir, f"step_{step}.pt")
            save_checkpoint(p, model, opt, step, cfg, tok_path)
            print(f"saved checkpoint {p}")

    if val_loader is not None:
        print(f"final val_loss {evaluate(model, val_loader, device):.4f}")
    print(f"peak memory: {peak_memory_mb(device)}")


if __name__ == "__main__":
    main()
