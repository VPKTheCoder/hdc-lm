"""Evaluate a checkpoint: validation loss / perplexity on a text file.

Usage:
    python evaluate.py --checkpoint experiments/checkpoints/step_300.pt --data data.txt
"""

import argparse
import math
import torch
from torch.utils.data import DataLoader

from model import HDCLanguageModel
from dataset import build_datasets
from tokenizer import CharTokenizer
from utils import select_device, load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--split", default="val", choices=["val", "train"])
    args = ap.parse_args()

    device = select_device(args.device)
    ckpt_probe = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt_probe["config"]
    mcfg = cfg["model"]
    tok = CharTokenizer.load(ckpt_probe.get("tokenizer_path") or "experiments/checkpoints/tokenizer.json")
    _, train_ds, val_ds = build_datasets(args.data, int(mcfg["context_length"]),
                                         float(cfg["data"].get("validation_split", 0.1)), tok)
    ds = val_ds if args.split == "val" else train_ds
    loader = DataLoader(ds, batch_size=16)
    model = HDCLanguageModel(vocab_size=tok.vocab_size, dimension=int(mcfg["dimension"]),
                             context_length=int(mcfg["context_length"]),
                             num_layers=int(mcfg["num_layers"]),
                             memory_size=int(mcfg["memory_size"]))
    load_checkpoint(args.checkpoint, model)
    model.to(device).eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            tot += HDCLanguageModel.causal_loss(model(x), y).item()
            n += 1
    loss = tot / max(1, n)
    print(f"split={args.split} blocks={len(ds)} loss={loss:.4f} ppl={math.exp(min(loss, 20)):.2f}")


if __name__ == "__main__":
    main()
