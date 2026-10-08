"""v0.7 training runner (HDC-LM v0.7).

Same protocol as experiments/run_ablation.py (identical dataset,
tokenizer, budget, seeds) but builds HDCLanguageModelV07 from
configs/v07/*.yaml. Variant A (v0.4 fixed_099 baseline) is NOT
retrained: it reuses experiments/results/fixed_decay_099_exp_seed*.

Usage:
  python run_v07.py --config configs/v07/v07_B.yaml --seeds 42,43,44
  python run_v07.py --suite [--results experiments/results_v07] [--device cpu]
  python run_v07.py --config configs/v07/v07_B.yaml --seeds 42 --max-steps 100 --results experiments/results_v07_smoke
"""

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import yaml
from torch.utils.data import DataLoader

from v07_model import build_v07_from_config
from dataset import BlockDataset
from tokenizer import CharTokenizer
from reason_eval import evaluate_reasoning, lm_metrics, load_eval_items
from utils import (select_device, set_seed, count_parameters,
                   peak_memory_mb, save_checkpoint)


def ensure_dataset(cfg: dict):
    sdir = cfg.get("data", {}).get("synthetic_dir", "data/synthetic")
    train_txt = os.path.join(sdir, "train.txt")
    tok_path = os.path.join(sdir, "tokenizer.json")
    if not os.path.exists(train_txt):
        raise FileNotFoundError(f"missing synthetic corpus {train_txt}")
    return train_txt, os.path.join(sdir, "val.txt"), tok_path


def train_one_seed(cfg: dict, seed: int, out_dir: str, device,
                   max_steps_override: int | None = None) -> dict:
    mcfg, tcfg = cfg["model"], cfg["training"]
    set_seed(seed)
    train_txt, val_txt, tok_path = ensure_dataset(cfg)
    tok = CharTokenizer.load(tok_path)
    ctx = int(mcfg.get("context_length", 128))
    train_ids = tok.encode(open(train_txt, encoding="utf-8").read())
    val_ids = tok.encode(open(val_txt, encoding="utf-8").read())
    train_ds, val_ds = BlockDataset(train_ids, ctx), BlockDataset(val_ids, ctx)
    train_loader = DataLoader(train_ds, batch_size=int(tcfg.get("batch_size", 16)),
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=int(tcfg.get("batch_size", 16)))

    model = build_v07_from_config(cfg, tok.vocab_size).to(device)
    total, trainable = count_parameters(model)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=float(tcfg.get("learning_rate", 0.002)),
                            weight_decay=float(tcfg.get("weight_decay", 0.01)))
    max_steps = max_steps_override or int(tcfg.get("max_steps", 400))
    max_grad = float(tcfg.get("max_grad_norm", 1.0))
    eval_interval = int(tcfg.get("eval_interval", 100))

    history = {"train_loss": [], "val_loss": [], "steps": []}
    model.train()
    t0, tokens_seen = time.time(), 0
    data_iter = iter(train_loader)
    for step in range(1, max_steps + 1):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, y = next(data_iter)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = model.__class__.causal_loss(model(x), y)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad)
        opt.step()
        tokens_seen += x.numel()
        if step % 20 == 0 or step == 1:
            history["steps"].append(step)
            history["train_loss"].append(loss.item())
        if step % eval_interval == 0:
            vl = lm_metrics(model, val_loader, device)["val_loss"]
            history["val_loss"].append({"step": step, "val_loss": vl})
            print(f"  step {step}/{max_steps} loss {loss.item():.4f} "
                  f"val {vl:.4f}", flush=True)
    train_time = time.time() - t0
    lm = lm_metrics(model, val_loader, device)

    eval_items = load_eval_items(os.path.join(cfg["data"].get("synthetic_dir", "data/synthetic"),
                                              "eval.json"))
    reasoning = evaluate_reasoning(model, tok, eval_items, device, ctx)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f)
    with open(os.path.join(out_dir, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(reasoning, f)
    save_checkpoint(os.path.join(out_dir, "checkpoint.pt"), model, opt,
                    max_steps, cfg, tok_path)

    rm = reasoning["metrics"]
    by_depth = rm.get("by_depth", {})
    metrics = {
        "experiment": cfg["experiment"]["name"], "architecture": "hdc_v07",
        "ablation": cfg["experiment"].get("ablation", "?"), "seed": seed,
        "v07": model.v07_label(),
        "parameters": total, "trainable_parameters": trainable,
        "training_tokens": tokens_seen, "training_time": round(train_time, 1),
        "tokens_per_second": round(tokens_seen / max(train_time, 1e-6), 0),
        "validation_loss": round(lm["val_loss"], 4), "perplexity": round(lm["perplexity"], 2),
        "accuracy": rm["accuracy"], "seen_accuracy": rm["seen_accuracy"],
        "unseen_accuracy": rm["unseen_accuracy"],
        "one_hop_accuracy": by_depth.get("1"), "two_hop_accuracy": by_depth.get("2"),
        "three_hop_accuracy": by_depth.get("3"), "four_hop_accuracy": by_depth.get("4"),
        "peak_memory": peak_memory_mb(device), "device": str(device),
        "by_task": rm.get("by_task", {}),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    return metrics


def run_config(config_path: str, results_dir: str, seeds: list[int] | None,
               skip_completed: bool, device,
               max_steps_override: int | None = None) -> list[dict]:
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    if seeds is None:
        seeds = [42, 43, 44]
    done = []
    for s in seeds:
        out_dir = os.path.join(results_dir, f"{cfg['experiment']['name']}_seed{s}")
        if skip_completed and os.path.exists(os.path.join(out_dir, "metrics.json")):
            print(f"skip completed {out_dir}")
            done.append(json.load(open(os.path.join(out_dir, "metrics.json"))))
            continue
        print(f"=== {cfg['experiment']['name']} seed {s} ===", flush=True)
        m = train_one_seed(cfg, int(s), out_dir, device, max_steps_override)
        print(f"seed {s}: val_loss={m['validation_loss']} acc={m['accuracy']} "
              f"unseen={m['unseen_accuracy']}", flush=True)
        done.append(m)
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--suite", action="store_true",
                    help="run all configs/v07/v07_*.yaml")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--results", default="experiments/results_v07")
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-steps", default=None, type=int)
    args = ap.parse_args()

    if args.suite:
        paths = sorted(glob.glob("configs/v07/v07_*.yaml"))
    elif args.config:
        paths = [args.config]
    else:
        ap.error("pass --config <yaml> or --suite")
        return
    first = yaml.safe_load(open(paths[0], encoding="utf-8"))
    device = select_device(args.device or first.get("system", {}).get("device", "auto"))
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    for p in paths:
        run_config(p, args.results, seeds, not args.no_skip, device,
                   args.max_steps)


if __name__ == "__main__":
    main()
