"""v0.9 training runner (learned iterative decoder).

L = L_LM + lr*L_retrieve + lc*L_compose + lg*L_ground, where:
  L_retrieve: q_1 (after 1 iteration) matches the hop-1 target
  L_compose:  q_2 (after 2 iterations) matches the hop-2 target
  L_ground:   head(h + q_K) predicts the answer char (logit path)
Targets/negatives from FRESH micro-items (v09_data; memorization-proof,
distinct initials, 1-char excluded, jittered). Keys: forward-mapped
codebook through the model's OWN LayerNorm (0 new params) for cosine,
or shared lm_head projection (headproj, validated in v0.8).

Controls: --shuffle-struct, --freeze-base, --force-no-query,
--warm-start, --K (train steps), --struct-loss {headproj,cosine}.

Usage: python train_v09.py --config configs/v09/v09_D.yaml --seeds 42
"""

import argparse
import glob
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

try:
    _NTHREADS = int(os.environ.get("V09_THREADS", "4"))
    torch.set_num_threads(max(1, _NTHREADS))
    torch.set_num_interop_threads(1)
except Exception:
    pass

from v09_model import build_v09_from_config
from dataset import BlockDataset
from tokenizer import CharTokenizer
from reason_eval import evaluate_reasoning, lm_metrics, load_eval_items
from utils import (select_device, set_seed, count_parameters,
                   peak_memory_mb, save_checkpoint)
import v09_data as VD


def mapped_key(model, tok, ch: str) -> torch.Tensor:
    """Forward-mapped codebook key (own LN, no position; 0 new params)."""
    d = model.config["dimension"]
    cb = model.token_hv.weight[tok.encode(ch)[0]] * math.sqrt(d)
    blk = model.blocks[0]
    return F.normalize(blk.norm1(cb), p=2, dim=-1, eps=1e-8)


def cosine_state_scores(q: torch.Tensor, keys: list[torch.Tensor],
                        tau: float = 0.1) -> torch.Tensor:
    qn = q / (q.norm() + 1e-8)
    K = torch.stack([k / (k.norm() + 1e-8) for k in keys])
    return (K @ qn) / tau


def headproj_state_scores(model, q: torch.Tensor,
                          candidates: list[str], tok) -> torch.Tensor:
    logits = model.lm_head(model.final_norm(q))
    return logits[[tok.encode(c)[0] for c in candidates]]


def state_scores(model, tok, q: torch.Tensor, candidates: list[str],
                 mode: str) -> torch.Tensor:
    if mode == "cosine":
        return cosine_state_scores(
            q, [mapped_key(model, tok, c) for c in candidates])
    return headproj_state_scores(model, q, candidates, tok)


def struct_forwards(model, tok, items: list[dict], device, K: int):
    """One decoder forward per item. Returns step-states q_0..q_K and the
    merged decision state (h + correction) at the last position."""
    out = []
    for p in items:
        ids = tok.encode(p["prompt"])
        x = torch.tensor([ids], dtype=torch.long, device=device)
        _, aux = model(x, K=K, return_aux=True)
        qs = aux["qs"][-1]  # step-states at last position
        out.append({"qs": [s[0] for s in qs],
                    "merged": aux["qK"][0, -1, :],
                    "prompt": p["prompt"], "answer": p["answer"],
                    "labels": p.get("labels", [p["answer"]]),
                    "kind": p.get("kind", "?")})
    return out


def struct_losses(model, tok, items: list[dict], device, K: int,
                  mode: str, shuffle: bool = False,
                  rng=None) -> dict:
    """Retrieve (q1 vs hop1) + compose (q2 vs hop2) + ground (head(qK)).

    Items lacking a hop-2 label contribute no compose loss. shuffle=True
    replaces all labels with random in-batch chars (control).
    """
    recs = struct_forwards(model, tok, items, device, K)
    others = VD.batch_chars(items)
    lr = torch.zeros((), device=device)
    lc = torch.zeros((), device=device)
    lg = torch.zeros((), device=device)
    nr = nc = ng = 0
    for rec, p in zip(recs, items):
        qs = rec["qs"]
        lab1 = p["labels"][0] if p.get("labels") else p["answer"]
        if shuffle:
            lab1 = (rng or random).choice(others)
        cands = [lab1] + [e for e in others if e != lab1]
        # retrieve: q_1 vs hop-1
        q1 = qs[1] if len(qs) > 1 else qs[-1]
        s = state_scores(model, tok, q1, cands, mode)
        lr = lr + F.cross_entropy(s.unsqueeze(0),
                                  torch.tensor([0], device=device))
        nr += 1
        # compose: q_2 vs hop-2 (comp/comp3 items only)
        if len(p.get("labels", [])) > 1 and len(qs) > 2 and not shuffle:
            lab2 = p["labels"][1]
            c2 = [lab2] + [e for e in others if e != lab2]
            s2 = state_scores(model, tok, qs[2], c2, mode)
            lc = lc + F.cross_entropy(s2.unsqueeze(0),
                                      torch.tensor([0], device=device))
            nc += 1
        elif shuffle and len(p.get("labels", [])) > 1 and len(qs) > 2:
            lab2 = (rng or random).choice(others)
            c2 = [lab2] + [e for e in others if e != lab2]
            s2 = state_scores(model, tok, qs[2], c2, mode)
            lc = lc + F.cross_entropy(s2.unsqueeze(0),
                                      torch.tensor([0], device=device))
            nc += 1
        # ground: head(merged decision state) vs final answer (headproj
        # always: the ground loss is DEFINED as logit-path supervision).
        # merged = h + correction, the same state the LM path uses when
        # integrated (variant C measures it without feeding it to LM).
        true = p["answer"] if not shuffle else (rng or random).choice(
            others)
        cg = [true] + [e for e in others if e != true]
        sg = headproj_state_scores(model, rec["merged"], cg, tok)
        lg = lg + F.cross_entropy(sg.unsqueeze(0),
                                  torch.tensor([0], device=device))
        ng += 1
    return {"retrieve": lr / max(1, nr), "compose": lc / max(1, nc),
            "ground": lg / max(1, ng)}


@torch.no_grad()
def struct_acc(model, tok, items: list[dict], device, K: int,
               mode: str = "headproj", kind: str | None = None,
               hop: int = 0) -> float:
    """Accuracy of q_{hop} (hop=0 → qK grounded) on items (fresh)."""
    if kind is not None:
        items = [p for p in items if p.get("kind") == kind]
    if not items:
        return 0.0
    others = VD.batch_chars(items)
    ok, n = 0, 0
    was_training = model.training
    model.eval()
    for p in items:
        ids = tok.encode(p["prompt"])
        x = torch.tensor([ids], dtype=torch.long, device=device)
        _, aux = model(x, K=K, return_aux=True)
        qs = [s[0] for s in aux["qs"][-1]]
        labels = p.get("labels", [p["answer"]])
        if hop == 0:
            q = aux["qK"][0, -1, :]  # merged decision state (h+correction)
            true = p["answer"]
            cands = [true] + [e for e in others if e != true]
            scores = headproj_state_scores(model, q, cands, tok)
        else:
            idx = min(hop, len(qs) - 1)
            lab = labels[min(hop - 1, len(labels) - 1)]
            cands = [lab] + [e for e in others if e != lab]
            scores = state_scores(model, tok, qs[idx], cands, mode)
        ok += int(scores.argmax().item() == 0)
        n += 1
    if was_training:
        model.train()
    return ok / max(1, n)


def train_one_seed(cfg: dict, seed: int, out_dir: str, device,
                   max_steps_override=None, lambdas=None,
                   shuffle_struct=False, freeze_base=False,
                   force_no_query=False, struct_loss_fn=None,
                   warm_start=None, K_override=None,
                   randomize_structure=False) -> dict:
    mcfg, tcfg = cfg["model"], cfg["training"]
    set_seed(seed)
    lam = dict(tcfg.get("lambdas", {"retrieve": 0.5, "compose": 0.5,
                                    "ground": 0.5}))
    if lambdas:
        lam.update(lambdas)
    K = K_override or int(tcfg.get("K", 3))
    mode = struct_loss_fn or str(tcfg.get("struct_loss_fn", "headproj"))
    sdir = cfg.get("data", {}).get("synthetic_dir", "data/synthetic")
    tok = CharTokenizer.load(os.path.join(sdir, "tokenizer.json"))
    ctx = int(mcfg.get("context_length", 128))
    train_ids = tok.encode(open(os.path.join(sdir, "train.txt"),
                                encoding="utf-8").read())
    val_ids = tok.encode(open(os.path.join(sdir, "val.txt"),
                              encoding="utf-8").read())
    train_loader = DataLoader(BlockDataset(train_ids, ctx),
                              batch_size=int(tcfg.get("batch_size", 16)),
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(BlockDataset(val_ids, ctx),
                            batch_size=int(tcfg.get("batch_size", 16)))
    from v09_model import build_v09_from_config
    model = build_v09_from_config(cfg, tok.vocab_size).to(device)
    if warm_start:
        ck = torch.load(warm_start, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model_state"],
                                                    strict=False)
        assert unexpected == [], unexpected
    total, _ = count_parameters(model)
    dec_params = model.dec.n_params() if model.v09.get("iterative") else 0
    if freeze_base:
        for name, p in model.named_parameters():
            if not name.startswith("dec."):
                p.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(tcfg.get("learning_rate", 0.002)),
                            weight_decay=float(tcfg.get("weight_decay", 0.01)))
    max_steps = max_steps_override or int(tcfg.get("max_steps", 400))
    max_grad = float(tcfg.get("max_grad_norm", 1.0))
    eval_interval = int(tcfg.get("eval_interval", 100))
    n_struct = int(tcfg.get("struct_batch", 8))
    train_rng = random.Random(int(tcfg.get("struct_seed", 1234)) + seed)
    val_rng = random.Random(10 ** 6 + int(tcfg.get("struct_seed", 1234)))

    history = {"train_loss": [], "struct": [], "val_loss": [],
               "struct_val": [], "steps": [], "grad_norms": []}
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
        lm_off = bool(tcfg.get("lm_off", False))
        if lm_off:
            loss_lm = torch.zeros((), device=device)
        else:
            loss_lm = model.__class__.causal_loss(model(x, K=K), y)
        struct = {}
        if (lam["retrieve"] + lam["compose"] + lam["ground"]) > 0 \
                and model.v09.get("iterative"):
            items = VD.gen_items(train_rng, n_struct)
            if randomize_structure:
                # H control: keep labels but destroy the prompt->answer
                # contingency by cyclically permuting prompts across items.
                # A structure-using decoder must fall to chance; a
                # label-memorizing shortcut would be unaffected.
                prompts = [p["prompt"] for p in items]
                items = [dict(p, prompt=prompts[(i + 1) % len(prompts)])
                         for i, p in enumerate(items)]
            if force_no_query:
                model.dec.set_intervention("no_query")
            try:
                struct = struct_losses(model, tok, items, device, K,
                                       mode, shuffle=shuffle_struct,
                                       rng=train_rng)
            finally:
                if force_no_query:
                    model.dec.clear_intervention()
            loss = (loss_lm + lam["retrieve"] * struct["retrieve"] +
                    lam["compose"] * struct["compose"] +
                    lam["ground"] * struct["ground"])
        else:
            loss = loss_lm
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad)
        opt.step()
        tokens_seen += x.numel()
        if step % 20 == 0 or step == 1:
            history["steps"].append(step)
            history["train_loss"].append(loss_lm.item())
            history["struct"].append({k: float(v.detach()) for k, v in
                                      struct.items()})
            history["grad_norms"].append(float(gn))
            if step % 100 != 0:
                print(f"  ... step {step}/{max_steps} lm "
                      f"{loss_lm.item():.4f} st "
                      f"{ {k: round(float(v.detach()), 3) for k, v in struct.items()} }",
                      flush=True)
        if step % eval_interval == 0:
            vl = lm_metrics(model, val_loader, device)["val_loss"]
            vp = VD.gen_items(val_rng, 36)
            sv = {k: struct_acc(model, tok, vp, device, K, mode, kind=k,
                                hop=0)
                  for k in ("ext", "ret", "inv", "isthe", "comp", "comp3")}
            sv["all"] = struct_acc(model, tok, vp, device, K, mode)
            history["val_loss"].append({"step": step, "val_loss": vl})
            history["struct_val"].append({"step": step, **sv})
            print(f"  step {step}/{max_steps} lm {loss_lm.item():.4f} val "
                  f"{vl:.4f} sval { {k: round(v, 3) for k, v in sv.items()} }",
                  flush=True)
    train_time = time.time() - t0
    lm = lm_metrics(model, val_loader, device)
    _vf = VD.gen_items(val_rng, 66)
    svf = {k: struct_acc(model, tok, _vf, device, K, mode, kind=k, hop=0)
           for k in ("ext", "ret", "inv", "isthe", "comp", "comp3")}
    svf["all"] = struct_acc(model, tok, _vf, device, K, mode)
    eval_items = load_eval_items(os.path.join(sdir, "eval.json"))
    reasoning = evaluate_reasoning(model, tok, eval_items, device, ctx)
    os.makedirs(out_dir, exist_ok=True)
    run_cfg = dict(cfg)
    run_cfg["training"] = dict(tcfg)
    run_cfg["training"]["lambdas_effective"] = lam
    run_cfg["training"]["K_effective"] = K
    run_cfg["training"]["shuffle_struct"] = shuffle_struct
    run_cfg["training"]["randomize_structure"] = randomize_structure
    with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(run_cfg, f)
    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f)
    with open(os.path.join(out_dir, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(reasoning, f)
    save_checkpoint(os.path.join(out_dir, "checkpoint.pt"), model, opt,
                    max_steps, run_cfg,
                    os.path.join(sdir, "tokenizer.json"))
    rm = reasoning["metrics"]
    metrics = {
        "experiment": cfg["experiment"]["name"], "architecture": "hdc_v09",
        "seed": seed, "v07": model.v07_label(),
        "lambdas": lam, "K": K, "mode": mode,
        "shuffle_struct": shuffle_struct, "freeze_base": freeze_base,
        "force_no_query": force_no_query,
        "randomize_structure": randomize_structure,
        "parameters": total, "trainable_parameters": trainable,
        "decoder_params": dec_params,
        "training_tokens": tokens_seen, "training_time": round(train_time, 1),
        "tokens_per_second": round(tokens_seen / max(train_time, 1e-6), 0),
        "validation_loss": round(lm["val_loss"], 4),
        "perplexity": round(lm["perplexity"], 2),
        "struct_val": {k: round(v, 4) for k, v in svf.items()},
        "accuracy": rm["accuracy"], "seen_accuracy": rm["seen_accuracy"],
        "unseen_accuracy": rm["unseen_accuracy"],
        "device": str(device),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    return metrics


def run_config(config_path, results_dir, seeds, skip_completed, device,
               max_steps_override=None, lambdas=None, shuffle_struct=False,
               freeze_base=False, force_no_query=False, struct_loss_fn=None,
               warm_start=None, K_override=None, extra_suffix="",
               randomize_structure=False):
    if K_override is not None:
        extra_suffix = f"{extra_suffix}_K{K_override}"
    import yaml as _yaml
    cfg = _yaml.safe_load(open(config_path, encoding="utf-8"))
    if seeds is None:
        seeds = [42, 43, 44]
    suffix = extra_suffix
    if shuffle_struct:
        suffix += "_shufstruct"
    if freeze_base:
        suffix += "_frzbase"
    if force_no_query:
        suffix += "_noquery"
    if randomize_structure:
        suffix += "_randstruct"
    done = []
    for s in seeds:
        out_dir = os.path.join(results_dir, f"{cfg['experiment']['name']}_seed{s}{suffix}")
        if skip_completed and os.path.exists(os.path.join(out_dir, "metrics.json")):
            print(f"skip completed {out_dir}")
            done.append(json.load(open(os.path.join(out_dir, "metrics.json"))))
            continue
        print(f"=== {cfg['experiment']['name']} seed {s}{suffix} ===", flush=True)
        m = train_one_seed(cfg, int(s), out_dir, device, max_steps_override,
                           lambdas, shuffle_struct, freeze_base,
                           force_no_query, struct_loss_fn, warm_start,
                           K_override, randomize_structure)
        print(f"seed {s}: val={m['validation_loss']} acc={m['accuracy']} "
              f"struct={m['struct_val']}", flush=True)
        done.append(m)
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--results", default="experiments/results_v09")
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-steps", default=None, type=int)
    ap.add_argument("--lambdas", default=None,
                    help="retrieve,compose,ground e.g. 0.5,0.5,0.5")
    ap.add_argument("--shuffle-struct", action="store_true")
    ap.add_argument("--freeze-base", action="store_true")
    ap.add_argument("--force-no-query", action="store_true")
    ap.add_argument("--struct-loss", default=None,
                    choices=["headproj", "cosine"])
    ap.add_argument("--warm-start", default=None)
    ap.add_argument("--K", default=None, type=int)
    ap.add_argument("--randomize-structure", action="store_true",
                    help="H control: permute struct prompts, keep labels")
    args = ap.parse_args()
    if args.suite:
        paths = sorted(glob.glob("configs/v09/v09_*.yaml"))
    elif args.config:
        paths = [args.config]
    else:
        ap.error("pass --config <yaml> or --suite")
        return
    first = yaml.safe_load(open(paths[0], encoding="utf-8"))
    device = select_device(args.device or first.get("system", {}).get("device", "auto"))
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    lam = None
    if args.lambdas:
        r, c, g = [float(v) for v in args.lambdas.split(",")]
        lam = {"retrieve": r, "compose": c, "ground": g}
    for p in paths:
        run_config(p, args.results, seeds, not args.no_skip, device,
                   args.max_steps, lam, args.shuffle_struct,
                   args.freeze_base, args.force_no_query, args.struct_loss,
                   args.warm_start, args.K,
                   randomize_structure=args.randomize_structure)


if __name__ == "__main__":
    main()
