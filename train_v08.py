"""v0.8 training runner (HDC-LM v0.8).

L_total = L_LM + lambda_struct * L_struct, where L_struct is a
head-projected filler-extraction loss: the utilization state is routed
through the EXACT logit path (h_int = h + g*r -> head) and supervised
by next-char prediction over candidate first-chars on fresh-name
sentences "X links to Y.". Fresh names never repeat, so memorization is
useless; only a general extraction mechanism transfers. An earlier
cosine-on-r loss reached struct_val=1.0 while leaving the head
untouched (|g|~0.03) -- this version trains g AND the head jointly.

Controls:
  --shuffle-struct : random tail labels (must kill the benefit)
  --freeze-base    : train only the 256 utilization params
  --force-no-query : force q=ones during structural forwards (ablates q)

Usage:
  python train_v08.py --config configs/v08/v08_D.yaml --seeds 42,43,44
  python train_v08.py --suite [--results experiments/results_v08]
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

# RAM/CPU footprint: this is a tiny (128-d, CPU) model where BLAS thread
# pools cost more than they give. Cap threads (env override allowed) so
# training stays light alongside other work on the machine.
try:
    import os as _os
    _NTHREADS = int(_os.environ.get("V08_THREADS", "4"))
    torch.set_num_threads(max(1, _NTHREADS))
    torch.set_num_interop_threads(1)
except Exception:
    pass

from v08_model import build_v08_from_config
from dataset import BlockDataset
from tokenizer import CharTokenizer
from reason_eval import evaluate_reasoning, lm_metrics, load_eval_items
from utils import (select_device, set_seed, count_parameters,
                   peak_memory_mb, save_checkpoint)
import v08_data as VD


def fresh_names(rng: random.Random, n: int, min_len: int = 2,
                  max_len: int = 4) -> list[str]:
    """Fresh multi-char entity names (never repeat w.h.p.).

    Lengths 2-4 mixed per batch; 1-char names are EXCLUDED from training
    (they are the benchmark's symbol space -- leakage boundary).
    """
    import string
    names = set()
    while len(names) < n:
        L = rng.randint(min_len, max_len)
        names.add(rng.choice(string.ascii_uppercase) +
                  "".join(rng.choice(string.ascii_lowercase)
                           for _ in range(L - 1)))
    # NOTE: insertion (random) order, NOT sorted -- sorting clusters
    # same-initial names adjacently, letting first-char heuristics
    # (predict X[0]) solve the task trivially. Caught by the recency
    # audit; fixed here.
    return list(names)


def fresh_pairs(rng: random.Random, n: int) -> list[dict]:
    """n fresh micro-items: 1-hop extraction + 2-hop composition.

    ext:  prompt "X links to Y." -> Y[0] (extract present filler)
    comp: prompt "X links to Y. Z links to X. Z links to" -> Y[0]
          (Z's two-hop successor is NEVER directly stated: with fresh
          names every step, memorization is impossible -- only
          composition through the trace can solve it).
    Half the comp items carry one disconnected fresh distractor.
    """
    # 6 core names per item + up to 4 jitter names. First-chars are
    # enforced DISTINCT inside each item (sampled per item, not batched):
    # otherwise "predict another name's initial" heuristics score above
    # chance without any mechanism (caught by the recency audit).
    pairs = []
    for i in range(n):
        t = rng.choice(["links", "connected"])
        got: list[str] = []
        seen_letters = set()
        while len(got) < 10:
            w = fresh_names(rng, 1)[0]
            if w[0] not in seen_letters and w not in got:
                seen_letters.add(w[0])
                got.append(w)
        names = got
        b = 0
        pre = ""
        extra = []
        for j in range(rng.randint(0, 2)):
            # position jitter: 0-2 disconnected fresh sentences prepended,
            # so the target sits at varying absolute positions (kills
            # absolute-position memorization; trains invariance).
            u1, u2 = names[b + 6 + 2 * j], names[b + 7 + 2 * j]
            extra += [u1, u2]
            pre += VD.render_sentence(u1, u2, t) + " "
        mode = i % 3
        if mode == 0:
            x, y = names[b], names[b + 1]
            pairs.append({"kind": "ext", "head": x, "tail": y,
                          "extra": extra,
                          "prompt": pre + VD.render_sentence(x, y, t),
                          "answer": y[0]})
        elif mode == 1:
            # IN-CONTEXT RETRIEVAL (benchmark-analogous): the answer is
            # determined by the prompt ("X links to Y" stated, then the
            # forward probe "X links to"), never by weights (fresh names).
            # One hop, but genuine retrieval -- the curriculum step the
            # 2-hop comp task skipped.
            x, y = names[b], names[b + 1]
            pairs.append({"kind": "ret", "head": x, "tail": y,
                          "extra": extra,
                          "prompt": pre + VD.render_sentence(x, y, t) +
                          f" {x} links to",
                          "answer": y[0]})
        else:
            x, y, z = names[b], names[b + 1], names[b + 2]
            ctx = VD.render_sentence(x, y, t) + " " + \
                VD.render_sentence(z, x, t)
            pairs.append({"kind": "comp", "head": z, "tail": y,
                          "extra": extra,
                          "prompt": pre + ctx + f" {z} links to",
                          "answer": y[0]})
    return pairs


def batch_first_chars(pairs: list[dict]) -> list[str]:
    out = []
    for p in pairs:
        for k in ("head", "tail"):
            if p.get(k) and p[k][0] not in out:
                out.append(p[k][0])
        for e in p.get("extra", []):
            if e[0] not in out:
                out.append(e[0])
    return sorted(out)


def cosine_scores(model, tok, sentence: str, candidates: list[str],
                    device) -> torch.Tensor:
    """Pure-mechanism scores: cos(r_last, F(raw_cb)) / 0.1. [K].

    No head involved: isolates whether the 256-param U computes
    extraction by itself (used with --freeze-base as the mechanism
    check, and as the C-variant loss).
    """
    from directional_binding import filler_view
    import math as _math
    ids = tok.encode(sentence)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, aux = model(x, return_aux=True)
    r = aux["r"][0, -1, :]
    rn = r / (r.norm() + 1e-8)
    d = model.config["dimension"]
    keys = []
    for c in candidates:
        cb = model.token_hv.weight[tok.encode(c)[0]] * _math.sqrt(d)
        k = filler_view(cb)
        keys.append(k / (k.norm() + 1e-8))
    return (torch.stack(keys) @ rn) / 0.1


def struct_scores(model, tok, sentence: str, candidates: list[str],
                  device) -> torch.Tensor:
    """Head-projected filler extraction scores [K].

    The utilization state is routed through the EXACT logit path the LM
    uses -- h_int = h + g*r, logits = head(norm(h_int)) -- and scored by
    next-char prediction over the candidate first-chars. This trains g
    AND the head jointly to route filler information to the logits;
    a cosine loss on r alone provably cannot move the head (v0.8
    intermediate finding: g stayed ~0.03, r perfect but unused).
    candidates: single-char strings; returns raw logits over them.
    """
    ids = tok.encode(sentence)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, aux = model(x, return_aux=True)
    h = aux["h"][0, -1, :]
    R = aux["R"][0, -1, :]
    h_int = h + R  # unit-gate merge (same path the LM uses when integrated)
    logits = model.lm_head(model.final_norm(h_int))
    cand_ids = [tok.encode(c)[0] for c in candidates]
    return logits[cand_ids]


SCORE_FN = {"headproj": struct_scores, "cosine": cosine_scores}


def struct_loss(model, tok, pairs: list[dict], device,
                shuffle: bool = False,
                rng: random.Random | None = None,
                score_fn: str = "headproj") -> torch.Tensor:
    """Mean CE over pairs with IN-BATCH negatives (all other names).

    Fresh names never repeat across steps, so memorization is useless:
    only a general extraction mechanism transfers. shuffle=True assigns
    random in-batch tails (control: must stay at chance).
    """
    others = batch_first_chars(pairs)
    tot = torch.zeros((), device=device)
    scorer = SCORE_FN[score_fn]
    for p in pairs:
        tail = p["answer"]
        if shuffle:
            tail = (rng or random).choice(others)
        cands = [tail] + [e for e in others if e != tail]
        scores = scorer(model, tok, p["prompt"], cands, device)
        tot = tot + F.cross_entropy(scores.unsqueeze(0),
                                    torch.tensor([0], device=device))
    return tot / max(1, len(pairs))


@torch.no_grad()
def struct_acc(model, tok, pairs: list[dict], device,
               score_fn: str = "headproj", kind: str | None = None) -> float:
    if kind is not None:
        pairs = [p for p in pairs if p.get("kind") == kind]
    others = batch_first_chars(pairs)
    ok, n = 0, 0
    was_training = model.training
    model.eval()
    scorer = SCORE_FN[score_fn]
    per_kind: dict[str, list[int]] = {}
    for p in pairs:
        c = p["answer"]
        cands = [c] + [e for e in others if e != c]
        scores = scorer(model, tok, p["prompt"], cands, device)
        hit = int(scores.argmax().item() == 0)
        ok += hit
        n += 1
        per_kind.setdefault(p.get("kind", "?"), []).append(hit)
    if was_training:
        model.train()
    return ok / max(1, n)


def train_one_seed(cfg: dict, seed: int, out_dir: str, device,
                   max_steps_override: int | None = None,
                   lambda_override: float | None = None,
                   shuffle_struct: bool = False,
                   freeze_base: bool = False,
                   force_no_query: bool = False,
                   struct_loss_fn: str | None = None,
                   warm_start: str | None = None,
                   no_pivot: bool = False,
                   pivot_word: str | None = None) -> dict:
    mcfg, tcfg = cfg["model"], cfg["training"]
    set_seed(seed)
    lam = lambda_override if lambda_override is not None else float(
        tcfg.get("lambda_struct", 0.0))
    loss_fn = struct_loss_fn or str(tcfg.get("struct_loss_fn", "headproj"))
    if loss_fn not in SCORE_FN:
        raise ValueError(f"unknown struct loss {loss_fn!r}")


    sdir = cfg.get("data", {}).get("synthetic_dir", "data/synthetic")
    train_txt = os.path.join(sdir, "train.txt")
    val_txt = os.path.join(sdir, "val.txt")
    tok = CharTokenizer.load(os.path.join(sdir, "tokenizer.json"))
    ctx = int(mcfg.get("context_length", 128))
    train_ids = tok.encode(open(train_txt, encoding="utf-8").read())
    val_ids = tok.encode(open(val_txt, encoding="utf-8").read())
    train_ds, val_ds = BlockDataset(train_ids, ctx), BlockDataset(val_ids, ctx)
    train_loader = DataLoader(train_ds, batch_size=int(tcfg.get("batch_size", 16)),
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=int(tcfg.get("batch_size", 16)))

    # Fresh-name protocol: train/val RNG streams never overlap, so no
    # name is ever seen twice and memorization is impossible. The corpus
    # audit is retained as a provenance check (templates native to LM).
    struct = VD.build_struct_sets(train_txt)
    train_rng = random.Random(int(tcfg.get("struct_seed", 1234)) + seed)
    val_rng = random.Random(10 ** 6 + int(tcfg.get("struct_seed", 1234)))

    model = build_v08_from_config(cfg, tok.vocab_size).to(device)
    from v08_model import pivot_vector as _pivot_vector
    use_pivot = (not no_pivot) and bool(tcfg.get("pivot_init", True))
    pword = pivot_word or str(tcfg.get("pivot_word", "to"))
    if model.v08.get("utilization") and use_pivot:
        model.util.reset_pivot(_pivot_vector(model, tok, pword))
        print(f"pivot init: word={pword}", flush=True)
    run_cfg_extra = {"pivot_init": use_pivot, "pivot_word": pword}
    if warm_start:
        ck = torch.load(warm_start, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model_state"],
                                                    strict=False)
        assert unexpected == [], unexpected
        print(f"warm-started from {warm_start} (missing={missing})",
              flush=True)
    total, _ = count_parameters(model)
    if freeze_base:
        for name, p in model.named_parameters():
            if not name.startswith("util."):
                p.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(tcfg.get("learning_rate", 0.002)),
                            weight_decay=float(tcfg.get("weight_decay", 0.01)))
    max_steps = max_steps_override or int(tcfg.get("max_steps", 400))
    max_grad = float(tcfg.get("max_grad_norm", 1.0))
    eval_interval = int(tcfg.get("eval_interval", 100))
    n_struct = int(tcfg.get("struct_batch", 8))

    history = {"train_loss": [], "struct_loss": [], "val_loss": [],
               "struct_val": [], "steps": []}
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
        loss_lm = model.__class__.causal_loss(model(x), y)
        if lam > 0 and model.v08.get("utilization"):
            batch_pairs = fresh_pairs(train_rng, n_struct)
            if force_no_query:
                model.util.set_intervention("no_query")
            try:
                loss_st = struct_loss(model, tok, batch_pairs,
                                      device, shuffle=shuffle_struct,
                                      rng=train_rng, score_fn=loss_fn)
            finally:
                if force_no_query:
                    model.util.clear_intervention()
            loss = loss_lm + lam * loss_st
        else:
            loss_st = torch.zeros((), device=device)
            loss = loss_lm
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad)
        opt.step()
        tokens_seen += x.numel()
        if step % 20 == 0 or step == 1:
            history["steps"].append(step)
            history["train_loss"].append(loss_lm.item())
            history["struct_loss"].append(float(loss_st.item()))
            if step % 100 != 0:
                print(f"  ... step {step}/{max_steps} "
                      f"lm {loss_lm.item():.4f} "
                      f"struct {float(loss_st.item()):.4f}", flush=True)
        if step % eval_interval == 0:
            vl = lm_metrics(model, val_loader, device)["val_loss"]
            vp = fresh_pairs(val_rng, 36)
            sv = struct_acc(model, tok, vp, device, score_fn=loss_fn)
            se = struct_acc(model, tok, vp, device, score_fn=loss_fn,
                            kind="ext")
            sr = struct_acc(model, tok, vp, device, score_fn=loss_fn,
                            kind="ret")
            sc = struct_acc(model, tok, vp, device, score_fn=loss_fn,
                            kind="comp")
            history["val_loss"].append({"step": step, "val_loss": vl})
            history["struct_val"].append({"step": step, "acc": sv,
                                          "ext": se, "ret": sr, "comp": sc})
            print(f"  step {step}/{max_steps} lm {loss_lm.item():.4f} "
                  f"struct {float(loss_st.item()):.4f} val {vl:.4f} "
                  f"sval {sv:.3f} (ext {se:.3f} ret {sr:.3f} "
                  f"comp {sc:.3f})", flush=True)
    train_time = time.time() - t0
    lm = lm_metrics(model, val_loader, device)
    _vf = fresh_pairs(val_rng, 66)
    sv_final = struct_acc(model, tok, _vf, device, score_fn=loss_fn)
    sv_ext = struct_acc(model, tok, _vf, device, score_fn=loss_fn,
                        kind="ext")
    sv_ret = struct_acc(model, tok, _vf, device, score_fn=loss_fn,
                        kind="ret")
    sv_comp = struct_acc(model, tok, _vf, device, score_fn=loss_fn,
                         kind="comp")
    st_final = struct_acc(model, tok, fresh_pairs(train_rng, 64), device,
                          score_fn=loss_fn)

    eval_items = load_eval_items(os.path.join(sdir, "eval.json"))
    reasoning = evaluate_reasoning(model, tok, eval_items, device, ctx)

    os.makedirs(out_dir, exist_ok=True)
    run_cfg = dict(cfg)
    run_cfg["training"] = dict(tcfg)
    run_cfg["training"]["lambda_struct_effective"] = lam
    run_cfg["training"]["shuffle_struct"] = shuffle_struct
    run_cfg["training"]["freeze_base"] = freeze_base
    run_cfg["training"]["force_no_query"] = force_no_query
    run_cfg["training"]["struct_loss_fn"] = loss_fn
    run_cfg["training"]["warm_start"] = warm_start
    run_cfg["training"].update(run_cfg_extra)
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
    by_depth = rm.get("by_depth", {})
    metrics = {
        "experiment": cfg["experiment"]["name"], "architecture": "hdc_v08",
        "ablation": cfg["experiment"].get("ablation", "?"), "seed": seed,
        "v07": model.v07_label(), "v08": model.v08_label(),
        "lambda_struct": lam, "shuffle_struct": shuffle_struct,
        "freeze_base": freeze_base, "force_no_query": force_no_query,
        "struct_loss_fn": loss_fn,
        "parameters": total, "trainable_parameters": trainable,
        "util_params": (model.util.n_params()
                        if model.v08.get("utilization") else 0),
        "training_tokens": tokens_seen, "training_time": round(train_time, 1),
        "tokens_per_second": round(tokens_seen / max(train_time, 1e-6), 0),
        "validation_loss": round(lm["val_loss"], 4),
        "perplexity": round(lm["perplexity"], 2),
        "struct_val_acc": round(sv_final, 4),
        "struct_val_ext": round(sv_ext, 4),
        "struct_val_ret": round(sv_ret, 4),
        "struct_val_comp": round(sv_comp, 4),
        "struct_train_acc": round(st_final, 4),
        "accuracy": rm["accuracy"], "seen_accuracy": rm["seen_accuracy"],
        "unseen_accuracy": rm["unseen_accuracy"],
        "one_hop_accuracy": by_depth.get("1"),
        "two_hop_accuracy": by_depth.get("2"),
        "three_hop_accuracy": by_depth.get("3"),
        "four_hop_accuracy": by_depth.get("4"),
        "peak_memory": peak_memory_mb(device), "device": str(device),
        "by_task": rm.get("by_task", {}),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    return metrics


def run_config(config_path: str, results_dir: str, seeds: list[int] | None,
               skip_completed: bool, device,
               max_steps_override=None, lambda_override=None,
               shuffle_struct=False, freeze_base=False,
               force_no_query=False, struct_loss_fn=None,
               warm_start=None, no_pivot=False,
               pivot_word=None) -> list[dict]:
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    if seeds is None:
        seeds = [42, 43, 44]
    suffix = ""
    if shuffle_struct:
        suffix += "_shufstruct"
    if freeze_base:
        suffix += "_frzbase"
    if force_no_query:
        suffix += "_noquery"
    if lambda_override is not None:
        suffix += f"_lam{lambda_override}"
    if struct_loss_fn is not None:
        suffix += f"_{struct_loss_fn}"
    if warm_start is not None:
        suffix += "_warm"
    if no_pivot:
        suffix += "_nopivot"
    if pivot_word is not None:
        suffix += f"_piv{pivot_word}"
    done = []
    for s in seeds:
        out_dir = os.path.join(results_dir, f"{cfg['experiment']['name']}_seed{s}{suffix}")
        if skip_completed and os.path.exists(os.path.join(out_dir, "metrics.json")):
            print(f"skip completed {out_dir}")
            done.append(json.load(open(os.path.join(out_dir, "metrics.json"))))
            continue
        print(f"=== {cfg['experiment']['name']} seed {s}{suffix} ===", flush=True)
        m = train_one_seed(cfg, int(s), out_dir, device, max_steps_override,
                           lambda_override, shuffle_struct, freeze_base,
                           force_no_query, struct_loss_fn, warm_start,
                           no_pivot, pivot_word)
        print(f"seed {s}: val={m['validation_loss']} acc={m['accuracy']} "
              f"struct_val={m['struct_val_acc']}", flush=True)
        done.append(m)
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--results", default="experiments/results_v08")
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-steps", default=None, type=int)
    ap.add_argument("--lambda", dest="lmbda", default=None, type=float)
    ap.add_argument("--shuffle-struct", action="store_true")
    ap.add_argument("--freeze-base", action="store_true")
    ap.add_argument("--force-no-query", action="store_true")
    ap.add_argument("--struct-loss", default=None,
                    choices=["headproj", "cosine"])
    ap.add_argument("--warm-start", default=None)
    ap.add_argument("--no-pivot", action="store_true",
                    help="ones-init for a (init ablation)")
    ap.add_argument("--pivot-word", default=None)
    args = ap.parse_args()
    if args.suite:
        paths = sorted(glob.glob("configs/v08/v08_*.yaml"))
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
                   args.max_steps, args.lmbda, args.shuffle_struct,
                   args.freeze_base, args.force_no_query, args.struct_loss,
                   args.warm_start, args.no_pivot, args.pivot_word)


if __name__ == "__main__":
    main()
