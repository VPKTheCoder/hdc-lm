"""v0.8 evaluation battery (HDC-LM v0.8).

Per run directory (any v08 config, incl. controls):
  1. head-NLL on the full v0.7 extended benchmark (L1-L12 + NL).
  2. frozen directional ceiling (v07_readouts dir + sym) on the same items.
  3. structural mechanism probes: fresh-name ext/ret/comp (2-4 char) and
     1-char transfer probes.
  4. causal interventions: zero_r / no_query / rand_ab / swap_r --
     effect on head-NLL, struct probes, and LM loss.
  5. LM metrics + generation samples (same prompts as v0.7 + relational).

Usage: python eval_v08.py --run <dir> [more dirs] [--device cpu]
       python eval_v08.py --suite [--results experiments/results_v08]
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import yaml

# Keep eval light alongside other work (see train_v08.py).
try:
    import os as _os
    _NTHREADS = int(_os.environ.get("V08_THREADS", "4"))
    torch.set_num_threads(max(1, _NTHREADS))
    torch.set_num_interop_threads(1)
except Exception:
    pass

import eval_v07 as EV07


def load_run(run_dir: str, device):
    """Load (model, tok, cfg) from a v08 (or v07-E) run directory."""
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml"),
                              encoding="utf-8"))
    from tokenizer import CharTokenizer
    from utils import load_checkpoint
    sdir = cfg.get("data", {}).get("synthetic_dir", "data/synthetic")
    tok = CharTokenizer.load(os.path.join(sdir, "tokenizer.json"))
    if cfg.get("model", {}).get("v08", {}).get("utilization"):
        from v08_model import build_v08_from_config
        model = build_v08_from_config(cfg, tok.vocab_size)
    else:
        from v07_model import build_v07_from_config
        model = build_v07_from_config(cfg, tok.vocab_size)
    ckpt = torch.load(os.path.join(run_dir, "checkpoint.pt"),
                       map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, tok, cfg


@torch.no_grad()
def struct_probe(model, tok, pairs: list[dict], device,
                 score_fn: str = "headproj") -> dict:
    import train_v08 as T08
    overall = T08.struct_acc(model, tok, pairs, device, score_fn=score_fn)
    out = {"overall": overall}
    for kind in ("ext", "ret", "comp"):
        sub = [p for p in pairs if p.get("kind") == kind]
        if sub:
            out[kind] = T08.struct_acc(model, tok, sub, device,
                                       score_fn=score_fn)
    return out


def head_records(model, tok, items, device, ctx):
    return EV07.head_eval(model, tok, items, device, ctx)


def frozen_records(model, tok, items, device):
    import v07_readouts as VR
    geom = VR.build_geom(model, tok)
    res = {"dir": [], "sym": []}
    with torch.no_grad():
        for it in items:
            prompt = " ".join(it["premises"]) + " " + it["query"]
            ids = tok.encode(prompt)
            pre = " ".join(it["premises"])
            p_len = len(tok.encode(pre))
            if p_len < 2 or len(ids) > model.config["context_length"]:
                for mode in res:
                    res[mode].append({"id": it["id"], "level": it["level"],
                                      "split": it.get("split"),
                                      "answer": it["answer"], "pred": None,
                                      "correct": False, "margin": 0.0,
                                      "skipped": True})
                continue
            x = torch.tensor([ids], dtype=torch.long, device=device)
            try:
                _, stages = model(x, return_diagnostics=True)
            except Exception:
                for mode in res:
                    res[mode].append({"id": it["id"], "level": it["level"],
                                      "split": it.get("split"),
                                      "answer": it["answer"], "pred": None,
                                      "correct": False, "margin": 0.0,
                                      "skipped": True})
                continue
            Tp = stages["block0.trace"][0, :p_len, :].detach().cpu().float()
            try:
                qi = VR.parse_v07(it["query"])
            except ValueError:
                for mode in res:
                    res[mode].append({"id": it["id"], "level": it["level"],
                                      "split": it.get("split"),
                                      "answer": it["answer"], "pred": None,
                                      "correct": False, "margin": 0.0,
                                      "skipped": True})
                continue
            wide = it["level"] in ("L5_three_hop", "L11_recombination",
                                   "L12_extrapolation")
            for mode in ("dir", "sym"):
                try:
                    scores = VR.score_candidates(Tp, qi, it["candidates"],
                                                 geom, mode, wide_pool=wide)
                    pred = VR.predict(scores)
                    m = VR.margin(scores, it["answer"])
                    ok = all(v == v for v in scores.values())
                except Exception:
                    pred, m, ok = None, 0.0, False
                res[mode].append({"id": it["id"], "level": it["level"],
                                  "split": it.get("split"),
                                  "answer": it["answer"], "pred": pred,
                                  "correct": bool(ok and pred == it["answer"]),
                                  "margin": m if ok else 0.0,
                                  "skipped": not ok})
    return res


@torch.no_grad()
def causal_battery(model, tok, items, device, ctx):
    """Intervention effects on head-NLL (subset for speed: 256 items)."""
    from reason_eval import build_prompt, score_candidates
    sub = [it for it in items if it["level"] in
           ("L1_retrieval", "L3_swap", "L4_two_hop")][:256]
    out = {}
    has_util = hasattr(model, "util")
    modes = {"clean": None}
    if has_util:
        modes.update({"zero_r": {"mode": "zero_r"},
                      "no_query": {"mode": "no_query"},
                      "rand_ab": {"mode": "rand_ab"},
                      "swap_r": {"mode": "swap_r"}})
    for name, iv in modes.items():
        if iv and has_util:
            model.util.set_intervention(**iv)
        try:
            ok, n, switches = 0, 0, 0
            base_preds = {}
            for it in sub:
                prompt = build_prompt(it)
                try:
                    sc = score_candidates(model, tok, prompt,
                                          it["candidates"], device, ctx)
                except Exception:
                    continue
                pred = min(sc, key=lambda c: (sc[c], c))
                n += 1
                ok += (pred == it["answer"])
                if name == "clean":
                    base_preds[it["id"]] = pred
                elif it["id"] in base_preds:
                    switches += (pred != base_preds[it["id"]])
            out[name] = {"acc": ok / max(1, n), "n": n,
                         "switches": switches}
        finally:
            if iv and has_util:
                model.util.clear_intervention()
    # LM-loss effect of zeroing r (full val pass, cheap approx: 1 loader)
    if has_util:
        from torch.utils.data import DataLoader
        from dataset import BlockDataset
        from model import HDCLanguageModel
        val_ids = tok.encode(open("data/synthetic/val.txt",
                                  encoding="utf-8").read())
        loader = DataLoader(BlockDataset(val_ids, ctx), batch_size=16)
        for tag, iv in (("lm_clean", None), ("lm_zero_r", {"mode": "zero_r"})):
            if iv:
                model.util.set_intervention(**iv)
            try:
                tot, nn = 0.0, 0
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    tot += HDCLanguageModel.causal_loss(
                        model(x), y).item()
                    nn += 1
                out[tag] = {"val_loss": tot / max(1, nn)}
            finally:
                if iv:
                    model.util.clear_intervention()
    return out


def eval_run(run_dir: str, device, out_path: str) -> dict:
    import v07_data as VD
    import train_v08 as T08
    import random
    t0 = time.time()
    model, tok, cfg = load_run(run_dir, device)
    ctx = model.config["context_length"]
    bench = VD.generate_v07(seed=7)
    head = head_records(model, tok, bench, device, ctx)
    fz = frozen_records(model, tok, bench, device)
    # structural probes (v08 models only; A has no utilization path)
    probes = {}
    _has_util = hasattr(model, "util")
    for tag, n, strlen in (("fresh", 66, False), ("onechar", 66, True)):
        if not _has_util:
            probes[tag] = {}
            continue
        if strlen:
            rng = random.Random(31337)
            import string as _s
            pairs = []
            lets = [c for c in _s.ascii_uppercase]
            for i in range(n):
                x, y, z = rng.sample(lets, 3)
                if i % 2 == 0:
                    pairs.append({"kind": "ext", "head": x, "tail": y,
                                  "prompt": f"{x} links to {y}.",
                                  "answer": y})
                else:
                    pairs.append({"kind": "comp", "head": z, "tail": y,
                                  "prompt": f"{x} links to {y}. "
                                  f"{z} links to {x}. {z} links to",
                                  "answer": y})
        else:
            pairs = T08.fresh_pairs(random.Random(777001), n)
        probes[tag] = struct_probe(model, tok, pairs, device)
    causal = causal_battery(model, tok, bench, device, ctx)
    lm = EV07.lm_eval(model, tok, device)
    gen = EV07.generate(model, tok, [
        "Brin is connected to", "A links to",
        open("data/synthetic/val.txt", encoding="utf-8").read()[:80],
        "A links to B. B links to C. A reaches in",
    ], device)
    tps = EV07.throughput(model, device)
    res = {"run": run_dir,
           "head": {"records": head, "agg": EV07.aggregate(head)},
           "frozen_dir": {"records": fz["dir"],
                          "agg": EV07.aggregate(fz["dir"])},
           "frozen_sym": {"records": fz["sym"],
                          "agg": EV07.aggregate(fz["sym"])},
           "probes": probes, "causal": causal, "lm": lm,
           "tokens_per_second": round(tps, 0), "generation": gen,
           "wall_seconds": round(time.time() - t0, 1)}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f)
    ha = res["head"]["agg"]
    print(f"{run_dir}: head={ha['accuracy']:.4f} "
          f"frozentop={res['frozen_dir']['agg']['accuracy']:.4f} "
          f"probes={probes} val={lm['val_loss']:.4f} "
          f"wall={res['wall_seconds']}s", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, action="append")
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--results", default="experiments/results_v08")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    from utils import select_device
    device = select_device(args.device)
    if args.suite:
        import glob
        runs = sorted(glob.glob(os.path.join(args.results, "v08_*_exp_seed*")))
        runs = [r for r in runs if os.path.exists(
            os.path.join(r, "checkpoint.pt"))]
    else:
        runs = args.run or []
    for r in runs:
        tag = os.path.basename(r)
        out = os.path.join(args.results, f"eval08_{tag}.json")
        if os.path.exists(out):
            print(f"skip completed {out}", flush=True)
            continue
        eval_run(r, device, out)
    print("eval complete", flush=True)


if __name__ == "__main__":
    main()
