"""v0.9 evaluation battery (learned iterative decoder).

Per run directory:
  1. head-NLL on the full v0.7 extended benchmark (L1-L12 + NL) at
     train-K and at K-sweep {1,2,3,4,6} on an L3/L4/L11 subset.
  2. frozen directional ceiling (unchanged reference).
  3. structural probes (fresh ext/ret/inv/isthe/comp/comp3 + 1-char
     transfer) with hop splits (q1/q2/grounded).
  4. causal interventions: zero_q / no_query / rand_ab / swap_q +
     disabled integration + LM-loss effect.
  5. LM metrics + generation (relational + ordinary prompts).

Usage: python eval_v09.py --run <dir> [...] [--device cpu] [--K 3]
       python eval_v09.py --suite [--results experiments/results_v09]
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import yaml

try:
    _NTHREADS = int(os.environ.get("V09_THREADS", "4"))
    torch.set_num_threads(max(1, _NTHREADS))
    torch.set_num_interop_threads(1)
except Exception:
    pass

import eval_v07 as EV07


def load_run(run_dir: str, device):
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml"),
                              encoding="utf-8"))
    from tokenizer import CharTokenizer
    sdir = cfg.get("data", {}).get("synthetic_dir", "data/synthetic")
    tok = CharTokenizer.load(os.path.join(sdir, "tokenizer.json"))
    if cfg.get("model", {}).get("v09", {}).get("iterative"):
        from v09_model import build_v09_from_config
        model = build_v09_from_config(cfg, tok.vocab_size)
    else:
        from v07_model import build_v07_from_config
        model = build_v07_from_config(cfg, tok.vocab_size)
    ckpt = torch.load(os.path.join(run_dir, "checkpoint.pt"),
                       map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, tok, cfg


class _KModel:
    """Callable wrapper fixing the decoder depth K (for NLL scoring)."""

    def __init__(self, model, K):
        self.model = model
        self.K = K

    def __call__(self, x):
        if hasattr(self.model, "dec"):
            return self.model(x, K=self.K)
        return self.model(x)

    def eval(self):
        self.model.eval()
        return self


@torch.no_grad()
def head_eval_K(model, tok, items, device, ctx, K):
    from reason_eval import build_prompt, score_candidates
    km = _KModel(model, K)
    out = []
    for it in items:
        prompt = build_prompt(it)
        try:
            scores = score_candidates(km, tok, prompt, it["candidates"],
                                      device, ctx)
        except Exception:
            scores = {c: float("inf") for c in it["candidates"]}
        pred = min(scores, key=lambda c: (scores[c], c))
        n = len(it["candidates"])
        others = [v for k, v in scores.items() if k != it["answer"]]
        margin = (min(others) - scores.get(it["answer"], float("inf"))
                  if others and it["answer"] in scores else 0.0)
        out.append({"id": it["id"], "level": it["level"],
                    "split": it.get("split"), "answer": it["answer"],
                    "pred": pred, "correct": pred == it["answer"],
                    "margin": margin, "chance": 1.0 / n})
    return out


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
def struct_probes(model, tok, device, K, mode="headproj"):
    import train_v09 as T09
    import random
    import v09_data as VD
    kinds = (None, "ext", "ret", "inv", "isthe", "comp", "comp3")
    if not hasattr(model, "dec"):
        # Baseline substrate without a learned decoder (group A): there are
        # no q-states to probe. Record None (skipped) rather than forcing
        # the v09 decoder API onto a v07 model.
        out = {f"{k or 'all'}_hop{h}": None
               for k in kinds for h in (0, 1, 2)}
        for k in (None, "ret", "comp"):
            out[f"onechar_{k or 'all'}_hop0"] = None
        return out
    out = {}
    pairs = VD.gen_items(random.Random(777001), 66)
    for kind in (None, "ext", "ret", "inv", "isthe", "comp", "comp3"):
        for hop in (0, 1, 2):
            # hop>0 only meaningful where labels exist; helper handles it
            out[f"{kind or 'all'}_hop{hop}"] = T09.struct_acc(
                model, tok, pairs, device, K, mode, kind=kind, hop=hop)
    # 1-char transfer probes (never in training)
    import string as _s
    rng = random.Random(31337)
    lets = [c for c in _s.ascii_uppercase]
    oc = []
    for i in range(66):
        x, y, z = rng.sample(lets, 3)
        if i % 2 == 0:
            oc.append({"kind": "ret", "prompt": f"{x} links to {y}. "
                       f"{x} links to", "answer": y,
                       "labels": [y]})
        else:
            oc.append({"kind": "comp", "prompt": f"{x} links to {y}. "
                       f"{z} links to {x}. {z} links to", "answer": y,
                       "labels": [x, y]})
    for kind in (None, "ret", "comp"):
        out[f"onechar_{kind or 'all'}_hop0"] = T09.struct_acc(
            model, tok, oc, device, K, mode, kind=kind, hop=0)
    return out


@torch.no_grad()
def causal_battery(model, tok, items, device, ctx, K):
    from reason_eval import build_prompt, score_candidates
    sub = [it for it in items if it["level"] in
           ("L1_retrieval", "L3_swap", "L4_two_hop")][:256]
    out = {}
    has_dec = hasattr(model, "dec")
    modes = {"clean": None}
    if has_dec:
        modes.update({"zero_q": {"mode": "zero_q"},
                      "no_query": {"mode": "no_query"},
                      "rand_ab": {"mode": "rand_ab"},
                      "swap_q": {"mode": "swap_q"}})
    base_preds = {}
    for name, iv in modes.items():
        km = _KModel(model, K)
        if iv and has_dec:
            model.dec.set_intervention(**iv)
        try:
            ok, n, switches = 0, 0, 0
            for it in sub:
                prompt = build_prompt(it)
                try:
                    sc = score_candidates(km, tok, prompt,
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
            if iv and has_dec:
                model.dec.clear_intervention()
    if has_dec:
        from torch.utils.data import DataLoader
        from dataset import BlockDataset
        from model import HDCLanguageModel
        val_ids = tok.encode(open("data/synthetic/val.txt",
                                  encoding="utf-8").read())
        loader = DataLoader(BlockDataset(val_ids, ctx), batch_size=16)
        for tag, iv in (("lm_clean", None), ("lm_zero_q", {"mode": "zero_q"})):
            if iv:
                model.dec.set_intervention(**iv)
            try:
                tot, nn = 0.0, 0
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    tot += HDCLanguageModel.causal_loss(
                        model(x, K=K), y).item()
                    nn += 1
                out[tag] = {"val_loss": tot / max(1, nn)}
            finally:
                if iv:
                    model.dec.clear_intervention()
    return out


GEN_PROMPTS = [
    "Brin is connected to",
    "A links to",
    "A links to B. B links to C. A reaches in",
    "Dalen guards the quiet tower. Quinn links to",
]


def eval_run(run_dir: str, device, out_path: str, K: int,
             fast: bool = False) -> dict:
    import v07_data as VD
    t0 = time.time()
    model, tok, cfg = load_run(run_dir, device)
    ctx = model.config["context_length"]
    bench = VD.generate_v07(seed=7)
    head = head_eval_K(model, tok, bench, device, ctx, K)
    # K-sweep on reasoning subset
    sub = [it for it in bench if it["level"] in
           ("L3_swap", "L4_two_hop", "L11_recombination")]
    ksweep = {}
    if not fast:
        for kk in (1, 2, 3, 4, 6):
            t1 = time.time()
            recs = head_eval_K(model, tok, sub, device, ctx, kk)
            ksweep[f"K{kk}"] = {
                "acc": sum(r["correct"] for r in recs) / len(recs),
                "sec_per_item": (time.time() - t1) / max(1, len(recs))}
    else:
        recs = head_eval_K(model, tok, sub, device, ctx, K)
        ksweep[f"K{K}"] = {
            "acc": sum(r["correct"] for r in recs) / len(recs),
            "sec_per_item": 0.0}
    fz = frozen_records(model, tok, bench, device)
    probes = struct_probes(model, tok, device, K)
    causal = {} if fast else causal_battery(model, tok, bench, device, ctx, K)
    lm = EV07.lm_eval(model, tok, device)
    gen = EV07.generate(model, tok, GEN_PROMPTS + [
        open("data/synthetic/val.txt", encoding="utf-8").read()[:80]],
        device)
    tps = EV07.throughput(model, device)
    res = {"run": run_dir, "K_eval": K,
           "head": {"records": head, "agg": EV07.aggregate(head)},
           "ksweep": ksweep,
           "frozen_dir": {"records": fz["dir"],
                          "agg": EV07.aggregate(fz["dir"])},
           "frozen_sym": {"records": fz["sym"],
                          "agg": EV07.aggregate(fz["sym"])},
           "probes": probes, "causal": causal, "lm": lm,
           "tokens_per_second": round(tps, 0),
           "generation": gen,
           "wall_seconds": round(time.time() - t0, 1)}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f)
    ha = res["head"]["agg"]
    print(f"{run_dir}: head={ha['accuracy']:.4f} ksweep={ksweep} "
          f"frozentop={res['frozen_dir']['agg']['accuracy']:.4f} "
          f"val={lm['val_loss']:.4f} wall={res['wall_seconds']}s", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, action="append")
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--results", default="experiments/results_v09")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--K", default=3, type=int)
    ap.add_argument("--fast", action="store_true",
                    help="skip K-sweep and causal battery (head, frozen, "
                    "probes, LM, generation only); full battery reserved "
                    "for primary runs")
    args = ap.parse_args()
    from utils import select_device
    device = select_device(args.device)
    if args.suite:
        import glob
        runs = sorted(glob.glob(os.path.join(args.results, "v09_*_exp_seed*")))
        runs = [r for r in runs if os.path.exists(
            os.path.join(r, "checkpoint.pt"))]
    else:
        runs = args.run or []
    for r in runs:
        tag = os.path.basename(r)
        out = os.path.join(args.results, f"eval09_{tag}.json")
        if os.path.exists(out):
            print(f"skip completed {out}", flush=True)
            continue
        eval_run(r, device, out, args.K, fast=args.fast)
    print("eval complete", flush=True)


if __name__ == "__main__":
    main()
