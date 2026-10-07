"""Stage-1 frozen-readout runner (HDC-LM v0.6).

No training, no architecture changes, no new parameters. Loads frozen
checkpoints, runs the reason_data.py benchmark through the forward pass
once per item, and scores every zero-parameter readout against the
learned-head baseline on the IDENTICAL items/candidates.

Usage:
  python run_readouts.py [--seeds 42,43,44] [--variants fixed_099,baseline_full]
      [--results experiments/results_v06] [--device cpu] [--quick]

Outputs:
  readout_v06_<variant>_seed<seed>.json, v06_stage1_summary.json
"""

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import reason_data as RD
import readouts as RO
import binding_diagnostics as BX

STAGES = ["block0.trace", "block1.trace", "block1.memory_output",
          "final_normed"]


def build_codebook(model, tok) -> dict:
    """Content HVs for every single-char vocab symbol (generic knowledge)."""
    import math
    cb = {}
    for ch in tok.itos:
        if len(ch) == 1 and ch != "\n":
            try:
                cb[ch] = BX.content_hv(model, tok, ch)
            except AssertionError:
                pass
    return cb


@torch.no_grad()
def item_traces(model, tok, prompt: str, device) -> dict[str, torch.Tensor]:
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, stages = model(x, return_diagnostics=True)
    return {s: stages[s][0, -1, :].detach().cpu().float() for s in STAGES}


def heuristic_scores(item: dict, kind: str) -> dict:
    """Premise-aware reference controls (LABELED, not readouts)."""
    cands = item["candidates"]
    if kind == "recency":
        # last entity-char mentioned in premises
        letters = re.findall(r"[A-Z]", " ".join(item["premises"]))
        pick = f" {letters[-1]}." if letters else cands[0]
    elif kind == "first":
        letters = re.findall(r"[A-Z]", " ".join(item["premises"]))
        pick = f" {letters[0]}." if letters else cands[0]
    elif kind == "absent":
        in_prem = set(re.findall(r"[A-Z]", " ".join(item["premises"])))
        outsiders = [c for c in cands
                     if (RO.cand_symbol(c) or "") not in in_prem]
        pick = outsiders[0] if outsiders else cands[0]
    else:
        raise ValueError(kind)
    return {c: (1.0 if c == pick else 0.0) for c in cands}


def run_variant_seed(variant: str, seed: int, items: list[dict], device,
                     out_dir: str) -> dict:
    from reason_eval import build_prompt, score_candidates
    t0 = time.time()
    model, tok, _ = BX.load_variant_model(variant, seed, device)
    codebook = build_codebook(model, tok)
    steps = {"step0": BX.step_code_of(model, 0),
             "step1": BX.step_code_of(model, 1)}
    res = {"variant": variant, "seed": seed, "n": len(items),
           "by_level": {}}
    # per-item records (compact)
    n_fwd = 0
    for it in items:
        prompt = build_prompt(it)
        traces = item_traces(model, tok, prompt, device)
        n_fwd += 1
        qi = RO.parse_query(it["query"])
        rec = {"id": it["id"], "level": it["level"], "split": it["split"],
               "answer": it["answer"], "acc": {}}
        for stage in STAGES:
            T = traces[stage]
            for name, fn in RO.READOUTS.items():
                scores = fn(T, qi, it["candidates"], codebook, steps)
                pred = RO.predict(scores)
                key = f"{name}@{stage}"
                rec["acc"][key] = {
                    "pred": pred, "correct": pred == it["answer"],
                    "margin": round(scores[pred if pred == it["answer"]
                                           else it["answer"]] -
                                    max(v for k, v in scores.items()
                                        if k != it["answer"]), 4)
                    if it["answer"] in scores else None,
                }
        # learned-head baseline (identical candidates)
        hscores = score_candidates(model, tok, prompt, it["candidates"],
                                   device, 128)
        n_fwd += len(it["candidates"])
        hpred = min(hscores, key=lambda c: (hscores[c], c))
        rec["acc"]["head"] = {"pred": hpred, "correct": hpred == it["answer"]}
        for hk in ("recency", "first", "absent"):
            hs = heuristic_scores(it, hk)
            hp = RO.predict(hs)
            rec["acc"][f"heur_{hk}"] = {"pred": hp,
                                        "correct": hp == it["answer"]}
        lv = res["by_level"].setdefault(it["level"] + "|" + it["split"], [])
        lv.append(rec)
    # aggregate
    agg = {}
    for lvkey, recs in res["by_level"].items():
        keys = list(recs[0]["acc"].keys())
        agg[lvkey] = {}
        for k in keys:
            c = sum(r["acc"][k]["correct"] for r in recs)
            agg[lvkey][k] = {"acc": round(c / len(recs), 4), "n": len(recs),
                             "n_correct": c}
    res["agg"] = agg
    res["wall_seconds"] = round(time.time() - t0, 1)
    res["n_forwards"] = n_fwd
    with open(os.path.join(out_dir, f"readout_v06_{variant}_seed{seed}.json"),
              "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--variants", default="fixed_099,baseline_full")
    ap.add_argument("--results", default="experiments/results_v06")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bench-seed", type=int, default=7)
    ap.add_argument("--n-per-cell", type=int, default=48)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    from utils import select_device
    device = select_device(args.device)
    os.makedirs(args.results, exist_ok=True)
    n = 8 if args.quick else args.n_per_cell
    items = RD.generate_all(seed=args.bench_seed, n_per_cell=n,
                            n_L6_per_k=4 if args.quick else 24)
    print(f"benchmark: {len(items)} items", flush=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    variants = [v.strip() for v in args.variants.split(",")]
    for v in variants:
        for s in seeds:
            print(f"=== Stage1 readout: {v} seed {s} ===", flush=True)
            r = run_variant_seed(v, s, items, device, args.results)
            print(f"  done in {r['wall_seconds']}s, "
                  f"{r['n_forwards']} forwards", flush=True)
    print("Stage 1 readout complete", flush=True)


if __name__ == "__main__":
    main()
