"""Prefix-trace readout battery (v0.6 Case-C investigation).

Question: does query-suffix domination explain readout failure? Take the
frozen trace at the LAST PREMISE position (no query chars bundled yet) and
run the identical zero-parameter readouts.

Legitimacy: the readout still receives only (T, query, candidates,
codebook). The slice position uses the premise TOKEN COUNT (input
structure the model itself produces when tokenizing), never premise
content, answers, or metadata. Labeled PREFIX-EXPLORATORY throughout.

Usage: python run_prefix_readouts.py [--seeds 42,43,44]
         [--variants fixed_099,baseline_full] [--results experiments/results_v06]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import reason_data as RD
import readouts as RO
import binding_diagnostics as BX
from reason_eval import build_prompt

STAGES = ["block0.trace", "block1.trace"]


@torch.no_grad()
def prefix_traces(model, tok, item: dict, device) -> dict:
    """Stage vectors at last-premise position (before any query char)."""
    pre = " ".join(item["premises"])
    full = build_prompt(item)
    assert full.startswith(pre), "prompt must start with premises"
    p_len = len(tok.encode(pre))
    ids = tok.encode(full)
    assert p_len < len(ids), "query must add tokens"
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, stages = model(x, return_diagnostics=True)
    return {s + "@prefix": stages[s][0, p_len - 1, :].detach().cpu().float()
            for s in STAGES}


def run_variant_seed(variant: str, seed: int, items: list[dict], device,
                     out_dir: str) -> dict:
    model, tok, _ = BX.load_variant_model(variant, seed, device)
    import math
    codebook = {}
    for ch in tok.itos:
        if len(ch) == 1 and ch != "\n":
            try:
                codebook[ch] = BX.content_hv(model, tok, ch)
            except AssertionError:
                pass
    steps = {"step1": BX.step_code_of(model, 1)}
    agg: dict[str, dict] = {}
    for it in items:
        traces = prefix_traces(model, tok, it, device)
        qi = RO.parse_query(it["query"])
        lvkey = it["level"] + "|" + it["split"]
        cell = agg.setdefault(lvkey, {})
        for stage, T in traces.items():
            for name, fn in RO.READOUTS.items():
                key = f"{name}@{stage}"
                scores = fn(T, qi, it["candidates"], codebook, steps)
                pred = RO.predict(scores)
                d = cell.setdefault(key, {"n": 0, "n_correct": 0})
                d["n"] += 1
                d["n_correct"] += int(pred == it["answer"])
    out = {"variant": variant, "seed": seed, "kind": "PREFIX-EXPLORATORY",
           "agg": {lv: {k: {"acc": round(v["n_correct"] / v["n"], 4),
                             "n": v["n"], "n_correct": v["n_correct"]}
                        for k, v in cell.items()} for lv, cell in agg.items()}}
    with open(os.path.join(out_dir, f"prefix_v06_{variant}_seed{seed}.json"),
              "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--variants", default="fixed_099,baseline_full")
    ap.add_argument("--results", default="experiments/results_v06")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bench-seed", type=int, default=7)
    ap.add_argument("--n-per-cell", type=int, default=48)
    args = ap.parse_args()
    from utils import select_device
    device = select_device(args.device)
    items = RD.generate_all(seed=args.bench_seed, n_per_cell=args.n_per_cell,
                            n_L6_per_k=24)
    for v in [x.strip() for x in args.variants.split(",")]:
        for s in [int(x) for x in args.seeds.split(",")]:
            print(f"=== prefix readout: {v} seed {s} ===", flush=True)
            run_variant_seed(v, s, items, device, args.results)
    print("prefix battery complete", flush=True)


if __name__ == "__main__":
    main()
