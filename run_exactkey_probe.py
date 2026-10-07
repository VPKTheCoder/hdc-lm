"""Exact-geometry presence probe (v0.6 Stage-1 B-vs-C discriminator).

Uses the model's EXACT block-0/block-1 bound-vector construction
(LayerNorm + position roll + step code -- all generic model geometry,
replicated per-vector) to build presence keys at the structurally known
position (L1/L2 templates place the queried entity at char 0 and the role
at char 9, identically for every item and candidate).

score(E) = cos(T_prefix, bound_exact(E@0))

If this fails, position/LN/step mismatch is eliminated as the excuse:
the information is not accessible through codebook projections (Case C).
If it succeeds while assignment (L3) fails, retrieval works but relational
assignment does not (Case B -> Stage 2).

No premises/answers/metadata reach the scorer (same hygiene as readouts).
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
from hdc import bind


def exact_bound(model, tok, ch: str, pos: int, layer: int,
                codebook: dict) -> torch.Tensor:
    """Replicate block `layer` bound_hv for char `ch` at absolute position."""
    blk = model.blocks[layer]
    with torch.no_grad():
        x = codebook[ch].unsqueeze(0)  # [1, D] (already x√D scale)
        n = blk.norm1(x)
        # model: roll(norm1(x_t), t) then bind with step (step NOT rolled)
        p = torch.roll(n, shifts=pos, dims=-1)
        b = bind(p, blk.step_code.detach()).squeeze(0)
    return b.detach().cpu().float()


@torch.no_grad()
def prefix_stage(model, tok, item: dict, device, stage: str) -> torch.Tensor:
    pre = " ".join(item["premises"])
    full = build_prompt(item)
    p_len = len(tok.encode(pre))
    ids = tok.encode(full)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, stages = model(x, return_diagnostics=True)
    layer = int(stage.split(".")[0].replace("block", ""))
    _ = layer
    return stages[stage][0, p_len - 1, :].detach().cpu().float()


def run(variant: str, seed: int, items: list[dict], device) -> dict:
    model, tok, _ = BX.load_variant_model(variant, seed, device)
    codebook = {}
    for ch in tok.itos:
        if len(ch) == 1 and ch != "\n":
            try:
                codebook[ch] = BX.content_hv(model, tok, ch)
            except AssertionError:
                pass
    out = {}
    for it in [x for x in items if x["level"] in ("L1_retrieval",
                                                  "L2_binding")]:
        T0 = prefix_stage(model, tok, it, device, "block0.trace")
        T1 = prefix_stage(model, tok, it, device, "block1.trace")
        if it["level"] == "L1_retrieval":
            target_pos, query_kind = 0, "entity"
        else:
            target_pos, query_kind = 9, "role"
        rec = {"id": it["id"], "answer": it["answer"]}
        for layer, T in (("b0", T0), ("b1", T1)):
            scores = {}
            for c in it["candidates"]:
                s = RO.cand_symbol(c)
                if s is None:
                    scores[c] = float(torch.cosine_similarity(
                        T.flatten(), RO.char_key(codebook, c).flatten(),
                        dim=0).item())
                else:
                    key = exact_bound(model, tok, s, target_pos,
                                      int(layer[1]), codebook)
                    scores[c] = float(torch.cosine_similarity(
                        T.flatten(), key.flatten(), dim=0).item())
            pred = min(scores, key=lambda c: (-scores[c], c))
            rec[layer] = {"pred": pred, "correct": pred == it["answer"]}
        out.setdefault(it["level"] + "|" + it["split"], []).append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--variants", default="fixed_099,baseline_full")
    ap.add_argument("--results", default="experiments/results_v06")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    from utils import select_device
    device = select_device(args.device)
    items = RD.generate_all(seed=7, n_per_cell=48, n_L6_per_k=24)
    agg = {}
    for v in [x.strip() for x in args.variants.split(",")]:
        for s in [int(x) for x in args.seeds.split(",")]:
            print(f"=== exactkey: {v} seed {s} ===", flush=True)
            cells = run(v, s, items, device)
            for lv, recs in cells.items():
                for layer in ("b0", "b1"):
                    c = sum(r[layer]["correct"] for r in recs)
                    agg.setdefault(f"{v}|{lv}|{layer}", {})[s] = round(
                        c / len(recs), 4)
    with open(os.path.join(args.results, "exactkey_v06.json"), "w",
              encoding="utf-8") as f:
        json.dump(agg, f, indent=1)
    for k, v in agg.items():
        vals = list(v.values())
        print(k, f"{sum(vals)/len(vals):.3f}", vals, flush=True)


if __name__ == "__main__":
    main()
