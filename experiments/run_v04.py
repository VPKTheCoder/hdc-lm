"""HDC-LM v0.4 memory-horizon diagnostics runner.

Reuses the v0.3 machinery (run_diagnostics helpers, probes, preservation,
interventions, reason_eval scoring) unchanged, applied to each
memory-horizon variant:

  baseline_full   -> experiments/results/full_hdc_baseline_seed{42,43,44}
  fixed_09        -> experiments/results/fixed_decay_09_exp_seed{42,43,44}
  fixed_099       -> experiments/results/fixed_decay_099_exp_seed{42,43,44}
  constrained_long/adaptive_decay/context_path -> experiments/results_v04/...

Batteries per (variant, seed):
  1. v0.3 suite subset for representation restoration (C/E flipped cosines,
     E same-length relation probe, F/G compositional+multihop probes,
     A/B/D probes for completeness, P entity separation).
  2. Distance-retention sweep: order-flip and relation-flip pairs with
     filler gaps of 0/1/2/4/6 sentences; flipped cosine + flip-label probe
     accuracy vs gap at every stage.
  3. Interventions: v0.3 entity-swap + zero cells, plus order-flip donor
     swaps (premise-replacement utilization test).

Outputs (all under experiments/results_v04/diagnostics/; v0.2/v0.3 files
are only READ, never written):
  v04_diagnostics_<variant>_seed<seed>.json, v04_summary.json,
  v04_distance.json, plots/*.png

Usage:
  python experiments/run_v04.py [--variants baseline_full,fixed_09,...]
                                [--seeds 42,43,44] [--device cpu]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import run_diagnostics as RD
import interventions as IV
from reason_eval import build_prompt

STAGES = RD.STAGES

VARIANT_PREFIX = {
    "baseline_full": os.path.join("experiments", "results", "full_hdc_baseline"),
    "fixed_09": os.path.join("experiments", "results", "fixed_decay_09_exp"),
    "fixed_099": os.path.join("experiments", "results", "fixed_decay_099_exp"),
    "constrained_long": os.path.join("experiments", "results_v04", "v04_constrained_long"),
    "adaptive_decay": os.path.join("experiments", "results_v04", "v04_adaptive_decay"),
    "context_path": os.path.join("experiments", "results_v04", "v04_context_path"),
}

FILLER = "Dome waited. "  # 13 chars; neutral, disjoint from flip entities
GAP_REPEATS = [0, 1, 2, 4, 6]


def load_variant(variant: str, seed: int, device):
    from model import build_model_from_config
    from tokenizer import CharTokenizer
    from utils import load_checkpoint
    import yaml
    rdir = f"{VARIANT_PREFIX[variant]}_seed{seed}"
    cfg = yaml.safe_load(open(os.path.join(rdir, "config.yaml"), encoding="utf-8"))
    ckpt = torch.load(os.path.join(rdir, "checkpoint.pt"), map_location="cpu",
                      weights_only=False)
    tok_path = ckpt.get("tokenizer_path") or os.path.join("data", "synthetic",
                                                          "tokenizer.json")
    tok = CharTokenizer.load(tok_path)
    model = build_model_from_config(cfg, tok.vocab_size)
    load_checkpoint(os.path.join(rdir, "checkpoint.pt"), model)
    model.to(device).eval()
    return model, tok, cfg


def learned_horizon(model) -> dict:
    out = {}
    for i, blk in enumerate(model.blocks):
        out[f"block{i}_gamma"] = round(float(blk.gamma.item()), 6)
        if hasattr(blk, "decay_slope"):
            out[f"block{i}_slope"] = round(float(blk.decay_slope.item()), 6)
            out[f"block{i}_gamma_first"] = round(float(blk.gamma_at(0.0).item()), 6)
            out[f"block{i}_gamma_last"] = round(float(blk.gamma_at(1.0).item()), 6)
        if hasattr(blk, "ctx_mix"):
            out[f"block{i}_ctx_w"] = round(float(blk.context_weight.item()), 6)
    return out


@torch.no_grad()
def flipped_cosine_for(model, tok, items_a: list, items_b: list, device) -> dict:
    """Mean flipped-pair cosine per stage for aligned item lists."""
    import torch as _t
    cos = {s: [] for s in STAGES}
    for a, b in zip(items_a, items_b):
        va = RD.stage_vectors(model, tok, build_prompt(a), device)
        vb = RD.stage_vectors(model, tok, build_prompt(b), device)
        for s in STAGES:
            c = float(_t.nn.functional.cosine_similarity(va[s], vb[s], dim=0).item())
            cos[s].append(c)
    return {s: round(sum(v) / len(v), 6) for s, v in cos.items()} | {"n_pairs": len(items_a)}


def flip_probe(model, tok, items_a: list, items_b: list, device) -> dict:
    """Can a stratified centroid probe recover the flip label (0/1)?"""
    vecs = RD.collect_suite(model, tok, items_a + items_b, device)
    labels = ["flip0"] * len(items_a) + ["flip1"] * len(items_b)
    return RD.probe_task(vecs, labels, "flip_probe")


def run_diagnostic_battery(model, tok, diag_items: list[dict], device) -> dict:
    """v0.3 representation cells needed for v0.4, via v0.3 helpers."""
    from collections import defaultdict
    from reason_eval import build_prompt as _bp
    res: dict = {}
    by_suite: dict[str, list[dict]] = {}
    for it in diag_items:
        by_suite.setdefault(it["suite"], []).append(it)

    vecs = RD.collect_suite(model, tok, by_suite["token_identity"], device)
    labs = [it["metadata"]["target"] for it in by_suite["token_identity"]]
    res["A_entity"] = RD.probe_task(vecs, labs, "A_token_identity")

    vecs = RD.collect_suite(model, tok, by_suite["binding"], device)
    bmeta = [it["metadata"] for it in by_suite["binding"]]
    res["B_entity"] = RD.probe_task(
        vecs, [m["target_entity"] for m in bmeta], "B_entity")
    res["B_joint"] = RD.probe_task(
        vecs, [m["target_entity"] + "|" + m["target_role"] for m in bmeta],
        "B_joint")

    orders = by_suite["order"]
    vecs = RD.collect_suite(model, tok, orders, device)
    res["C_answer"] = RD.probe_task(
        vecs, [it["answer"] for it in orders], "C_answer_entity")

    def groups(items):
        g: dict = defaultdict(list)
        for it in items:
            pid = it.get("metadata", {}).get("pair_id")
            if pid:
                g[pid].append(it)
        return g

    pair_orders = [it for it in orders if it["metadata"].get("variant") == "pair"]
    triple_orders = [it for it in orders if it["metadata"].get("variant") == "triple"]
    for key, items in (("C_pair", pair_orders), ("C_triple", triple_orders)):
        ga = groups(items)
        la = [sorted(g, key=lambda it: it["metadata"]["flip"])[0]
              for g in ga.values() if len(g) == 2]
        lb = [sorted(g, key=lambda it: it["metadata"]["flip"])[1]
              for g in ga.values() if len(g) == 2]
        res[f"{key}_flipped_cosine"] = flipped_cosine_for(model, tok, la, lb, device)
        res[f"{key}_flip_probe"] = flip_probe(model, tok, la, lb, device)

    rel = by_suite["relation"]
    gr = groups(rel)
    ra = [sorted(g, key=lambda it: it["metadata"]["flip"])[0]
          for g in gr.values() if len(g) == 2]
    rb = [sorted(g, key=lambda it: it["metadata"]["flip"])[1]
          for g in gr.values() if len(g) == 2]
    res["E_flipped_cosine"] = flipped_cosine_for(model, tok, ra, rb, device)
    res["E_flip_probe"] = flip_probe(model, tok, ra, rb, device)

    _same = [it for pid, g in gr.items() if len(g) == 2
             and len(tok.encode(_bp(g[0]))) == len(tok.encode(_bp(g[1])))
             for it in g]
    if len(_same) >= 4:
        _sv = RD.collect_suite(model, tok, _same, device)
        res["E_relation_samelen"] = RD.probe_task(
            _sv, [it["metadata"]["relation"] for it in _same],
            "E_relation_samelen")
    else:
        res["E_relation_samelen"] = {"task": "E_relation_samelen",
                                    "n": len(_same), "note": "too few"}

    comp = by_suite["compositional"]
    vecs = RD.collect_suite(model, tok, comp, device)
    res["F_final"] = RD.probe_task(
        vecs, [it["metadata"]["final"] for it in comp], "F_final")
    res["F_intermediate"] = RD.probe_task(
        vecs, [it["metadata"]["intermediates"][0] for it in comp],
        "F_intermediate")
    mh = by_suite["multihop"]
    by_depth: dict = {}
    for d in (1, 2, 3, 4):
        sub = [it for it in mh if it["metadata"]["depth"] == d]
        sv = RD.collect_suite(model, tok, sub, device)
        by_depth[str(d)] = {
            "final": RD.probe_task(sv, [it["metadata"]["final"] for it in sub],
                                   f"G_d{d}_final"),
            "hop1": RD.probe_task(sv, [it["metadata"]["hop1"] for it in sub],
                                  f"G_d{d}_hop1"),
            "n": len(sub),
        }
    res["G_by_depth"] = by_depth
    return res


def run_interventions(model, tok, diag_items: list[dict], device) -> dict:
    ctx = 128
    by_suite: dict[str, list[dict]] = {}
    for it in diag_items:
        by_suite.setdefault(it["suite"], []).append(it)
    pairs = [(by_suite["token_identity"][i], by_suite["token_identity"][i + 1])
             for i in range(0, min(12, len(by_suite["token_identity"]) - 1), 2)]
    # order-flip donor pairs: consecutive minimal pairs share pair_id
    from collections import defaultdict
    og: dict = defaultdict(list)
    for it in by_suite["order"]:
        if it["metadata"].get("variant") == "pair":
            og[it["metadata"]["pair_id"]].append(it)
    opairs = [(sorted(g, key=lambda it: it["metadata"]["flip"])[0],
               sorted(g, key=lambda it: it["metadata"]["flip"])[1])
              for g in og.values() if len(g) == 2][:6]
    out: dict = {}
    for stage in ["block0.trace", "block1.trace", "block1.memory_output",
                  "block1.residual", "final_normed"]:
        recs = [IV.run_intervention(model, tok, a, {}, device,
                                    context_length=ctx, donor_item=b,
                                    stage_filter=stage)
                for a, b in pairs]
        out[f"entity_swap@{stage}"] = {
            "switch_rate": round(sum(r["switched"] for r in recs) / len(recs), 4),
            "n": len(recs),
            "mean_abs_nll_delta_answer": round(
                sum(abs(r["nll_delta"][r["answer"]]) for r in recs) / len(recs), 4),
        }
    for stage in ["block1.trace", "block1.memory_output", "block1.residual",
                  "final_normed"]:
        recs = [IV.run_intervention(model, tok, a, {}, device,
                                    context_length=ctx, donor_item=b,
                                    stage_filter=stage)
                for a, b in opairs]
        out[f"orderflip_swap@{stage}"] = {
            "switch_rate": round(sum(r["switched"] for r in recs) / len(recs), 4),
            "n": len(recs),
            "mean_abs_nll_delta_answer": round(
                sum(abs(r["nll_delta"][r["answer"]]) for r in recs) / len(recs), 4),
        }
    for name, iv in [("zero_memory_b1", IV.zero_stage("block1.memory_output")),
                      ("zero_trace_b1", IV.zero_stage("block1.trace")),
                      ("no_recurrence_b0", IV.remove_recurrence(0)),
                      ("no_recurrence_b1", IV.remove_recurrence(1))]:
        recs = [IV.run_intervention(model, tok, a, iv, device,
                                    context_length=ctx)
                for a, _ in pairs]
        out[name] = {
            "switch_rate": round(sum(r["switched"] for r in recs) / len(recs), 4),
            "n": len(recs),
            "mean_abs_nll_delta_answer": round(
                sum(abs(r["nll_delta"][r["answer"]]) for r in recs) / len(recs), 4),
        }
    return out


def gap_items(kind: str, gap_repeats: int, seed: int = 11) -> tuple[list, list, int]:
    """Controlled flip pairs with a filler gap between premise and query.

    Returns (list_a, list_b, gap_chars). Both sides share the identical
    filler and query; only premise order/relation differs.
    """
    import random
    from synthetic_data import ENTITIES
    rng = random.Random(seed)
    filler = FILLER * gap_repeats
    la, lb = [], []
    ents = ENTITIES[:12]
    for i in range(12):
        a, b = rng.sample(ents, 2)
        if kind == "order":
            pa, pb = f"{a} follows {b}.", f"{b} follows {a}."
            query = "Who follows whom?"
            ca = [f" {a}.", f" {b}.", " Aster.", " Brin."]
        else:
            pa, pb = f"{a} is above {b}.", f"{a} is below {b}."
            query = f"Where is {a}?"
            ca = [f" above {b}.", f" below {b}.", f" left of {b}.",
                  f" right of {b}."]
        ans_a = ca[0]
        mk = lambda p, ans: {
            "id": f"gap-{kind}-{gap_repeats}-{i}", "suite": "gap",
            "premises": [p], "query": filler + query if filler else query,
            "candidates": ca, "answer": ans,
            "metadata": {"gap_repeats": gap_repeats,
                         "gap_chars": len(filler)},
        }
        # NOTE: query carries the filler so build_prompt inserts the gap
        # between premise and question words.
        la.append(mk(pa, ca[0]))
        lb.append(mk(pb, ca[1] if kind == "order" else ca[1]))
        lb[-1]["answer"] = ca[1] if kind == "order" else ca[1]
    return la, lb, len(filler)


def run_distance_sweep(model, tok, device) -> dict:
    out: dict = {"order": {}, "relation": {}}
    for kind in ("order", "relation"):
        for gr in GAP_REPEATS:
            la, lb, gap_chars = gap_items(kind, gr)
            cos = flipped_cosine_for(model, tok, la, lb, device)
            pr = flip_probe(model, tok, la, lb, device)
            # token length of a representative prompt (all same length here)
            tlen = len(tok.encode(build_prompt(la[0])))
            out[kind][str(gr)] = {
                "gap_chars": gap_chars, "prompt_tokens": tlen,
                "flipped_cosine": cos,
                "flip_probe_final": pr["by_stage"]["final_normed"]["centroid"],
                "flip_probe_trace_b1": pr["by_stage"]["block1.trace"]["centroid"],
                "flip_probe_all": {s: v["centroid"]
                                   for s, v in pr["by_stage"].items()},
            }
    return out


def run_variant_seed(variant: str, seed: int, diag_items: list[dict],
                     device, out_dir: str) -> dict:
    model, tok, _ = load_variant(variant, seed, device)
    res: dict = {"variant": variant, "seed": seed}
    res["learned_horizon"] = learned_horizon(model)
    res.update(run_diagnostic_battery(model, tok, diag_items, device))
    res["interventions"] = run_interventions(model, tok, diag_items, device)
    res["distance"] = run_distance_sweep(model, tok, device)
    with open(os.path.join(out_dir, f"v04_diagnostics_{variant}_seed{seed}.json"),
              "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANT_PREFIX))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--results", default="experiments/results_v04/diagnostics")
    ap.add_argument("--diag-seed", type=int, default=7)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    from utils import select_device
    import diagnostics_data as DD
    device = select_device(args.device)
    os.makedirs(args.results, exist_ok=True)
    diag_items = DD.generate_all(args.diag_seed)
    variants = [v.strip() for v in args.variants.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    for v in variants:
        for s in seeds:
            print(f"=== v0.4 diagnostics: {v} seed {s} ===", flush=True)
            run_variant_seed(v, s, diag_items, device, args.results)
    print("v0.4 diagnostics complete")


if __name__ == "__main__":
    main()
