"""HDC-LM v0.5 binding-integrity diagnostics runner (Stage 1, diagnostic-only).

Loads the v0.4 long-memory checkpoints (fixed gamma=0.99, seeds 42/43/44)
plus baseline comparisons (learned gamma ~0.64-0.69) and two labeled
controls (untrained_init, synthetic random HVs). No retraining, no
architecture changes, no new parameters.

Batteries (all deterministic):
  1. codebook geometry            (learned token HVs vs random control)
  2. individual binding quality   (48 pair pool; margins; retrieval; unbind)
  3. bundling capacity curves     (bundle size 1..32 x distractor kind)
  4. distance x bundling matrix   (gaps 0/13/26/52/78 chars x sizes 1..16)
  5. swap tests                   (HV cross-binding + prompt-level stages)
  6. stage localization           (prompt flip-cosine bound->trace->mem->final)
  7. interventions                (bound/trace/memory swaps + zeros, n=24)
  8. random-HV control            (matched-norm synthetic codebook)
  9. limited reasoning check      (100-item subset, all 6 checkpoints)

Outputs under experiments/results_v05/:
  binding_v05_<variant>_seed<seed>.json, v05_summary.json, plots/*.png

Usage:
  python run_binding_diagnostics.py [--seeds 42,43,44] [--device cpu]
      [--trials 16] [--results experiments/results_v05]
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import binding_data as BD
import binding_diagnostics as BX
from binding_diagnostics import STAGES_V05

N_DISTRACTORS = 8
REASON_SEED = 7
REASON_N_PER_TASK = 20


# ---------------------------------------------------------------------------
# small local helpers
# ---------------------------------------------------------------------------

def _codebook_dict(model, tok, symbols: list[str]) -> dict[str, torch.Tensor]:
    return {c: BX.content_hv(model, tok, c) for c in symbols}


def _pair_vecs(pairs: list[tuple[str, str]], cb: dict[str, torch.Tensor],
               step: torch.Tensor | None, mode: str,
               positions: dict[tuple[str, str], int] | None = None
               ) -> dict[tuple[str, str], torch.Tensor]:
    out = {}
    for p in pairs:
        pos = positions.get(p, 0) if positions else 0
        out[p] = BX.pair_hv(p, cb, step, mode, position=pos)
    return out


def _key_vecs(symbols: list[str], cb: dict[str, torch.Tensor],
              step: torch.Tensor | None, mode: str) -> dict[str, torch.Tensor]:
    if mode == "content" or step is None:
        return {s: cb[s] for s in symbols}
    return {s: BX.bind_hv(cb[s], step) for s in symbols}


# ---------------------------------------------------------------------------
# battery 1: codebook geometry
# ---------------------------------------------------------------------------

def battery_codebook(model, tok) -> dict:
    H = BX.codebook_matrix(model, tok)
    geo = BX.codebook_geometry(H)
    syms = BD.ENTITIES + BD.ROLES
    idx = [tok.encode(c)[0] for c in syms]
    geo_sym = BX.codebook_geometry(H[idx])
    geo["symbol_subset"] = geo_sym
    # step-code stats (both layers; primary = block 0)
    for layer in (0, 1):
        s = BX.step_code_of(model, layer)
        geo[f"step_code_b{layer}"] = {
            "norm": round(float(s.norm().item()), 4),
            "mean_abs": round(float(s.abs().mean().item()), 4),
            "min_abs": round(float(s.abs().min().item()), 6),
            "frac_below_1e3": round(float((s.abs() < 1e-3).float().mean().item()), 4),
        }
    geo["gamma_b0"] = round(BX.gamma_of(model, 0), 6)
    geo["gamma_b1"] = round(BX.gamma_of(model, 1), 6)
    return geo


# ---------------------------------------------------------------------------
# battery 2: individual binding quality (pre-bundling)
# ---------------------------------------------------------------------------

def battery_binding_quality(cb, step, dim: float, modes: list[str]) -> dict:
    import itertools
    pool = BD.all_pairs()
    out = {}
    for mode in modes:
        pv = _pair_vecs(pool, cb, step, mode)
        vecs = torch.stack([pv[p] for p in pool])
        Vn = vecs / (vecs.norm(dim=1, keepdim=True) + 1e-8)
        S = (Vn @ Vn.T)
        iu = torch.triu_indices(len(pool), len(pool), offset=1)
        off = S[iu[0], iu[1]]
        # relation-conditioned margins
        same_ent, same_role, both_diff, swapped = [], [], [], []
        for a, b in itertools.combinations(pool, 2):
            c = BX.cos(pv[a], pv[b])
            shared_e, shared_r = (a[0] == b[0]), (a[1] == b[1])
            if shared_e and not shared_r:
                same_ent.append(c)
            elif shared_r and not shared_e:
                same_role.append(c)
            elif not shared_e and not shared_r:
                both_diff.append(c)
            if a[0] == b[1] or a[1] == b[0]:
                pass
        # cross-binding: cos(AX+BY bundle, AY+BX bundle) single-pair level:
        # cos(AX, AY), cos(AX, BX), cos(AX, BY) as competing-similarity stats
        ax_ay, ax_bx, ax_by = [], [], []
        rng = random.Random(0)
        for _ in range(64):
            e1, e2 = rng.sample(BD.ENTITIES, 2)
            r1, r2 = rng.sample(BD.ROLES, 2)
            ax_ay.append(BX.cos(pv[(e1, r1)], pv[(e1, r2)]))
            ax_bx.append(BX.cos(pv[(e1, r1)], pv[(e2, r1)]))
            ax_by.append(BX.cos(pv[(e1, r1)], pv[(e2, r2)]))
        # retrieval: each pair vs the other 47
        top1, margins = 0, []
        labels = [BD.pair_label(p) for p in pool]
        for p in pool:
            cand = [(BD.pair_label(q), pv[q]) for q in pool]
            ranked, _ = BX.retrieve(pv[p], cand, k=len(cand))
            top1 += int(ranked[0] == BD.pair_label(p))
            rest = [pv[q] for q in pool if q != p]
            margins.append(BX.margin_correct_vs_best_distractor(pv[p], pv[p], rest))
        # unbinding roundtrip (single pair, no bundling): divide by the RAW
        # constituent, retrieve against the step-keyed pool (native readout)
        ent_rec, role_rec, guarded = [], [], []
        ek = _key_vecs(BD.ENTITIES, cb, step, mode)
        rk = _key_vecs(BD.ROLES, cb, step, mode)
        for p in pool:
            e, r = p
            rec_e, ie = BX.unbind_hv(pv[p], cb[r])
            rec_r, ir = BX.unbind_hv(pv[p], cb[e])
            re, _ = BX.retrieve(rec_e, [(s, ek[s]) for s in BD.ENTITIES],
                                k=len(BD.ENTITIES))
            rr, _ = BX.retrieve(rec_r, [(s, rk[s]) for s in BD.ROLES],
                                k=len(BD.ROLES))
            ent_rec.append(re[0] == e)
            role_rec.append(rr[0] == r)
            guarded.append((ie["guarded_fraction"], ir["guarded_fraction"]))
        out[mode] = {
            "n_pairs": len(pool),
            "pair_cos": BX.summarize([round(float(v), 4) for v in off.tolist()]),
            "same_entity_diff_role_cos": BX.summarize([round(v, 4) for v in same_ent]),
            "same_role_diff_entity_cos": BX.summarize([round(v, 4) for v in same_role]),
            "both_diff_cos": BX.summarize([round(v, 4) for v in both_diff]),
            "AX_vs_AY_cos": BX.summarize([round(v, 4) for v in ax_ay]),
            "AX_vs_BX_cos": BX.summarize([round(v, 4) for v in ax_bx]),
            "AX_vs_BY_cos": BX.summarize([round(v, 4) for v in ax_by]),
            "self_retrieval_top1": round(top1 / len(pool), 4),
            "self_margin": BX.summarize([round(v, 4) for v in margins]),
            "unbind_entity_top1": round(sum(ent_rec) / len(ent_rec), 4),
            "unbind_role_top1": round(sum(role_rec) / len(role_rec), 4),
            "guarded_fraction_mean": round(
                sum(g[0] + g[1] for g in guarded) / (2 * len(guarded)), 6),
        }
    return out


# ---------------------------------------------------------------------------
# battery 3: bundling capacity curves
# ---------------------------------------------------------------------------

def run_capacity(cb, step, gamma: float, dim: int, modes: list[str],
                 n_per_size: int, rng_seed: int) -> dict:
    rng = random.Random(rng_seed)
    trials = BD.gen_bundle_trials(rng, n_per_size)
    pool = BD.all_pairs()
    out = {}
    for mode in modes:
        out[mode] = {}
        # precompute position-0 pair vectors for the whole pool
        pv0 = _pair_vecs(pool, cb, step, mode)
        ek = _key_vecs(BD.ENTITIES, cb, step, mode)
        rk = _key_vecs(BD.ROLES, cb, step, mode)
        raw_ent = {s: cb[s] for s in BD.ENTITIES}
        raw_role = {s: cb[s] for s in BD.ROLES}
        for size in BD.BUNDLE_SIZES:
            out[mode][str(size)] = {}
            for kind in BD.DISTRACTOR_KINDS:
                cell = [t for t in trials
                        if t["bundle_size"] == size and t["distractor_kind"] == kind]
                acc, marg, cos_t, ent_r, role_r = [], [], [], [], []
                for t in cell:
                    members = [tuple(m) for m in t["members"]]
                    target = tuple(t["target"])
                    distract = [tuple(d) for d in t["distractors"]]
                    # target at position 0 (roll 0); members 1..n-1 rolled
                    pos = {m: i for i, m in enumerate(members)}
                    pv = dict(pv0)
                    for m in members[1:]:
                        pv[m] = BX.pair_hv(m, cb, step, mode,
                                           position=pos[m])
                    rec = BX.capacity_trial(members, target, distract, pv,
                                            gamma, dim)
                    acc.append(float(rec["top1"]))
                    marg.append(rec["margin"])
                    cos_t.append(rec["cos_target"])
                    bundle_q = BX.trace_normalize(
                        BX.bundle_decay([pv[m] for m in members], gamma), dim)
                    urr = BX.unbind_recovery(bundle_q, target, raw_ent,
                                             raw_role, ek, rk,
                                             rec["ent_pool"], rec["role_pool"])
                    ent_r.append(float(urr["entity_top1"]))
                    role_r.append(float(urr["role_top1"]))
                out[mode][str(size)][kind] = {
                    "retrieval_top1": round(sum(acc) / len(acc), 4),
                    "margin": BX.summarize([round(v, 4) for v in marg]),
                    "cos_target": BX.summarize([round(v, 4) for v in cos_t]),
                    "unbind_entity_top1": round(sum(ent_r) / len(ent_r), 4),
                    "unbind_role_top1": round(sum(role_r) / len(role_r), 4),
                    "n": len(cell),
                }
    return out


# ---------------------------------------------------------------------------
# battery 4: distance x bundling matrix (filler-driven interference)
# ---------------------------------------------------------------------------

def run_distance_matrix(model, tok, cb, step, gamma: float, dim: int,
                        device, mode: str, n_trials: int,
                        rng_seed: int) -> dict:
    filler_chars = list(BD.FILLER)
    for c in set(filler_chars):
        assert len(tok.encode(c)) == 1, f"filler char {c!r} not single-token"
    filler_raw = [BX.content_hv(model, tok, c) for c in filler_chars]
    # Fillers pass through the SAME binding as members (absolute positions
    # n..n+F-1): bind(roll(content, pos), step). Bundling raw content HVs
    # (norm ~11) against pair HVs (norm ~1.6) would let filler energy
    # dominate 50x -- a construction artifact, not model behavior (the
    # model bundles only bound_hv, whose norms are uniform via LayerNorm).
    # This was caught by cross-checking against the prompt-level gaps.
    _ = device
    rng = random.Random(rng_seed)
    pool = BD.all_pairs()
    sizes = [1, 2, 4, 8, 16]
    gaps = BD.GAP_CHARS
    out = {}
    for size in sizes:
        out[str(size)] = {}
        for gap in gaps:
            n_fill = gap // len(BD.FILLER) * len(filler_chars)
            acc, marg = [], []
            for _ in range(n_trials):
                members = [tuple(m) for m in rng.sample(pool, size)]
                target = members[0]
                distract = [tuple(d) for d in rng.sample(
                    [p for p in pool if p not in members], N_DISTRACTORS)]
                pos = {m: i for i, m in enumerate(members)}
                pv = {p: BX.pair_hv(p, cb, step, mode,
                                    position=pos.get(p, 0)) for p in pool}
                seq = [pv[m] for m in members]
                for i in range(n_fill):
                    fc = filler_raw[i % len(filler_raw)]
                    if mode == "content":
                        seq.append(fc)
                    else:
                        seq.append(BX.bind_hv(BX.roll_by(fc, size + i), step))
                trace = BX.trace_normalize(BX.bundle_decay(seq, gamma), dim)
                cand = [(BD.pair_label(target), pv[target])]
                for d in distract:
                    cand.append((BD.pair_label(d), pv[d]))
                ranked, _ = BX.retrieve(trace, cand, k=len(cand))
                acc.append(float(ranked[0] == BD.pair_label(target)))
                marg.append(BX.margin_correct_vs_best_distractor(
                    trace, pv[target], [pv[d] for d in distract]))
            out[str(size)][str(gap)] = {
                "retrieval_top1": round(sum(acc) / len(acc), 4),
                "margin": BX.summarize([round(v, 4) for v in marg]),
                "n": n_trials,
            }
    _ = device
    return out


# ---------------------------------------------------------------------------
# battery 5+6: prompt-level swaps + stage localization
# ---------------------------------------------------------------------------

def run_prompt_swaps(model, tok, device, n_swaps: int,
                     rng_seed: int) -> dict:
    from reason_eval import build_prompt
    rng = random.Random(rng_seed)
    swaps = BD.gen_swap_configs(rng, n_swaps)
    cos_by_stage: dict[str, list] = {s: [] for s in STAGES_V05}
    # flip-label probe data per stage (secondary linear evidence)
    Xa: dict[str, list] = {s: [] for s in STAGES_V05}
    Xb: dict[str, list] = {s: [] for s in STAGES_V05}
    for sw in swaps:
        ia, ib = BD.swap_prompt_items(sw)
        va = BX.prompt_stage_vectors(model, tok, build_prompt(ia), device)
        vb = BX.prompt_stage_vectors(model, tok, build_prompt(ib), device)
        for s in STAGES_V05:
            cos_by_stage[s].append(round(BX.cos(va[s], vb[s]), 6))
            Xa[s].append(va[s])
            Xb[s].append(vb[s])
    probe = {}
    for s in STAGES_V05:
        Xtr = torch.stack(Xa[s][0::2] + Xb[s][0::2])
        ytr = (["a"] * len(Xa[s][0::2])) + (["b"] * len(Xb[s][0::2]))
        Xte = torch.stack(Xa[s][1::2] + Xb[s][1::2])
        yte = (["a"] * len(Xa[s][1::2])) + (["b"] * len(Xb[s][1::2]))
        probe[s] = BX.linear_probe_centroid_accuracy(Xtr, ytr, Xte, yte)
    return {"n_swaps": n_swaps,
            "flip_cosine": {s: BX.summarize(v) for s, v in cos_by_stage.items()},
            "flip_probe_LINEAR_SECONDARY": probe}


def run_prompt_gaps(model, tok, device, n_samples: int,
                    rng_seed: int) -> dict:
    from reason_eval import build_prompt
    rng = random.Random(rng_seed)
    out = {}
    for gap in BD.GAP_CHARS:
        cos_by_stage: dict[str, list] = {s: [] for s in STAGES_V05}
        for _ in range(n_samples):
            e1, e2 = rng.sample(BD.ENTITIES, 2)
            filler = BD.FILLER * (gap // len(BD.FILLER))
            q = f"{filler}Who is the X?" if filler else "Who is the X?"
            pa = f"{e1} is the X. {e2} is the Y. {q}"
            pb = f"{e1} is the Y. {e2} is the X. {q}"
            va = BX.prompt_stage_vectors(model, tok, pa, device)
            vb = BX.prompt_stage_vectors(model, tok, pb, device)
            for s in STAGES_V05:
                cos_by_stage[s].append(round(BX.cos(va[s], vb[s]), 6))
        out[str(gap)] = {s: BX.summarize(v)
                         for s, v in cos_by_stage.items()}
    return {"n_samples": n_samples, "gap_flip_cosine": out}


# ---------------------------------------------------------------------------
# battery 7: interventions (causal stage localization, larger n)
# ---------------------------------------------------------------------------

def run_intervention_battery(model, tok, device, n_pairs: int,
                             rng_seed: int) -> dict:
    import interventions as IV
    from reason_eval import build_prompt  # noqa: F401 (schema parity)
    rng = random.Random(rng_seed)
    swaps = BD.gen_swap_configs(rng, n_pairs)
    pairs = []
    for sw in swaps:
        ia, ib = BD.swap_prompt_items(sw)
        pairs.append((ia, ib))
    ctx = 128
    out = {}
    # NOTE: only stages that forward_staged actually applies as overrides
    # are causally meaningful: token_hv, *.position_hv, *.bound_hv, *.trace,
    # *.memory_output. Keys *.trace_norm, *.memory_input, *.residual,
    # final_normed are recorded but never re-injected (verified in
    # model.py HDCBlock.forward_staged), so swaps there are silent no-ops
    # and are excluded (this also qualifies the v0.3/v0.4 residual/final
    # nulls, which used non-applied keys).
    donor_stages = ["token_hv",
                    "block0.position_hv", "block0.bound_hv", "block0.trace",
                    "block0.memory_output",
                    "block1.position_hv", "block1.bound_hv", "block1.trace",
                    "block1.memory_output"]
    for stage in donor_stages:
        recs = [IV.run_intervention(model, tok, a, {}, device,
                                    context_length=ctx, donor_item=b,
                                    stage_filter=stage)
                for a, b in pairs]
        out[f"swap@{stage}"] = {
            "switch_rate": round(sum(r["switched"] for r in recs) / len(recs), 4),
            "n": len(recs),
            "mean_abs_nll_delta_answer": round(
                sum(abs(r["nll_delta"][r["answer"]]) for r in recs) / len(recs), 4),
        }
    for name, iv in [("zero_trace_b0", IV.zero_stage("block0.trace")),
                     ("zero_trace_b1", IV.zero_stage("block1.trace")),
                     ("zero_memory_b0", IV.zero_stage("block0.memory_output")),
                     ("zero_memory_b1", IV.zero_stage("block1.memory_output")),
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


# ---------------------------------------------------------------------------
# battery 8: synthetic random-HV control (matched norms)
# ---------------------------------------------------------------------------

def run_random_control(dim: int, learned_norm_mean: float,
                       learned_step_norm: float,
                       gamma: float, n_per_size: int,
                       rng_seed: int) -> dict:
    g = torch.Generator().manual_seed(rng_seed)
    syms = BD.ENTITIES + BD.ROLES
    H = torch.randn(len(syms), dim, generator=g)
    H = H / (H.norm(dim=1, keepdim=True) + 1e-8) * learned_norm_mean
    cb = {s: H[i] for i, s in enumerate(syms)}
    step = torch.randn(dim, generator=g)
    step = step / (step.norm() + 1e-8) * learned_step_norm
    geo = BX.codebook_geometry(torch.randn(55, dim, generator=g)
                               / 1.0 * (learned_norm_mean / 1.0))
    cap = run_capacity(cb, step, gamma, dim, ["content", "stepbound"],
                       n_per_size, rng_seed + 1)
    bq = battery_binding_quality(cb, step, dim, ["content", "stepbound"])
    return {"codebook_geometry": geo, "capacity": cap,
            "binding_quality": bq, "kind": "synthetic-random-matched-norm"}


# ---------------------------------------------------------------------------
# battery 9: limited reasoning check (100-item subset)
# ---------------------------------------------------------------------------

def run_reasoning_check(model, tok, device) -> dict:
    from reason_eval import evaluate_reasoning
    items = json.load(open("data/synthetic/eval.json", encoding="utf-8"))
    by_task: dict[str, list] = {}
    for it in items:
        by_task.setdefault(it["task"], []).append(it)
    rng = random.Random(REASON_SEED)
    sample = []
    for task in sorted(by_task):
        sample.extend(rng.sample(by_task[task],
                                 min(REASON_N_PER_TASK, len(by_task[task]))))
    res = evaluate_reasoning(model, tok, sample, device,
                             context_length=128)
    return {"n": len(sample), "metrics": res["metrics"]}


# ---------------------------------------------------------------------------
# per-(variant, seed) driver
# ---------------------------------------------------------------------------

MODES = ["content", "stepbound", "pos_stepbound"]


def run_variant_seed(variant: str, seed: int, device, out_dir: str,
                     n_capacity_trials: int, n_swaps: int,
                     quick: bool = False) -> dict:
    model, tok, cfg = BX.load_variant_model(variant, seed, device)
    dim = model.config["dimension"]
    cb = _codebook_dict(model, tok, BD.ENTITIES + BD.ROLES)
    step_b0 = BX.step_code_of(model, 0)
    gamma = BX.gamma_of(model, 0)
    res: dict = {"variant": variant, "seed": seed, "gamma_b0": gamma,
                 "dim": dim}
    print(f"[{variant} seed{seed}] codebook...", flush=True)
    res["codebook"] = battery_codebook(model, tok)
    print(f"[{variant} seed{seed}] binding quality...", flush=True)
    res["binding_quality"] = battery_binding_quality(cb, step_b0, dim, MODES)
    print(f"[{variant} seed{seed}] capacity (gamma={gamma})...", flush=True)
    res["capacity"] = run_capacity(cb, step_b0, gamma, dim, MODES,
                                   n_capacity_trials, 1000 + seed)
    print(f"[{variant} seed{seed}] distance matrix...", flush=True)
    res["distance"] = run_distance_matrix(
        model, tok, cb, step_b0, gamma, dim, device, "pos_stepbound",
        12 if quick else 24, 2000 + seed)
    res["distance_content"] = run_distance_matrix(
        model, tok, cb, step_b0, gamma, dim, device, "content",
        8 if quick else 12, 3000 + seed)
    print(f"[{variant} seed{seed}] prompt swaps...", flush=True)
    res["swaps"] = run_prompt_swaps(model, tok, device, n_swaps, 4000 + seed)
    res["gaps"] = run_prompt_gaps(model, tok, device,
                                  4 if quick else 8, 5000 + seed)
    print(f"[{variant} seed{seed}] interventions...", flush=True)
    res["interventions"] = run_intervention_battery(
        model, tok, device, 12 if quick else 24, 6000 + seed)
    print(f"[{variant} seed{seed}] reasoning check...", flush=True)
    res["reasoning"] = run_reasoning_check(model, tok, device)
    with open(os.path.join(out_dir, f"binding_v05_{variant}_seed{seed}.json"),
              "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--variants", default="fixed_099,baseline_full")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--trials", type=int, default=16)
    ap.add_argument("--swaps", type=int, default=24)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--results", default="experiments/results_v05")
    args = ap.parse_args()
    from utils import select_device
    device = select_device(args.device)
    os.makedirs(args.results, exist_ok=True)
    os.makedirs(os.path.join(args.results, "plots"), exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    variants = [v.strip() for v in args.variants.split(",")]
    all_res = []
    for v in variants:
        for s in seeds:
            all_res.append(run_variant_seed(v, s, device, args.results,
                                            args.trials, args.swaps,
                                            quick=args.quick))
    # random-HV control (matched to fixed_099/seed42 norms)
    ref = next(r for r in all_res if r["variant"] == "fixed_099")
    print("[random-control]...", flush=True)
    rand = run_random_control(
        ref["dim"], ref["codebook"]["norm_mean"],
        ref["codebook"]["step_code_b0"]["norm"],
        0.99, args.trials, 999)
    # untrained-init control
    print("[untrained_init]...", flush=True)
    from tokenizer import CharTokenizer
    utok = CharTokenizer.load("data/synthetic/tokenizer.json")
    umodel = BX.fresh_untrained_model(device, dim=ref["dim"],
                                      vocab=utok.vocab_size, seed=0)
    ucb = _codebook_dict(umodel, utok, BD.ENTITIES + BD.ROLES)
    ustep = BX.step_code_of(umodel, 0)
    untrained = {
        "kind": "untrained_init_gamma099",
        "codebook": battery_codebook(umodel, utok),
        "binding_quality": battery_binding_quality(ucb, ustep, ref["dim"],
                                                   ["content", "stepbound"]),
        "capacity": run_capacity(ucb, ustep, 0.99, ref["dim"],
                                 ["content", "stepbound"], args.trials, 777),
    }
    summary = {"seeds": seeds, "variants": variants,
               "per_seed": {(r["variant"], r["seed"]): True for r in all_res},
               "random_control": rand, "untrained": untrained}
    with open(os.path.join(args.results, "v05_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump({"random_control": rand, "untrained": untrained,
                   "index": [f"binding_v05_{r['variant']}_seed{r['seed']}.json"
                             for r in all_res]}, f, indent=1)
    print("v0.5 diagnostics complete", flush=True)


if __name__ == "__main__":
    main()
