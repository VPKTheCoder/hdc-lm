"""Aggregate v0.4 diagnostics into summary tables + plots (read-only over v0.2/v0.3)."""

import json
import os
import statistics as st

VARIANTS = ["baseline_full", "fixed_09", "fixed_099", "constrained_long",
            "adaptive_decay", "context_path"]
SEEDS = [42, 43, 44]
D = "experiments/results_v04/diagnostics"
STAGES = ["token_hv", "block0.position_hv", "block0.bound_hv", "block0.trace",
          "block1.trace", "block1.memory_output", "block1.residual", "final_normed"]
SHORT = ["tok", "b0.pos", "b0.bnd", "b0.tr", "b1.tr", "b1.mem", "b1.res", "final"]


def load(v, s):
    return json.load(open(os.path.join(D, f"v04_diagnostics_{v}_seed{s}.json")))


def ms(vals):
    vals = [x for x in vals if x is not None]
    if not vals:
        return "n/a"
    return f"{sum(vals)/len(vals):.4f}±{st.pstdev(vals):.4f}" if len(vals) > 1 else f"{vals[0]:.4f}"


def per_seed(vals):
    return "[" + ",".join(f"{x:.4f}" if x is not None else "na" for x in vals) + "]"


data = {v: {s: load(v, s) for s in SEEDS} for v in VARIANTS}

print("=== learned horizon ===")
for v in VARIANTS:
    for k in data[v][42]["learned_horizon"]:
        print(f"{v:16s} {k:18s} {ms([data[v][s]['learned_horizon'][k] for s in SEEDS])} {per_seed([data[v][s]['learned_horizon'][k] for s in SEEDS])}")

print("\n=== flipped cosine @ final_normed (order pair / order triple / relation) ===")
for key in ("C_pair_flipped_cosine", "C_triple_flipped_cosine", "E_flipped_cosine"):
    for v in VARIANTS:
        print(f"{key:22s} {v:16s} {ms([data[v][s][key]['final_normed'] for s in SEEDS])} {per_seed([data[v][s][key]['final_normed'] for s in SEEDS])}")

print("\n=== flipped cosine @ block1.trace ===")
for key in ("C_pair_flipped_cosine", "E_flipped_cosine"):
    for v in VARIANTS:
        print(f"{key:22s} {v:16s} {ms([data[v][s][key]['block1.trace'] for s in SEEDS])}")

print("\n=== flip-label probe (centroid) @ final ===")
for key in ("C_pair_flip_probe", "C_triple_flip_probe", "E_flip_probe"):
    for v in VARIANTS:
        print(f"{key:20s} {v:16s} {ms([data[v][s][key]['by_stage']['final_normed']['centroid'] for s in SEEDS])} {per_seed([data[v][s][key]['by_stage']['final_normed']['centroid'] for s in SEEDS])}")

print("\n=== E_relation_samelen centroid @ final ===")
for v in VARIANTS:
    print(f"{v:16s} {ms([data[v][s]['E_relation_samelen']['by_stage']['final_normed']['centroid'] for s in SEEDS])} {per_seed([data[v][s]['E_relation_samelen']['by_stage']['final_normed']['centroid'] for s in SEEDS])}")

print("\n=== F/G centroid @ final (final / intermediate / hop1) ===")
for key, sub in (("F_final", None), ("F_intermediate", None)):
    for v in VARIANTS:
        print(f"{key:16s} {v:16s} {ms([data[v][s][key]['by_stage']['final_normed']['centroid'] for s in SEEDS])} {per_seed([data[v][s][key]['by_stage']['final_normed']['centroid'] for s in SEEDS])}")
for dd in ("1", "2", "3", "4"):
    for part in ("final", "hop1"):
        for v in VARIANTS:
            print(f"G_d{dd}_{part:5s} {v:16s} {ms([data[v][s]['G_by_depth'][dd][part]['by_stage']['final_normed']['centroid'] for s in SEEDS])} {per_seed([data[v][s]['G_by_depth'][dd][part]['by_stage']['final_normed']['centroid'] for s in SEEDS])}")

print("\n=== A/B/D centroid @ final ===")
for key in ("A_entity", "B_entity", "B_joint", "C_answer"):
    for v in VARIANTS:
        print(f"{key:12s} {v:16s} {ms([data[v][s][key]['by_stage']['final_normed']['centroid'] for s in SEEDS])}")

print("\n=== distance sweep: order flipped cosine @ final vs gap ===")
gaps = ["0", "1", "2", "4", "6"]
for v in VARIANTS:
    row = " ".join(f"{data[v][s]['distance']['order'][g]['flipped_cosine']['final_normed']:.4f}" for s in [42] for g in gaps)
    gc = [data[v][42]['distance']['order'][g]['gap_chars'] for g in gaps]
    print(f"{v:16s} seed42 gaps{gc}: {row}")
print("--- mean over seeds ---")
for v in VARIANTS:
    row = " ".join(ms([data[v][s]['distance']['order'][g]['flipped_cosine']['final_normed'] for s in SEEDS]) for g in gaps)
    print(f"{v:16s}: {row}")
print("\n=== distance sweep: order flip-probe @ final vs gap (mean over seeds) ===")
for v in VARIANTS:
    row = " ".join(ms([data[v][s]['distance']['order'][g]['flip_probe_final'] for s in SEEDS]) for g in gaps)
    print(f"{v:16s}: {row}")
print("\n=== distance sweep: relation flipped cosine @ final vs gap (mean) ===")
for v in VARIANTS:
    row = " ".join(ms([data[v][s]['distance']['relation'][g]['flipped_cosine']['final_normed'] for s in SEEDS]) for g in gaps)
    print(f"{v:16s}: {row}")
print("\n=== distance sweep: relation flip-probe @ final vs gap (mean) ===")
for v in VARIANTS:
    row = " ".join(ms([data[v][s]['distance']['relation'][g]['flip_probe_final'] for s in SEEDS]) for g in gaps)
    print(f"{v:16s}: {row}")
print("\n=== distance sweep: order cosine @ block1.trace vs gap (mean) ===")
for v in VARIANTS:
    row = " ".join(ms([data[v][s]['distance']['order'][g]['flipped_cosine']['block1.trace'] for s in SEEDS]) for g in gaps)
    print(f"{v:16s}: {row}")

print("\n=== interventions switch_rate (mean over seeds) ===")
ivkeys = sorted(data["baseline_full"][42]["interventions"])
for k in ivkeys:
    row = " | ".join(f"{v[:9]:9s}:{ms([data[v][s]['interventions'][k]['switch_rate'] for s in SEEDS])}" for v in VARIANTS)
    print(f"{k:32s} {row}")

with open(os.path.join(D, "v04_summary.json"), "w") as f:
    json.dump({v: {str(s): data[v][s] for s in SEEDS} for v in VARIANTS}, f)
print("\nwrote v04_summary.json (mirror of per-seed files)")
