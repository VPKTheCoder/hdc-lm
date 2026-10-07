"""v0.4 plots: retention vs distance, separability by stage, probe vs distance,
multihop retention, intervention sensitivity. Baseline + variants same axes."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "experiments/results_v04/diagnostics"
P = os.path.join(D, "plots")
os.makedirs(P, exist_ok=True)

VARIANTS = ["baseline_full", "fixed_09", "fixed_099", "constrained_long",
            "adaptive_decay", "context_path"]
SEEDS = [42, 43, 44]
STAGES = ["token_hv", "block0.position_hv", "block0.bound_hv", "block0.trace",
          "block1.trace", "block1.memory_output", "block1.residual", "final_normed"]
SHORT = ["tok", "b0.pos", "b0.bnd", "b0.tr", "b1.tr", "b1.mem", "b1.res", "final"]
GAPS = ["0", "1", "2", "4", "6"]
COLORS = {"baseline_full": "black", "fixed_09": "tab:blue",
          "fixed_099": "tab:red", "constrained_long": "tab:orange",
          "adaptive_decay": "tab:green", "context_path": "tab:purple"}

data = {v: {s: json.load(open(os.path.join(D, f"v04_diagnostics_{v}_seed{s}.json")))
            for s in SEEDS} for v in VARIANTS}


def mean_sd(vals):
    import statistics as st
    m = sum(vals) / len(vals)
    return m, st.pstdev(vals) if len(vals) > 1 else 0.0


# 1. retention vs distance: flipped cosine @ final, order + relation
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, kind, title in zip(axes, ("order", "relation"),
                           ("order flips", "relation flips (above/below)")):
    for v in VARIANTS:
        xs = [data[v][42]["distance"][kind][g]["gap_chars"] for g in GAPS]
        ms, sds = [], []
        for g in GAPS:
            m, sd = mean_sd([data[v][s]["distance"][kind][g]["flipped_cosine"]["final_normed"]
                             for s in SEEDS])
            ms.append(1.0 - m)
            sds.append(sd)
        ax.errorbar(xs, ms, yerr=sds, marker="o", label=v, color=COLORS[v], capsize=2)
    ax.set(title=f"separation (1 - cosine) @ final vs gap: {title}",
           xlabel="filler gap (chars)", ylabel="1 - cosine")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(P, "v04_retention_vs_distance.png"), dpi=120)
plt.close(fig)

# 2. separability by stage: order-pair flipped cosine (as distance) per stage
fig, ax = plt.subplots(figsize=(10, 4))
for v in VARIANTS:
    ms, sds = [], []
    for stg in STAGES:
        m, sd = mean_sd([data[v][s]["C_pair_flipped_cosine"][stg] for s in SEEDS])
        ms.append(1.0 - m)
        sds.append(sd)
    ax.errorbar(range(len(STAGES)), ms, yerr=sds, marker="o", label=v,
                color=COLORS[v], capsize=2)
ax.set_xticks(range(len(STAGES)), SHORT, rotation=20, fontsize=8)
ax.set(title="order-pair separation (1 - cosine) by stage (mean±SD)",
       ylabel="1 - cosine")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(P, "v04_separability_by_stage.png"), dpi=120)
plt.close(fig)

# 3. probe accuracy vs distance: flip probe @ final, order + relation
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, kind, title in zip(axes, ("order", "relation"),
                           ("order flips", "relation flips")):
    for v in VARIANTS:
        xs = [data[v][42]["distance"][kind][g]["gap_chars"] for g in GAPS]
        ms, sds = [], []
        for g in GAPS:
            m, sd = mean_sd([data[v][s]["distance"][kind][g]["flip_probe_final"]
                             for s in SEEDS])
            ms.append(m)
            sds.append(sd)
        ax.errorbar(xs, ms, yerr=sds, marker="o", label=v, color=COLORS[v], capsize=2)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set(title=f"flip-probe acc @ final vs gap: {title}",
           xlabel="filler gap (chars)", ylabel="accuracy (chance 0.5)")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(P, "v04_probe_vs_distance.png"), dpi=120)
plt.close(fig)

# 4. multihop intermediate retention: F + G-hop1 finals by variant
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
cells = [("F_final", "F_intermediate")]
ax = axes[0]
xs = range(len(VARIANTS))
for j, (lab, key) in enumerate((("2-hop final", "F_final"),
                                ("2-hop intermediate", "F_intermediate"))):
    ms = [mean_sd([data[v][s][key]["by_stage"]["final_normed"]["centroid"]
                   for s in SEEDS])[0] for v in VARIANTS]
    sds = [mean_sd([data[v][s][key]["by_stage"]["final_normed"]["centroid"]
                    for s in SEEDS])[1] for v in VARIANTS]
    ax.bar([x + j * 0.4 for x in xs], ms, yerr=sds, width=0.4, label=lab, capsize=2)
ax.set_xticks([x + 0.2 for x in xs], [v.replace("_", "\n") for v in VARIANTS], fontsize=7)
ax.set(title="compositional probe acc @ final", ylabel="accuracy")
ax.legend(fontsize=8)
ax = axes[1]
for j, dd in enumerate(("1", "2", "3", "4")):
    ms = [mean_sd([data[v][s]["G_by_depth"][dd]["hop1"]["by_stage"]["final_normed"]["centroid"]
                   for s in SEEDS])[0] for v in VARIANTS]
    ax.plot(VARIANTS, ms, marker="o", label=f"depth {dd}")
ax.set(title="multihop hop-1 probe acc @ final (n=12/depth: uncertain)",
       ylabel="accuracy")
ax.set_xticks(range(len(VARIANTS)))
ax.set_xticklabels([v.replace("_", "\n") for v in VARIANTS], fontsize=7, rotation=20)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(P, "v04_multihop_retention.png"), dpi=120)
plt.close(fig)

# 5. intervention sensitivity: baseline vs variants, key cells
cells = ["zero_trace_b1", "zero_memory_b1", "no_recurrence_b0",
         "entity_swap@block1.memory_output", "entity_swap@block1.trace",
         "orderflip_swap@block1.trace", "orderflip_swap@block1.memory_output",
         "entity_swap@final_normed", "orderflip_swap@final_normed"]
fig, ax = plt.subplots(figsize=(12, 4))
xs = range(len(cells))
w = 0.12
for i, v in enumerate(VARIANTS):
    ms = [mean_sd([data[v][s]["interventions"][c]["switch_rate"]
                   for s in SEEDS])[0] for c in cells]
    ax.bar([x + i * w for x in xs], ms, width=w, label=v, color=COLORS[v])
ax.set_xticks([x + w * 2.5 for x in xs],
              [c.replace("entity_swap@", "es:").replace("orderflip_swap@", "of:")
                .replace("block1.", "b1.").replace("block0.", "b0.")
               for c in cells], rotation=25, fontsize=7)
ax.set(title="intervention switch rate by cell (mean over seeds)",
       ylabel="switch rate")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(P, "v04_intervention_sensitivity.png"), dpi=120)
plt.close(fig)
print("plots written to", P)
