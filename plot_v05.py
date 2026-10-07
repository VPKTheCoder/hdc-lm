"""v0.5 plot generation (each plot answers one research question)."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "experiments/results_v05"
PLOT = os.path.join(RES, "plots")
os.makedirs(PLOT, exist_ok=True)

SEEDS = [42, 43, 44]
SUMMARY = json.load(open(os.path.join(RES, "v05_summary.json")))


def load(v, s):
    with open(os.path.join(RES, f"binding_v05_{v}_seed{s}.json")) as f:
        return json.load(f)


def mean(vals):
    return sum(vals) / len(vals)


# 1. retrieval accuracy vs bundle size: learned vs random vs untrained
fig, ax = plt.subplots(figsize=(7, 4.5))
for v, lab, sty in [("fixed_099", "learned (fixed099, g=0.99)", "-o"),
                    (None, "synthetic random-HV", "--s"),
                    ("untrained", "untrained init", ":^")]:
    xs, ys = [], []
    for size in ["1", "2", "4", "8", "16", "32"]:
        xs.append(int(size))
        if v == "untrained":
            ys.append(SUMMARY["untrained"]["capacity"]["stepbound"]
                      [size]["random"]["retrieval_top1"])
        elif v is None:
            ys.append(SUMMARY["random_control"]["capacity"]["stepbound"]
                      [size]["random"]["retrieval_top1"])
        else:
            ys.append(mean([load(v, s)["capacity"]["stepbound"][size]
                            ["random"]["retrieval_top1"] for s in SEEDS]))
    ax.plot(xs, ys, sty, label=lab)
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
ax.set(title="Q: does bundling destroy bound identity? (retrieval vs size)",
       xlabel="bundled components (n)", ylabel="target retrieval top-1")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v05_capacity_vs_size.png"), dpi=120)
plt.close(fig)

# 2. cosine margin vs bundle size (fixed099 vs random control)
fig, ax = plt.subplots(figsize=(7, 4.5))
xs = [1, 2, 4, 8, 16, 32]
y_learn = [mean([load("fixed_099", s)["capacity"]["stepbound"][str(n)]
                 ["random"]["margin"]["mean"] for s in SEEDS]) for n in xs]
y_rand = [SUMMARY["random_control"]["capacity"]["stepbound"][str(n)]
          ["random"]["margin"]["mean"] for n in xs]
ax.plot(xs, y_learn, "-o", label="learned (fixed099)")
ax.plot(xs, y_rand, "--s", label="synthetic random-HV")
ax.axhline(0.0, color="k", lw=0.8)
ax.set_xscale("log", base=2)
ax.set_xticks(xs, ["1", "2", "4", "8", "16", "32"])
ax.set(title="Q: correct-vs-distractor margin vs bundle size",
       xlabel="bundled components (n)", ylabel="cosine margin")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v05_margin_vs_size.png"), dpi=120)
plt.close(fig)

# 3. distance x bundling heatmap (fixed099, seed-mean)
import numpy as np
sizes = ["1", "4", "16"]
gaps = ["0", "13", "26", "52", "78"]
mat = np.array([[mean([load("fixed_099", s)["distance"][n][g]["retrieval_top1"]
                       for s in SEEDS]) for g in gaps] for n in sizes])
fig, ax = plt.subplots(figsize=(6.5, 3.5))
im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
ax.set_xticks(range(len(gaps)), [f"{g}ch" for g in gaps])
ax.set_yticks(range(len(sizes)), [f"n={n}" for n in sizes])
ax.set(title="Q: forgetting vs interference? (retrieval, fixed099)",
       xlabel="temporal gap (chars)")
for i in range(len(sizes)):
    for j in range(len(gaps)):
        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                fontsize=9, color="w")
fig.colorbar(im, ax=ax, shrink=0.8, label="retrieval top-1")
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v05_distance_bundling_heatmap.png"), dpi=120)
plt.close(fig)

# 4. stage-by-stage preservation (prompt swap flip-cosine, seed-mean)
stages = ["block0.bound_hv", "block0.trace", "block0.memory_output",
          "block1.trace", "block1.memory_output", "final_normed"]
short = ["b0.bound", "b0.trace", "b0.mem", "b1.trace", "b1.mem", "final"]
fig, ax = plt.subplots(figsize=(7, 4.5))
for v, lab, mk in [("fixed_099", "fixed099 (g=0.99)", "o"),
                   ("baseline_full", "baseline (g~0.66)", "s")]:
    ys = [mean([load(v, s)["swaps"]["flip_cosine"][st]["mean"]
                for s in SEEDS]) for st in stages]
    ax.plot(short, ys, marker=mk, label=lab)
ax.set(title="Q: where does swap information go? (flip cosine by stage)",
       ylabel="swap-pair cosine (lower = more separation)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v05_stage_preservation.png"), dpi=120)
plt.close(fig)

# 5. interference by distractor kind @ n=8 (fixed099 seed-mean + per-seed)
fig, ax = plt.subplots(figsize=(7, 4.5))
kinds = ["random", "entity_conflict", "relation_conflict", "cross"]
means = [mean([load("fixed_099", s)["capacity"]["stepbound"]["8"][k]
               ["retrieval_top1"] for s in SEEDS]) for k in kinds]
ax.bar(kinds, means)
ax.set(title="Q: generic or relational interference? (n=8, fixed099)",
       ylabel="retrieval top-1")
ax.set_ylim(0, 1.05)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v05_interference_kinds.png"), dpi=120)
plt.close(fig)

# 6. prompt gap retention curves (real forward pass, fixed099 seed42)
fig, ax = plt.subplots(figsize=(7, 4.5))
r = load("fixed_099", 42)
gaps_i = [0, 13, 26, 52, 78]
for st, lab in [("block0.trace", "b0.trace"), ("block1.trace", "b1.trace"),
                ("final_normed", "final")]:
    ys = [r["gaps"]["gap_flip_cosine"][str(g)][st]["mean"] for g in gaps_i]
    ax.plot([str(g) for g in gaps_i], ys, marker="o", label=lab)
ax.set(title="Q: real-model retention vs gap (swap-pair cosine)",
       xlabel="gap (chars)", ylabel="cosine")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v05_gap_retention.png"), dpi=120)
plt.close(fig)

# 7. learned vs random capacity across modes @ n=8 (bars)
fig, ax = plt.subplots(figsize=(7, 4.5))
modes = ["content", "stepbound", "pos_stepbound"]
x = range(len(modes))
yl = [mean([load("fixed_099", s)["capacity"][m]["8"]["random"]
            ["retrieval_top1"] for s in SEEDS]) for m in modes]
yr = [SUMMARY["random_control"]["capacity"][m]["8"]["random"]
      ["retrieval_top1"] for m in ["content", "stepbound"]]
yr.append(float("nan"))
ax.bar([i - 0.2 for i in x], yl, width=0.4, label="learned (fixed099)")
ax.bar([i + 0.2 for i in x], [yr[0], yr[1], 0], width=0.4,
       label="random-HV (nan=untested mode)")
ax.set_xticks(list(x), modes)
ax.set(title="Q: trained representation worse than theory? (n=8)",
       ylabel="retrieval top-1")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v05_learned_vs_random.png"), dpi=120)
plt.close(fig)

print("plots written to", PLOT)
