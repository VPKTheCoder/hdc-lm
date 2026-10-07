"""v0.6 plot generation (each plot answers one brief §32 question)."""

import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "experiments/results_v06"
PLOT = os.path.join(RES, "plots")
os.makedirs(PLOT, exist_ok=True)

SEEDS = [42, 43, 44]


def load(v, s):
    with open(f"{RES}/readout_v06_{v}_seed{s}.json") as f:
        return json.load(f)


def loadp(v, s):
    with open(f"{RES}/prefix_v06_{v}_seed{s}.json") as f:
        return json.load(f)


def mean(vals):
    return sum(vals) / len(vals)


S2 = json.load(open(os.path.join(RES, "stage2_v06.json")))

# 1. algebraic readout accuracy by method (L3 swap + L1, fixed099, b1.trace)
fig, ax = plt.subplots(figsize=(8, 4.5))
methods = ["direct_step", "resonance_step", "unbind_step", "chain_step"]
xs = range(len(methods))
for lv, off, col in [("L3_swap|seen", -0.15, "C0"),
                     ("L3_swap|unseen", 0.15, "C1")]:
    ys = [mean([load("fixed_099", s)["agg"][lv][f"{m}@block1.trace"]["acc"]
                for s in SEEDS]) for m in methods]
    ax.bar([x + off for x in xs], ys, width=0.3, label=lv)
ax.bar([x + 0.0 for x in xs], [0.0] * len(methods), width=0.0)  # spacer
ax.set_xticks(list(xs), ["direct", "resonance", "unbind", "chain"])
ax.axhline(0.25, color="k", ls="--", lw=0.8, label="chance")
ax.set(title="Q: does any algebraic readout decode assignment? (L3, T_last)",
       ylabel="top-1 accuracy")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v06_readout_by_method.png"), dpi=120)
plt.close(fig)

# 2. retrieval by depth: exactkey L1/L2 vs chain readouts L4/L5 + head
fig, ax = plt.subplots(figsize=(8, 4.5))
EK = json.load(open(os.path.join(RES, "exactkey_v06.json")))
cats = ["L1 retr.", "L2 bind", "L4 2-hop", "L5 3-hop"]
exact = [
    mean([EK[f"fixed_099|L1_retrieval|seen|b0"][str(s)] for s in SEEDS]),
    mean([EK[f"fixed_099|L2_binding|seen|b0"][str(s)] for s in SEEDS]),
    mean([load("fixed_099", s)["agg"]["L4_two_hop|seen"]
          ["chain_step@block1.trace"]["acc"] for s in SEEDS]),
    mean([load("fixed_099", s)["agg"]["L5_three_hop|seen"]
          ["chain_step@block1.trace"]["acc"] for s in SEEDS]),
]
headv = [0.0, 0.0,
         mean([load("fixed_099", s)["agg"]["L4_two_hop|seen"]["head"]["acc"]
               for s in SEEDS]),
         mean([load("fixed_099", s)["agg"]["L5_three_hop|seen"]["head"]["acc"]
               for s in SEEDS])]
x = range(len(cats))
ax.bar([i - 0.2 for i in x], exact, width=0.4,
       label="algebraic (exactkey / chain)")
ax.bar([i + 0.2 for i in x], headv, width=0.4, label="learned head")
ax.axhline(0.25, color="k", ls="--", lw=0.8, label="chance")
ax.set_xticks(list(x), cats)
ax.set(title="Q: retrieval vs composition? (Stage-1 gate)", ylabel="acc")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v06_retrieval_vs_depth.png"), dpi=120)
plt.close(fig)

# 3. structured vs head vs frozen vs ablations (held L1/L3, mean over ckpts)
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = ["head", "frozen\n(exactkey)", "trilinear", "no-query", "rand-query",
          "shuffled-q"]
l1 = [0.0,
      mean([EK[f"fixed_099|L1_retrieval|seen|b0"][str(s)] for s in SEEDS]),
      mean([S2[c][w]["held"]["L1"] for c in ("ckpt42", "ckpt43", "ckpt44")
            for w in ("w42", "w43", "w44")]),
      mean([S2[c][w]["abl_no_query"]["held_L1"]
            for c in ("ckpt42", "ckpt43", "ckpt44")
            for w in ("w42", "w43", "w44")]),
      mean([S2[c][w]["abl_rand_query"]["held_L1"]
            for c in ("ckpt42", "ckpt43", "ckpt44")
            for w in ("w42", "w43", "w44")]),
      float("nan")]
l3 = [0.0,
      mean([load("fixed_099", s)["agg"]["L3_swap|seen"]
            ["unbind_step@block1.trace"]["acc"] for s in SEEDS]),
      mean([S2[c][w]["held"]["L3"] for c in ("ckpt42", "ckpt43", "ckpt44")
            for w in ("w42", "w43", "w44")]),
      mean([S2[c][w]["abl_no_query"]["held_L3"]
            for c in ("ckpt42", "ckpt43", "ckpt44")
            for w in ("w42", "w43", "w44")]),
      mean([S2[c][w]["abl_rand_query"]["held_L3"]
            for c in ("ckpt42", "ckpt43", "ckpt44")
            for w in ("w42", "w43", "w44")]),
      mean([S2[c][w]["shuffled_query_test"]["held_L3"]
            for c in ("ckpt42", "ckpt43", "ckpt44")
            for w in ("w42", "w43", "w44")])]
x = range(len(labels))
ax.bar([i - 0.2 for i in x], l1, width=0.4, label="held L1")
ax.bar([i + 0.2 for i in x], l3, width=0.4, label="held L3")
ax.axhline(0.25, color="k", ls="--", lw=0.8)
ax.set_xticks(list(x), labels)
ax.set(title="Q: what does each structured component contribute?",
       ylabel="held accuracy")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v06_structured_vs_head.png"), dpi=120)
plt.close(fig)

# 4. seen vs unseen (best readout per level + Stage-2 L8/L9)
fig, ax = plt.subplots(figsize=(8, 4.5))
levels = ["L1", "L3", "L4"]
lvmap = {"L1": "L1_retrieval", "L3": "L3_swap", "L4": "L4_two_hop"}
seen, unseen = [], []
for lv in levels:
    seen.append(mean([load("fixed_099", s)["agg"][f"{lvmap[lv]}|seen"]
                      ["direct_step@block1.trace"]["acc"] for s in SEEDS]))
    unseen.append(mean([load("fixed_099", s)["agg"][f"{lvmap[lv]}|unseen"]
                        ["direct_step@block1.trace"]["acc"] for s in SEEDS]))
seen += [mean([load("fixed_099", s)["agg"]["L8_reassign|mixed"]
               ["direct_step@block1.trace"]["acc"] for s in SEEDS]),
         mean([load("fixed_099", s)["agg"]["L9_generalization|unseen"]
               ["direct_step@block1.trace"]["acc"] for s in SEEDS])]
x = range(5)
ax.bar([i - 0.2 for i in x], seen[:3] + [seen[3], float("nan")], width=0.4,
       label="seen/mixed")
ax.bar([i + 0.2 for i in x], unseen[:3] + [float("nan"), seen[4]], width=0.4,
       label="unseen")
ax.axhline(0.25, color="k", ls="--", lw=0.8)
ax.set_xticks(list(x), ["L1", "L3", "L4", "L8 mixed", "L9 unseen"])
ax.set(title="Q: structure or memorized strings?", ylabel="acc")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v06_seen_vs_unseen.png"), dpi=120)
plt.close(fig)

# 5. distractor scaling (Stage-1 L6 + Stage-2 L3 dscale, seen)
fig, ax = plt.subplots(figsize=(8, 4.5))
ks = [0, 2, 4, 8]
s1 = []
r = load("fixed_099", 42)
# Stage-1 L6 by k needs per-k split: approximate from prefix? use readout L6 overall
s1 = [mean([load("fixed_099", s)["agg"]["L6_distractors|seen"]
            ["resonance_step@block1.trace"]["acc"] for s in SEEDS])] * 4
s2 = [mean([S2[c][w]["distractors"][f"k{k}|seen"]
            for c in ("ckpt42", "ckpt43", "ckpt44")
            for w in ("w42", "w43", "w44")]) for k in ks]
ax.plot([str(k) for k in ks], s1, marker="o", label="S1 readout (L6, all k)")
ax.plot([str(k) for k in ks], s2, marker="s", label="S2 trilinear (L3+k)")
ax.axhline(0.25, color="k", ls="--", lw=0.8)
ax.set(title="Q: relational reasoning or surface matching? (distractors)",
       xlabel="distractor facts", ylabel="acc")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v06_distractor_scaling.png"), dpi=120)
plt.close(fig)

# 6. params vs reasoning accuracy
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter([147458], [0.0], s=80, label="learned head (L3)")
ax.scatter([0], [0.33], s=80, label="frozen exactkey/direct (L3)")
ax.scatter([129], [0.36], s=80, label="trilinear (held L3)")
ax.scatter([128], [0.46], s=80, label="no-query ablation (held L3)")
ax.set_xscale("log")
ax.set(title="Q: did improvement need parameters?", xlabel="added params",
       ylabel="L3-ish accuracy")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "v06_params_vs_acc.png"), dpi=120)
plt.close(fig)

print("plots written to", PLOT)
