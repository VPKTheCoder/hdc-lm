"""Stage variation + margin inspection for Stage-1 readouts."""

import json
import statistics as st

RES = "experiments/results_v06"


def load(v, s):
    with open(f"{RES}/readout_v06_{v}_seed{s}.json") as f:
        return json.load(f)


STAGES = ["block0.trace", "block1.trace", "block1.memory_output",
          "final_normed"]
READOUTS = ["direct_raw", "direct_step", "resonance_raw", "resonance_step",
            "unbind_raw", "unbind_step", "chain_step"]

print("### stage variation: L3_swap unseen + L1 seen (fixed_099, 3-seed mean)")
for lv in ["L3_swap|unseen", "L1_retrieval|seen", "L4_two_hop|seen"]:
    print("--", lv)
    for ro in READOUTS:
        vals = []
        for st in STAGES:
            a = sum(load("fixed_099", s)["agg"][lv][f"{ro}@{st}"]["acc"]
                    for s in (42, 43, 44)) / 3
            vals.append(f"{st.split('.')[0][-1] if 'block' in st else 'fin'}={a:.2f}")
        print("  ", ro.ljust(14), " ".join(vals))

print("### best single cells fixed_099 (any stage)")
best = []
r0 = load("fixed_099", 42)
for lv in sorted(r0["agg"]):
    for ro in READOUTS:
        for stage in STAGES:
            key = f"{ro}@{stage}"
            a = sum(load("fixed_099", s)["agg"][lv][key]["acc"]
                    for s in (42, 43, 44)) / 3
            best.append((a, lv, key))
best.sort(reverse=True)
for a, lv, key in best[:12]:
    print(f"  {a:.3f} {lv} {key}")
