"""Per-seed check of best cells + margin distributions."""

import json

RES = "experiments/results_v06"


def load(v, s):
    with open(f"{RES}/readout_v06_{v}_seed{s}.json") as f:
        return json.load(f)


print("### per-seed acc for top cells (fixed_099)")
for lv, key in [("L9_generalization|unseen", "direct_raw@block1.trace"),
                ("L7_contrast|unseen", "direct_step@block1.trace"),
                ("L8_reassign|mixed", "direct_step@block1.trace"),
                ("L3_swap|unseen", "unbind_step@block1.trace")]:
    print(lv, key, [load("fixed_099", s)["agg"][lv][key]["acc"]
                    for s in (42, 43, 44)])

print("### margin stats L3_swap|seen direct_step@block1.trace (seed42)")
r = load("fixed_099", 42)["by_level"]["L3_swap|seen"]
margins = [rec["acc"]["direct_step@block1.trace"]["margin"] for rec in r]
margins = [m for m in margins if m is not None]
import statistics as st
print(f"n={len(margins)} mean={sum(margins)/len(margins):.4f} "
      f"sd={st.pstdev(margins):.4f} min={min(margins):.4f} "
      f"max={max(margins):.4f}")
print("frac positive:", sum(1 for m in margins if m > 0) / len(margins))
