"""Prefix-battery 3-seed aggregation."""

import json
import statistics as st

RES = "experiments/results_v06"


def load(v, s):
    with open(f"{RES}/prefix_v06_{v}_seed{s}.json") as f:
        return json.load(f)


def ms(vals):
    m = sum(vals) / len(vals)
    sd = st.pstdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.3f}+-{sd:.3f}"


for variant in ("fixed_099", "baseline_full"):
    print("=" * 110)
    print(variant, "(PREFIX-EXPLORATORY: trace at last-premise position)")
    r0 = load(variant, 42)
    for lv in sorted(r0["agg"]):
        row = []
        for k in sorted(r0["agg"][lv]):
            vals = [load(variant, s)["agg"][lv][k]["acc"] for s in
                    (42, 43, 44)]
            row.append(f"{k[:16]}={ms(vals)}")
        print(lv.ljust(24))
        for i in range(0, len(row), 4):
            print("   ", " ".join(row[i:i + 4]))
