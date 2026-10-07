"""Prefix-battery aggregation (analysis helper)."""

import json

RES = "experiments/results_v06"


def load(v, s):
    with open(f"{RES}/prefix_v06_{v}_seed{s}.json") as f:
        return json.load(f)


r = load("fixed_099", 42)
for lv in sorted(r["agg"]):
    cells = r["agg"][lv]
    keys = sorted(cells)
    row = " ".join(f"{k.split('@')[0][:12]}={cells[k]['acc']:.2f}"
                   for k in keys)
    print(lv.ljust(24), row)
