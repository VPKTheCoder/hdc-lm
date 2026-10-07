"""Stage-1 aggregation tables (analysis helper)."""

import json
import statistics as st

SEEDS = [42, 43, 44]
RES = "experiments/results_v06"


def load(v, s):
    with open(f"{RES}/readout_v06_{v}_seed{s}.json") as f:
        return json.load(f)


def ms(vals):
    m = sum(vals) / len(vals)
    sd = st.pstdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.3f}+-{sd:.3f}"


METHODS = ["direct_raw@block1.trace", "direct_step@block1.trace",
           "resonance_raw@block1.trace", "resonance_step@block1.trace",
           "unbind_raw@block1.trace", "unbind_step@block1.trace",
           "chain_step@block1.trace", "head", "heur_recency",
           "heur_first", "heur_absent"]


def _seeds(variant):
    import glob
    files = sorted(glob.glob(f"{RES}/readout_v06_{variant}_seed*.json"))
    return [int(f.rsplit("seed", 1)[1].split(".")[0]) for f in files]


def table(variant):
    seeds = _seeds(variant)
    print("=" * 100)
    print(variant, "seeds:", seeds)
    print("level|split".ljust(22), " ".join(m.split("@")[0].ljust(13)
                                            for m in METHODS))
    r0 = load(variant, seeds[0])
    for lv in sorted(r0["agg"]):
        row = []
        for m in METHODS:
            vals = [load(variant, s)["agg"][lv][m]["acc"] for s in seeds]
            row.append(ms(vals).ljust(13))
        print(lv.ljust(22), " ".join(row))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        RES = sys.argv[2]
    table(sys.argv[1] if len(sys.argv) > 1 else "fixed_099")
