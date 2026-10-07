"""v0.5 corrected-battery aggregation (analysis helper)."""

import json
import statistics as st

SEEDS = [42, 43, 44]


def load(v, s):
    with open(f"experiments/results_v05/binding_v05_{v}_seed{s}.json") as f:
        return json.load(f)


def ms(vals):
    return (round(sum(vals) / len(vals), 4),
            round(st.pstdev(vals), 4) if len(vals) > 1 else 0.0)


print("### distance pos_stepbound (corrected) fixed_099")
for size in ["1", "4", "16"]:
    row = []
    for gap in ["0", "13", "26", "52", "78"]:
        vals = [load("fixed_099", s)["distance"][size][gap]["retrieval_top1"]
                for s in SEEDS]
        row.append(f"g{gap}={ms(vals)}")
    print("n=" + size, " ".join(row))

print("### distance pos_stepbound baseline_full n=4")
row = []
for gap in ["0", "13", "26", "52", "78"]:
    vals = [load("baseline_full", s)["distance"]["4"][gap]["retrieval_top1"]
            for s in SEEDS]
    row.append(f"g{gap}={ms(vals)}")
print(" ".join(row))

print("### distance margins fixed_099 n=4")
for gap in ["0", "13", "78"]:
    vals = [load("fixed_099", s)["distance"]["4"][gap]["margin"]["mean"]
            for s in SEEDS]
    print("gap=" + gap, ms(vals), vals)

print("### interventions fixed_099 (corrected stages)")
for i in [42, 43, 44]:
    print("--- seed", i)
    for k, v in load("fixed_099", i)["interventions"].items():
        print(" ", k, "switch=", v["switch_rate"],
              "mean|dNLL|=", v["mean_abs_nll_delta_answer"])

print("### interventions baseline_full switch rates")
keys = ["swap@token_hv", "swap@block0.bound_hv", "swap@block0.trace",
        "swap@block0.memory_output", "swap@block1.trace",
        "swap@block1.memory_output", "zero_trace_b1", "zero_memory_b1"]
for k in keys:
    vals = [load("baseline_full", s)["interventions"][k]["switch_rate"]
            for s in SEEDS]
    d = [load("fixed_099", s)["interventions"][k]["mean_abs_nll_delta_answer"]
         for s in SEEDS]
    print(k, "base_switch=", ms(vals),
          "fix099_dNLL=", ms(d))
