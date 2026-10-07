"""v0.5 aggregation + console tables (analysis helper, not part of the suite)."""

import json
import statistics as st

SEEDS = [42, 43, 44]


def load(v, s):
    with open(f"experiments/results_v05/binding_v05_{v}_seed{s}.json") as f:
        return json.load(f)


def mean_sd(vals):
    return (round(sum(vals) / len(vals), 4),
            round(st.pstdev(vals), 4) if len(vals) > 1 else 0.0)


print("### codebook")
for v in ["fixed_099", "baseline_full"]:
    for key in ["cos_mean", "cos_sd", "nn_cos_max", "effective_rank",
                "norm_mean"]:
        vals = [load(v, s)["codebook"][key] for s in SEEDS]
        print(v, key, mean_sd(vals), vals)

print("### binding quality (fixed_099)")
for mode in ["content", "stepbound", "pos_stepbound"]:
    for key in ["self_retrieval_top1", "unbind_entity_top1",
                "unbind_role_top1"]:
        vals = [load("fixed_099", s)["binding_quality"][mode][key]
                for s in SEEDS]
        print(mode, key, mean_sd(vals), vals)

print("### capacity: stepbound random-distractor retrieval_top1 (fixed_099)")
for size in ["1", "2", "4", "8", "16", "32"]:
    vals = [load("fixed_099", s)["capacity"]["stepbound"][size]["random"]
              ["retrieval_top1"] for s in SEEDS]
    print("n=" + size, mean_sd(vals), vals)

print("### capacity by distractor kind @ n=8, stepbound (fixed_099)")
for kind in ["random", "entity_conflict", "relation_conflict", "cross"]:
    vals = [load("fixed_099", s)["capacity"]["stepbound"]["8"][kind]
              ["retrieval_top1"] for s in SEEDS]
    print(kind, mean_sd(vals), vals)

print("### capacity mode comparison @ n=8 random (fixed_099)")
for mode in ["content", "stepbound", "pos_stepbound"]:
    vals = [load("fixed_099", s)["capacity"][mode]["8"]["random"]
              ["retrieval_top1"] for s in SEEDS]
    print(mode, mean_sd(vals), vals)

print("### unbind_entity @ n=8 random stepbound")
for v in ["fixed_099", "baseline_full"]:
    vals = [load(v, s)["capacity"]["stepbound"]["8"]["random"]
              ["unbind_entity_top1"] for s in SEEDS]
    print(v, mean_sd(vals), vals)

print("### distance matrix pos_stepbound n=4 (fixed_099)")
for gap in ["0", "13", "26", "52", "78"]:
    vals = [load("fixed_099", s)["distance"]["4"][gap]["retrieval_top1"]
            for s in SEEDS]
    print("gap=" + gap, mean_sd(vals), vals)

print("### prompt swap flip-cosine by stage (fixed_099)")
for stg in ["block0.bound_hv", "block0.trace", "block0.memory_input",
            "block0.memory_output", "block1.trace", "block1.memory_input",
            "block1.memory_output", "block1.residual", "final_normed"]:
    vals = [load("fixed_099", s)["swaps"]["flip_cosine"][stg]["mean"]
            for s in SEEDS]
    print(stg, mean_sd(vals), vals)

print("### prompt swap flip-cosine baseline_full final vs b0.trace")
for stg in ["block0.trace", "final_normed"]:
    vals = [load("baseline_full", s)["swaps"]["flip_cosine"][stg]["mean"]
            for s in SEEDS]
    print("baseline", stg, mean_sd(vals), vals)

print("### interventions fixed_099 (switch_rate)")
for key in ["swap@block0.bound_hv", "swap@block0.trace",
            "swap@block1.trace", "swap@block1.memory_input",
            "swap@block1.memory_output", "zero_trace_b1",
            "zero_memory_b1", "no_recurrence_b0", "no_recurrence_b1"]:
    vals = [load("fixed_099", s)["interventions"][key]["switch_rate"]
            for s in SEEDS]
    print(key, mean_sd(vals), vals)

print("### random control capacity stepbound random")
rnd = json.load(open("experiments/results_v05/v05_summary.json"))["random_control"]
for size in ["1", "2", "4", "8", "16", "32"]:
    print("n=" + size, rnd["capacity"]["stepbound"][size]["random"]["retrieval_top1"])
print("rand binding:", {m: rnd["binding_quality"][m]["self_retrieval_top1"]
                        for m in rnd["binding_quality"]})

print("### untrained control")
un = json.load(open("experiments/results_v05/v05_summary.json"))["untrained"]
print("untrained codebook:", {k: un["codebook"][k] for k in
      ["cos_mean", "cos_sd", "nn_cos_max", "effective_rank"]})
for size in ["1", "2", "4", "8", "16", "32"]:
    print("untrained n=" + size,
          un["capacity"]["stepbound"][size]["random"]["retrieval_top1"])

print("### reasoning check accuracy")
for v in ["fixed_099", "baseline_full"]:
    vals = [load(v, s)["reasoning"]["metrics"]["accuracy"] for s in SEEDS]
    print(v, mean_sd(vals), vals)
