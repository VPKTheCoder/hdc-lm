"""Consolidated number dump for the v0.5 report."""

import json
import statistics as st

SEEDS = [42, 43, 44]


def load(v, s):
    with open(f"experiments/results_v05/binding_v05_{v}_seed{s}.json") as f:
        return json.load(f)


def ms(vals):
    vals = [round(float(v), 4) for v in vals]
    return (round(sum(vals) / len(vals), 4),
            round(st.pstdev(vals), 4) if len(vals) > 1 else 0.0, vals)


print("== step norms ==")
for v in ["fixed_099", "baseline_full"]:
    for b in ["step_code_b0", "step_code_b1"]:
        print(v, b, ms([load(v, s)["codebook"][b]["norm"] for s in SEEDS]))

print("== baseline binding quality ==")
for mode in ["content", "stepbound", "pos_stepbound"]:
    bq = load("baseline_full", 42)["binding_quality"][mode]
    print(mode, {k: bq[k] for k in
          ["self_retrieval_top1", "unbind_entity_top1", "unbind_role_top1",
           "guarded_fraction_mean"]})

print("== baseline capacity stepbound random ==")
for size in ["1", "2", "4", "8", "16", "32"]:
    print("n=" + size, ms(
        [load("baseline_full", s)["capacity"]["stepbound"][size]["random"]
         ["retrieval_top1"] for s in SEEDS]))

print("== fixed099 capacity content + pos_stepbound random ==")
for mode in ["content", "pos_stepbound"]:
    print(mode, [ms(
        [load("fixed_099", s)["capacity"][mode][size]["random"]
         ["retrieval_top1"] for s in SEEDS]) for size in
        ["1", "2", "4", "8", "16", "32"]])

print("== fixed099 cross distractor full curve ==")
for size in ["1", "2", "4", "8", "16", "32"]:
    print("n=" + size, ms(
        [load("fixed_099", s)["capacity"]["stepbound"][size]["cross"]
         ["retrieval_top1"] for s in SEEDS]))

print("== baseline prompt gaps final ==")
r42 = load("baseline_full", 42)
for g in ["0", "13", "26", "52", "78"]:
    print("gap", g,
          r42["gaps"]["gap_flip_cosine"][g]["block0.trace"]["mean"],
          r42["gaps"]["gap_flip_cosine"][g]["final_normed"]["mean"])

print("== baseline swaps flip cosine ==")
for s in ["block0.trace", "block1.trace", "block1.memory_output",
          "final_normed"]:
    print(s, ms([load("baseline_full", q)["swaps"]["flip_cosine"][s]["mean"]
                 for q in SEEDS]))

print("== baseline interventions dNLL ==")
for k in ["swap@block1.trace", "swap@block1.memory_output",
          "zero_trace_b1", "zero_memory_b1"]:
    print(k, "switch", ms(
        [load("baseline_full", s)["interventions"][k]["switch_rate"]
         for s in SEEDS]), "dNLL", ms(
        [load("baseline_full", s)["interventions"][k]
         ["mean_abs_nll_delta_answer"] for s in SEEDS]))

print("== reasoning by_task ==")
for v in ["fixed_099", "baseline_full"]:
    for s in SEEDS:
        print(v, s, load(v, s)["reasoning"]["metrics"])

print("== untrained binding ==")
un = json.load(open("experiments/results_v05/v05_summary.json"))["untrained"]
for m, v in un["binding_quality"].items():
    print(m, v["self_retrieval_top1"], v["unbind_entity_top1"],
          v["unbind_role_top1"])
print("untrained step norm:", un["codebook"]["step_code_b0"]["norm"])
print("untrained content curve:",
      [un["capacity"]["content"][n]["random"]["retrieval_top1"]
       for n in ["1", "2", "4", "8", "16", "32"]])
