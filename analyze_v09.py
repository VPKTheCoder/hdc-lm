"""Analysis for HDC-LM v0.9 (reads eval09_*.json).

Writes experiments/results_v09/v09_summary.json + scorecard_v09.md.
Plots: plot_v09.py.

Usage: python analyze_v09.py [--results experiments/results_v09]
"""

import argparse
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LEVELS = ["L1_retrieval", "L2_binding", "L3_swap", "L4_two_hop",
          "L5_three_hop", "L6_distractors", "L7_contrast",
          "L8_reassign", "L9_generalization", "L10_direction",
          "L11_recombination", "L12_extrapolation", "NL_transfer"]


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return (sum(xs) / len(xs), st.pstdev(xs) if len(xs) > 1 else 0.0)


def group_of(tag: str) -> str | None:
    if "v07_E_full" in tag or tag.startswith("A_") or "_A_" in tag:
        return "A"
    if "_B_" in tag:
        return "B"
    if "_C_" in tag:
        return "C"
    if "_E_P1" in tag or "_E_P3" in tag or "_E_P4" in tag:
        return "E"
    if "_D_" in tag and "shuf" not in tag and "noquery" not in tag \
            and "frzbase" not in tag and "randstruct" not in tag \
            and "_K1" not in tag and "_I_" not in tag:
        return "D"
    if "shufstruct" in tag:
        return "F"
    if "noquery" in tag:
        return "G"
    if "randstruct" in tag:
        return "H"
    if "_K1" in tag or "_I_" in tag:
        return "I"
    if "pilot" in tag:
        return "pilot"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results_v09")
    args = ap.parse_args()
    evs = {}
    for p in sorted(glob.glob(os.path.join(args.results, "eval09_*.json"))):
        tag = os.path.basename(p)[len("eval09_"):-len(".json")]
        evs[tag] = json.load(open(p, encoding="utf-8"))
    groups: dict[str, list[str]] = {}
    for tag in evs:
        g = group_of(tag)
        if g:
            groups.setdefault(g, []).append(tag)
    summary = {"groups": {g: sorted(t) for g, t in groups.items()}}
    agg = {}
    for g, tags in groups.items():
        d: dict = {}
        h = [evs[t]["head"]["agg"]["accuracy"] for t in tags]
        d["head"] = mean_sd(h)
        by_level = {}
        for lv in LEVELS:
            by_level[lv] = mean_sd([evs[t]["head"]["agg"]["by_level"].get(lv)
                                    for t in tags])
        d["head_by_level"] = by_level
        for sp in ("seen", "unseen", "mixed"):
            d[f"head_{sp}"] = mean_sd([evs[t]["head"]["agg"]["by_split"].get(sp)
                                       for t in tags])
        d["frozen"] = mean_sd([evs[t]["frozen_dir"]["agg"]["accuracy"]
                                for t in tags])
        # probes (fresh kinds x hops + onechar)
        allk = set()
        for t in tags:
            allk.update(evs[t].get("probes", {}).keys())
        for k in sorted(allk):
            d[f"probe_{k}"] = mean_sd([evs[t].get("probes", {}).get(k)
                                       for t in tags])
        for fld in ("val_loss", "token_accuracy"):
            d[f"lm_{fld}"] = mean_sd([evs[t]["lm"][fld] for t in tags])
        for mode in ("clean", "zero_q", "no_query", "rand_ab", "swap_q"):
            d[f"causal_{mode}"] = mean_sd(
                [evs[t]["causal"].get(mode, {}).get("acc") for t in tags])
        for tag2 in ("lm_clean", "lm_zero_q"):
            d[f"causal_{tag2}"] = mean_sd(
                [evs[t]["causal"].get(tag2, {}).get("val_loss")
                 for t in tags])
        # K-sweep means
        for kk in ("K1", "K2", "K3", "K4", "K6"):
            d[f"sweep_{kk}"] = mean_sd(
                [(evs[t].get("ksweep", {}).get(kk) or {}).get("acc")
                 for t in tags])
        agg[g] = d
    summary["agg"] = agg
    # L6-by-k + L12-by-depth from head records
    import re
    for tag, ev in evs.items():
        for metric in ("head", "frozen_dir"):
            l6: dict[str, list[bool]] = {}
            l12: dict[str, list[bool]] = {}
            for r in ev[metric]["records"]:
                if r.get("skipped"):
                    continue
                if r["level"] == "L6_distractors":
                    m = re.search(r"-k(\d+)-", r["id"])
                    if m:
                        l6.setdefault(m.group(1), []).append(r["correct"])
                elif r["level"] == "L12_extrapolation":
                    m = re.search(r"-d(\d+)-", r["id"])
                    if m:
                        l12.setdefault(m.group(1), []).append(r["correct"])
            summary.setdefault("L6_by_k", {})[f"{tag}_{metric}"] = {
                k: sum(v) / len(v) for k, v in sorted(l6.items())}
            summary.setdefault("L12_by_depth", {})[f"{tag}_{metric}"] = {
                k: sum(v) / len(v) for k, v in sorted(l12.items())}
    from collections import Counter
    for tag, ev in evs.items():
        summary.setdefault("pred_dist", {})[tag] = dict(
            Counter(r["pred"] for r in ev["head"]["records"]).most_common(4))
    with open(os.path.join(args.results, "v09_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    def cell(a):
        m, sd = a
        return "n/a" if m is None else f"{m:.3f}"
    order = [g for g in ("A", "B", "C", "D", "I", "F", "G", "H")
             if g in agg]
    lines = ["| Capability | " + " | ".join(order) + " |",
             "|" + "|".join(["---"] * (len(order) + 1)) + "|"]
    for label, key in (("Head overall", "head"),
                       ("Head seen", "head_seen"),
                       ("Head unseen", "head_unseen"),
                       ("Frozen ceiling", "frozen"),
                       ("LM val loss", "lm_val_loss"),
                       ("LM tok acc", "lm_token_accuracy")):
        lines.append("| " + label + " | " + " | ".join(
            cell(agg[g][key]) for g in order) + " |")
    for lv in LEVELS:
        lines.append(f"| {lv} (head) | " + " | ".join(
            cell(agg[g]["head_by_level"][lv]) for g in order) + " |")
    with open(os.path.join(args.results, "scorecard_v09.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
