"""Analysis for HDC-LM v0.8 (reads eval08_*.json + metrics).

Writes experiments/results_v08/v08_summary.json + scorecard_v08.md
(human-readable tables). Plots are produced by plot_v08.py.

Usage: python analyze_v08.py [--results experiments/results_v08]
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results_v08")
    args = ap.parse_args()

    evs = {}
    for p in sorted(glob.glob(os.path.join(args.results, "eval08_*.json"))):
        tag = os.path.basename(p)[len("eval08_"):-len(".json")]
        evs[tag] = json.load(open(p, encoding="utf-8"))

    # group tags by variant: A (v07E), B, C, D, controls
    groups: dict[str, list[str]] = {}
    for tag in evs:
        if "v08_B_util_only" in tag:
            groups.setdefault("B", []).append(tag)
        elif "v08_C_struct_nointeg" in tag:
            groups.setdefault("C", []).append(tag)
        elif "v08_D_integrated" in tag and "shuf" not in tag \
                and "noquery" not in tag:
            groups.setdefault("D", []).append(tag)
        elif "shufstruct" in tag:
            groups.setdefault("Dshuf", []).append(tag)
        elif "noquery" in tag:
            groups.setdefault("Dnoq", []).append(tag)
        elif "v07_E_full" in tag or tag.startswith("A"):
            groups.setdefault("A", []).append(tag)
    summary = {"groups": {g: sorted(t) for g, t in groups.items()}}
    agg = {}
    for g, tags in groups.items():
        d = {}
        # head overall + by level
        heads = [evs[t]["head"]["agg"]["accuracy"] for t in tags]
        d["head"] = mean_sd(heads)
        by_level = {}
        for lv in LEVELS:
            vals = []
            for t in tags:
                bl = evs[t]["head"]["agg"]["by_level"]
                if lv in bl:
                    vals.append(bl[lv])
            by_level[lv] = mean_sd(vals)
        d["head_by_level"] = by_level
        # seen/unseen head
        for sp in ("seen", "unseen", "mixed"):
            vals = [evs[t]["head"]["agg"]["by_split"].get(sp)
                    for t in tags]
            d[f"head_{sp}"] = mean_sd(vals)
        # frozen ceiling
        fr = [evs[t]["frozen_dir"]["agg"]["accuracy"] for t in tags]
        d["frozen"] = mean_sd(fr)
        # probes
        for probe in ("fresh", "onechar"):
            for kind in ("overall", "ext", "ret", "comp"):
                vals = [evs[t]["probes"][probe].get(kind) for t in tags]
                d[f"{probe}_{kind}"] = mean_sd(vals)
        # LM
        for fld in ("val_loss", "token_accuracy"):
            vals = [evs[t]["lm"][fld] for t in tags]
            d[f"lm_{fld}"] = mean_sd(vals)
        # causal (mean over seeds of acc; switches summed descriptively)
        for mode in ("clean", "zero_r", "no_query", "rand_ab", "swap_r"):
            vals = [evs[t]["causal"].get(mode, {}).get("acc")
                    for t in tags]
            d[f"causal_{mode}"] = mean_sd(vals)
        for tag2 in ("lm_clean", "lm_zero_r"):
            vals = [evs[t]["causal"].get(tag2, {}).get("val_loss")
                    for t in tags]
            d[f"causal_{tag2}"] = mean_sd(vals)
        agg[g] = d
    summary["agg"] = agg

    # L6 distractor scaling + L12 depth (head AND frozen), parsed from ids
    import re
    for tag, ev in evs.items():
        for metric in ("head", "frozen_dir"):
            recs = ev[metric]["records"]
            l6: dict[str, list[bool]] = {}
            l12: dict[str, list[bool]] = {}
            for r in recs:
                if r.get("skipped") or r["level"] not in (
                        "L6_distractors", "L12_extrapolation"):
                    continue
                if r["level"] == "L6_distractors":
                    m = re.search(r"-k(\d+)-", r["id"])
                    if m:
                        l6.setdefault(m.group(1), []).append(r["correct"])
                else:
                    m = re.search(r"-d(\d+)-", r["id"])
                    if m:
                        l12.setdefault(m.group(1), []).append(r["correct"])
            summary.setdefault("L6_by_k", {})[f"{tag}_{metric}"] = {
                k: sum(v) / len(v) for k, v in sorted(l6.items())}
            summary.setdefault("L12_by_depth", {})[f"{tag}_{metric}"] = {
                k: sum(v) / len(v) for k, v in sorted(l12.items())}

    # per-tag head pred check (Aster heuristic audit)
    for tag, ev in evs.items():
        from collections import Counter
        c = Counter(r["pred"] for r in ev["head"]["records"])
        summary.setdefault("pred_dist", {})[tag] = dict(c.most_common(4))

    with open(os.path.join(args.results, "v08_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    # scorecard markdown
    def cell(a):
        m, sd = a
        return "n/a" if m is None else f"{m:.3f}"
    lines = ["| Capability | A (v0.7E) | B (util) | C (+struct) | D (full) |",
             "|---|---|---|---|---|"]
    for label, key in (("Head overall", "head"),
                       ("Head seen", "head_seen"),
                       ("Head unseen", "head_unseen"),
                       ("Frozen ceiling", "frozen"),
                       ("Probe fresh", "fresh_overall"),
                       ("Probe fresh-ret", "fresh_ret"),
                       ("Probe 1-char", "onechar_overall"),
                       ("LM val loss", "lm_val_loss"),
                       ("LM tok acc", "lm_token_accuracy"),
                       ("Causal clean", "causal_clean"),
                       ("Causal zero_r", "causal_zero_r"),
                       ("Causal no_query", "causal_no_query"),
                       ("Causal rand", "causal_rand_ab"),
                       ("Causal swap", "causal_swap_r")):
        lines.append("| " + label + " | " + " | ".join(
            cell(agg[g][key]) if g in agg else "n/a"
            for g in ("A", "B", "C", "D")) + " |")
    lines.append("")
    lines.append("Head by level (D vs A):")
    lines.append("| level | A | D |")
    for lv in LEVELS:
        a = cell(agg["A"]["head_by_level"][lv]) if "A" in agg else "n/a"
        d = cell(agg["D"]["head_by_level"][lv]) if "D" in agg else "n/a"
        lines.append(f"| {lv} | {a} | {d} |")
    with open(os.path.join(args.results, "scorecard_v08.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
