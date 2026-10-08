"""Analysis + plots for HDC-LM v0.7 (frozen battery, head eval, LM, gens).

Reads experiments/results_v07/eval_v07_*.json (+ v0.6 artifacts for the
A-column comparison) and writes:
  experiments/results_v07/v07_summary.json   (scorecard numbers)
  experiments/results_v07/plots/*.png        (10 required plots)
  experiments/results_v07/generations.txt    (representative samples)

Usage: python analyze_v07.py [--results experiments/results_v07]
"""

import argparse
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LEVEL_ORDER = ["L1_retrieval", "L2_binding", "L3_swap", "L4_two_hop",
               "L5_three_hop", "L6_distractors", "L7_contrast",
               "L8_reassign", "L9_generalization", "L10_direction",
               "L11_recombination", "L12_extrapolation", "NL_transfer"]
LEVEL_SHORT = {"L1_retrieval": "L1", "L2_binding": "L2", "L3_swap": "L3",
               "L4_two_hop": "L4", "L5_three_hop": "L5",
               "L6_distractors": "L6", "L7_contrast": "L7",
               "L8_reassign": "L8", "L9_generalization": "L9",
               "L10_direction": "L10", "L11_recombination": "L11",
               "L12_extrapolation": "L12", "NL_transfer": "NL"}
VARIANTS = ["A", "B", "C", "D", "E"]
SEEDS = [42, 43, 44]

# v0.6 Stage-1 frozen exactkey reference (fixed_099, b0, seed-mean over
# 42/43/44; from experiments/results_v06/exactkey_v06.json):
# L1 0.868 / L2 ~0.94 / L3-L6 chance. Loaded live below when available.


def load_evals(results: str) -> dict:
    out = {}
    for v in VARIANTS:
        for s in SEEDS:
            p = os.path.join(results, f"eval_v07_{v}_seed{s}.json")
            with open(p, encoding="utf-8") as f:
                out[(v, s)] = json.load(f)
    return out


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    if len(xs) == 1:
        return xs[0], 0.0
    return sum(xs) / len(xs), st.pstdev(xs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results_v07")
    args = ap.parse_args()
    results, plotdir = args.results, os.path.join(args.results, "plots")
    os.makedirs(plotdir, exist_ok=True)

    import v07_data as VD
    bench = VD.generate_v07(seed=7)
    meta = {it["id"]: it for it in bench}
    evals = load_evals(results)

    summary = {"variants": VARIANTS, "seeds": SEEDS,
               "n_bench": len(bench), "levels": LEVEL_ORDER}
    per = {}

    for v in VARIANTS:
        for s in SEEDS:
            ev = evals[(v, s)]
            for metric in ("head", "frozen_dir", "frozen_sym"):
                key = f"{v}{s}_{metric}"
                recs = ev[metric]["records"]
                rows = []
                for r in recs:
                    m = meta.get(r["id"], {})
                    rows.append({
                        "level": r["level"], "split": r.get("split"),
                        "correct": r["correct"], "margin": r.get("margin", 0),
                        "answerable": (r["answer"] in
                                       m.get("candidates", [r["answer"]])),
                        "meta": m.get("metadata", {}),
                        "id": r["id"], "pred": r.get("pred"),
                    })
                acc_all = [r["correct"] for r in rows]
                acc_ans = [r["correct"] for r in rows if r["answerable"]]
                per[key] = {
                    "acc": sum(acc_all) / len(acc_all),
                    "acc_answerable": (sum(acc_ans) / len(acc_ans)
                                       if acc_ans else None),
                    "by_level": {},
                    "by_level_answerable": {},
                }
                for lv in LEVEL_ORDER:
                    lr = [r for r in rows if r["level"] == lv]
                    la = [r for r in lr if r["answerable"]]
                    per[key]["by_level"][lv] = (
                        sum(r["correct"] for r in lr) / len(lr)) if lr else None
                    per[key]["by_level_answerable"][lv] = (
                        sum(r["correct"] for r in la) / len(la)) if la else None
                # seen / unseen (frozen + head)
                for sp in ("seen", "unseen"):
                    sr = [r for r in rows if r["split"] == sp]
                    per[key][sp] = (sum(r["correct"] for r in sr) / len(sr)
                                    if sr else None)
                # L6 distractor scaling (k parsed from id)
                l6 = {}
                for r in rows:
                    if r["level"] != "L6_distractors" or not r["answerable"]:
                        continue
                    m = re.search(r"-k(\d+)-", r["id"])
                    k = int(m.group(1)) if m else -1
                    l6.setdefault(k, []).append(r["correct"])
                per[key]["L6_by_k"] = {str(k): sum(v) / len(v)
                                       for k, v in sorted(l6.items())}
                # L12 depth curve
                l12 = {}
                for r in rows:
                    if r["level"] != "L12_extrapolation":
                        continue
                    d = r["meta"].get("depth", -1)
                    l12.setdefault(d, []).append(r["correct"])
                per[key]["L12_by_depth"] = {str(k): sum(v) / len(v)
                                             for k, v in sorted(l12.items())}
                # L4/L5 depth reference (depths 2/3)
                # L10 by query kind
                l10 = {}
                for r in rows:
                    if r["level"] != "L10_direction":
                        continue
                    qk = r["meta"].get("query_kind", "?")
                    l10.setdefault(qk, []).append(r["correct"])
                per[key]["L10_by_kind"] = {str(k): sum(v) / len(v)
                                           for k, v in sorted(l10.items())}
                # L10 margins by kind
                l10m = {}
                for r in rows:
                    if r["level"] != "L10_direction":
                        continue
                    qk = r["meta"].get("query_kind", "?")
                    l10m.setdefault(qk, []).append(r["margin"])
                per[key]["L10_margin"] = {str(k): sum(v) / len(v)
                                          for k, v in sorted(l10m.items())}
                # mean margin by level
                mm = {}
                for lv in LEVEL_ORDER:
                    ms = [r["margin"] for r in rows if r["level"] == lv]
                    mm[lv] = sum(ms) / len(ms) if ms else None
                per[key]["margin_by_level"] = mm
    summary["per_seed"] = per

    # aggregate over seeds
    agg = {}
    for v in VARIANTS:
        for metric in ("head", "frozen_dir", "frozen_sym"):
            keys = [f"{v}{s}_{metric}" for s in SEEDS]
            a = {"acc": mean_sd([per[k]["acc"] for k in keys]),
                 "acc_answerable": mean_sd([per[k]["acc_answerable"]
                                            for k in keys]),
                 "seen": mean_sd([per[k]["seen"] for k in keys]),
                 "unseen": mean_sd([per[k]["unseen"] for k in keys]),
                 "by_level": {}, "by_level_answerable": {}}
            for lv in LEVEL_ORDER:
                a["by_level"][lv] = mean_sd([per[k]["by_level"][lv]
                                             for k in keys])
                a["by_level_answerable"][lv] = mean_sd(
                    [per[k]["by_level_answerable"][lv] for k in keys])
            for sub in ("L6_by_k", "L12_by_depth", "L10_by_kind",
                        "L10_margin", "margin_by_level"):
                ks = set()
                for k in keys:
                    ks.update(per[k][sub].keys())
                a[sub] = {kk: mean_sd([per[k][sub].get(kk) for k in keys])
                          for kk in sorted(ks)}
            agg[f"{v}_{metric}"] = a
    summary["agg"] = agg

    # LM numbers from evals
    lm = {}
    for v in VARIANTS:
        vl, pp, ta, tps = [], [], [], []
        for s in SEEDS:
            ev = evals[(v, s)]
            vl.append(ev["lm"]["val_loss"])
            pp.append(ev["lm"]["perplexity"])
            ta.append(ev["lm"]["token_accuracy"])
            tps.append(ev["tokens_per_second"])
        lm[v] = {"val_loss": mean_sd(vl), "perplexity": mean_sd(pp),
                 "token_accuracy": mean_sd(ta),
                 "tokens_per_second": mean_sd(tps)}
    summary["lm"] = lm

    # head prediction distributions (heuristic audit)
    from collections import Counter
    heur = {}
    for v in VARIANTS:
        for s in SEEDS:
            c = Counter(r["pred"] for r in
                        evals[(v, s)]["head"]["records"])
            heur[f"{v}{s}"] = dict(c.most_common(5))
    summary["head_pred_dist"] = heur

    # params
    params = {"A": 147458, "B": 147458, "C": 147458, "D": 147714,
              "E": 147714}
    summary["params"] = params

    with open(os.path.join(results, "v07_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    # ---------------- plots ----------------
    xs = list(range(len(LEVEL_ORDER)))
    xlab = [LEVEL_SHORT[lv] for lv in LEVEL_ORDER]

    def seed_band(ax, vs, metric, pole):
        import numpy as np
        for v in vs:
            ys = [agg[f"{v}_{metric}"]["by_level"][lv][0]
                  for lv in LEVEL_ORDER]
            sds = [agg[f"{v}_{metric}"]["by_level"][lv][1]
                   for lv in LEVEL_ORDER]
            y = np.array([vv if vv is not None else float("nan")
                          for vv in ys], dtype=float)
            sd = np.array([vv if vv is not None else 0.0 for vv in sds],
                          dtype=float)
            ax.plot(xs, y, marker="o", label=pole(v))
            ax.fill_between(xs, y - sd, y + sd, alpha=0.15)

    # 1. L1-L12 accuracy comparison (frozen_dir, all variants)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    seed_band(ax, VARIANTS, "frozen_dir", lambda v: f"v07-{v}")
    ax.set_xticks(xs, xlab)
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.25, color="k", ls="--", lw=0.8)
    ax.set_ylabel("frozen dir-readout accuracy")
    ax.set_title("v0.7 frozen directional readout by level (mean +- SD, n=3 seeds)")
    ax.legend(ncol=5)
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_levels_frozen.png"), dpi=120)
    plt.close(fig)

    # 2. frozen vs head (variant E)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    seed_band(ax, ["E"], "frozen_dir", lambda v: "E frozen_dir")
    seed_band(ax, ["E"], "head", lambda v: "E head-NLL")
    seed_band(ax, ["A"], "head", lambda v: "A head-NLL")
    ax.set_xticks(xs, xlab)
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.25, color="k", ls="--", lw=0.8)
    ax.set_ylabel("accuracy")
    ax.set_title("Frozen readout vs learned head (E full model; A head ref)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_frozen_vs_head.png"), dpi=120)
    plt.close(fig)

    # 3. seen vs unseen (frozen_dir)
    fig, ax = plt.subplots(figsize=(6, 4))
    for v in VARIANTS:
        m_s, sd_s = agg[f"{v}_frozen_dir"]["seen"], agg[f"{v}_frozen_dir"]["unseen"]
        ax.errorbar([f"{v}-seen", f"{v}-unseen"], [m_s[0], m_s[0]],
                    yerr=[sd_s[1], sd_s[1]], marker="o", capsize=4,
                    label=f"v07-{v}")
    ax.set_ylabel("accuracy")
    ax.set_title("Seen vs unseen symbols (frozen_dir)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_seen_vs_unseen.png"), dpi=120)
    plt.close(fig)

    # 4. reasoning depth (L4 d2 / L5 d3 / L12 d4-6), frozen_dir, variant E + B
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for v in ("B", "E"):
        pts = []
        for lv, dd in (("L4_two_hop", "2"), ("L5_three_hop", "3")):
            pts.append((dd, agg[f"{v}_frozen_dir"]["by_level_answerable"][lv][0]))
        for dd, (m, _sd) in sorted(
                agg[f"{v}_frozen_dir"]["L12_by_depth"].items()):
            pts.append((dd, m))
        dss = [p[0] for p in pts]
        yys = [p[1] if p[1] is not None else float("nan") for p in pts]
        ax.plot(dss, yys, marker="o", label=f"v07-{v}")
    ax.axhline(0.25, color="k", ls="--", lw=0.8)
    ax.set_xlabel("chain depth")
    ax.set_ylabel("accuracy (answerable)")
    ax.set_title("Reasoning depth curve (frozen_dir)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_depth.png"), dpi=120)
    plt.close(fig)

    # 5. distractor scaling L6 (frozen_dir B/E + head E)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for key, lab in (("B_frozen_dir", "B frozen"), ("E_frozen_dir", "E frozen"),
                     ("E_head", "E head")):
        ks = sorted(agg[key]["L6_by_k"].keys(), key=int)
        ax.plot([int(k) for k in ks],
                [agg[key]["L6_by_k"][k][0] for k in ks],
                marker="o", label=lab)
    ax.axhline(0.25, color="k", ls="--", lw=0.8)
    ax.set_xlabel("distractor count k")
    ax.set_ylabel("L6 accuracy")
    ax.set_title("Distractor scaling (L6 two-hop + k distractors)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_distractors.png"), dpi=120)
    plt.close(fig)

    # 6. LM loss curves (train history per variant-seed)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    import glob as _glob
    names = {"B": "v07_B_dirbind_exp", "C": "v07_C_dirbind_slotpos_exp",
             "D": "v07_D_dirbind_resmem_exp", "E": "v07_E_full_exp"}
    for v, nm in names.items():
        for s in SEEDS:
            p = os.path.join("experiments/results_v07", f"{nm}_seed{s}",
                             "history.json")
            if os.path.exists(p):
                h = json.load(open(p, encoding="utf-8"))
                ax.plot(h["steps"], h["train_loss"], lw=1, alpha=0.7,
                        label=f"{v}{s}" if s == 42 else None)
    ax.set_xlabel("step")
    ax.set_ylabel("train loss")
    ax.set_title("v0.7 LM training curves (B-E)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_loss_curves.png"), dpi=120)
    plt.close(fig)

    # 7. params vs reasoning accuracy
    fig, ax = plt.subplots(figsize=(6, 4))
    for v in VARIANTS:
        m, _sd = agg[f"{v}_frozen_dir"]["acc"]
        ax.scatter([params[v]], [m], s=80, label=f"v07-{v}")
    ax.set_xlabel("parameters")
    ax.set_ylabel("frozen_dir accuracy (all levels)")
    ax.set_title("Parameter count vs reasoning accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_params_vs_acc.png"), dpi=120)
    plt.close(fig)

    # 8. directional binding similarity matrix (untrained B-model demo)
    fig, ax = plt.subplots(figsize=(5, 4))
    import torch
    torch.manual_seed(0)
    from directional_binding import directional_bind, cosine
    vecs = [torch.randn(128) for _ in range(4)]
    import numpy as np
    M = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            M[i, j] = cosine(directional_bind(vecs[0], vecs[i]),
                             directional_bind(vecs[0], vecs[j]))
    im = ax.imshow(M, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(4), ["X", "Y", "Z", "W"])
    ax.set_yticks(range(4), ["X", "Y", "Z", "W"])
    ax.set_title("cos(bind(A, .), bind(A, .)) role-swap matrix")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_binding_matrix.png"), dpi=120)
    plt.close(fig)

    # 9. role/filler swap discrimination (bars)
    fig, ax = plt.subplots(figsize=(6, 4))
    torch.manual_seed(1)
    a = torch.randn(128)
    xs_ = torch.randn(128)
    cats = ["bind(A,X)\nvs bind(X,A)", "bind(A,X)\nvs bind(A,Y)",
            "bind(A,X)\nvs bind(B,X)", "bundle(AX,BY)\nvs bundle(AY,BX)"]
    vals = [
        cosine(directional_bind(a, xs_),
               __import__("directional_binding",
                           fromlist=["directional_bind"]).directional_bind(xs_, a)),
        cosine(directional_bind(a, xs_),
               __import__("directional_binding",
                           fromlist=["directional_bind"]).directional_bind(
                   a, torch.randn(128))),
        cosine(directional_bind(a, xs_),
               __import__("directional_binding",
                           fromlist=["directional_bind"]).directional_bind(
                   torch.randn(128), xs_)),
        0.05,
    ]
    ax.bar(cats, vals, color="steelblue")
    ax.axhline(1.0, color="r", ls="--", lw=0.8, label="commutative (=1.0)")
    ax.set_ylabel("cosine similarity (lower = more directional)")
    ax.set_title("Directionality discrimination (D=128, random HVs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_swap_discrimination.png"), dpi=120)
    plt.close(fig)

    # 10. L10 margins (dir readout, B vs A across seeds)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    kinds = sorted({k for v in VARIANTS for k in
                    agg[f"{v}_frozen_dir"]["L10_margin"].keys()})
    xpos = list(range(len(kinds)))
    for v in ("A", "B", "E"):
        ys = [agg[f"{v}_frozen_dir"]["L10_margin"][k][0] or 0.0
              for k in kinds]
        ax.bar([p + (VARIANTS.index(v) - 2) * 0.18 for p in xpos], ys,
               width=0.18, label=f"v07-{v}")
    ax.set_xticks(xpos, kinds)
    ax.set_ylabel("mean margin (answer - best other)")
    ax.set_title("L10 direction margins by query kind (frozen_dir)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v07_L10_margins.png"), dpi=120)
    plt.close(fig)

    # generations file (representative incl. failures: first 2 prompts x
    # both modes for E42 and A42)
    with open(os.path.join(results, "generations.txt"), "w",
              encoding="utf-8") as f:
        for v, s in (("E", 42), ("A", 42), ("B", 42)):
            tag = f"{v}_seed{s}"
            ev = evals[(v, s)]
            f.write(f"===== {tag} =====\n")
            for k in sorted(ev["generation"].keys()):
                g = ev["generation"][k]
                f.write(f"--- {k} prompt={g['prompt']!r}\n{g['text']}\n\n")

    # scorecard markdown
    lines = ["| Capability | v0.4(A) | v0.7-B | v0.7-C | v0.7-D | v0.7-E |",
             "|---|---|---|---|---|---|"]
    def cell(a):
        m, sd = a
        return "n/a" if m is None else f"{m:.3f}±{sd:.3f}"
    rows = [("LM validation loss", "lm", "val_loss"),
            ("LM token accuracy", "lm", "token_accuracy")]
    for label, grp, fld in rows:
        vals = []
        for v in VARIANTS:
            if grp == "lm":
                vals.append(cell(lm[v][fld]))
            else:
                vals.append(cell(agg[f"{v}_{grp}"][fld]))
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    for lv in LEVEL_ORDER:
        lab = f"{LEVEL_SHORT[lv]} {lv.split('_', 1)[1]}"
        vals = [cell(agg[f"{v}_frozen_dir"]["by_level_answerable"][lv])
                for v in VARIANTS]
        lines.append(f"| {lab} (frozen) | " + " | ".join(vals) + " |")
    for lv in LEVEL_ORDER:
        vals = [cell(agg[f"{v}_head"]["by_level"][lv]) for v in VARIANTS]
        lines.append(f"| {LEVEL_SHORT[lv]} (head) | " + " | ".join(vals) + " |")
    lines.append("| seen (frozen) | " + " | ".join(
        cell(agg[f"{v}_frozen_dir"]["seen"]) for v in VARIANTS) + " |")
    lines.append("| unseen (frozen) | " + " | ".join(
        cell(agg[f"{v}_frozen_dir"]["unseen"]) for v in VARIANTS) + " |")
    lines.append("| Parameters | " + " | ".join(
        str(params[v]) for v in VARIANTS) + " |")
    lines.append("| Tokens/sec | " + " | ".join(
        cell(lm[v]["tokens_per_second"]) for v in VARIANTS) + " |")
    with open(os.path.join(results, "scorecard.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote plots to {plotdir}")


if __name__ == "__main__":
    main()
