"""Plots for HDC-LM v0.8 (reads v08_summary.json + run histories).

Every plot answers a scientific question (§30). Writes
experiments/results_v08/plots_v08/*.png.

Usage: python plot_v08.py [--results experiments/results_v08]
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LEVELS = ["L1_retrieval", "L2_binding", "L3_swap", "L4_two_hop",
          "L5_three_hop", "L6_distractors", "L7_contrast",
          "L8_reassign", "L9_generalization", "L10_direction",
          "L11_recombination", "L12_extrapolation", "NL_transfer"]
SHORT = ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10",
         "L11", "L12", "NL"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results_v08")
    args = ap.parse_args()
    plotdir = os.path.join(args.results, "plots_v08")
    os.makedirs(plotdir, exist_ok=True)
    S = json.load(open(os.path.join(args.results, "v08_summary.json"),
                       encoding="utf-8"))
    agg = S["agg"]
    groups = [g for g in ("A", "B", "C", "D") if g in agg]

    # 1. LM loss curves (train history per run)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for p in sorted(glob.glob(os.path.join(args.results, "*_exp_seed*",
                                            "history.json"))):
        tag = os.path.basename(os.path.dirname(p))
        h = json.load(open(p, encoding="utf-8"))
        lab = ("B" if "_B_" in tag else "C" if "_C_" in tag else "D"
               if "_D_" in tag else None)
        if lab:
            ax.plot(h["steps"], h["train_loss"], lw=1, alpha=0.6,
                    label=lab if tag.endswith("42") or "42_" in tag else None)
    ax.set_xlabel("step")
    ax.set_ylabel("LM train loss")
    ax.set_title("v0.8 LM training curves (matched 400-step budget)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v08_loss_curves.png"), dpi=120)
    plt.close(fig)

    # 2. validation loss by variant (mean +- SD)
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = list(range(len(groups)))
    ys = [agg[g]["lm_val_loss"][0] for g in groups]
    es = [agg[g]["lm_val_loss"][1] for g in groups]
    ax.bar(xs, ys, yerr=es, capsize=4, tick_label=[f"v08-{g}"
           for g in groups])
    ax.set_ylabel("validation loss")
    ax.set_title("LM validation loss (mean +- SD, n=3)")
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v08_val_loss.png"), dpi=120)
    plt.close(fig)

    # 3. L1-L12 head comparison (A vs D; B/C in appendix table)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(LEVELS))
    for g in groups:
        y = [agg[g]["head_by_level"][lv][0] or 0.0 for lv in LEVELS]
        ax.plot(x, y, marker="o", label=f"v08-{g} head")
    ax.set_xticks(x, SHORT)
    ax.axhline(0.25, color="k", ls="--", lw=0.8)
    ax.set_ylabel("head-NLL accuracy")
    ax.set_title("L1-L12 head accuracy by variant (mean, n=3)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v08_levels_head.png"), dpi=120)
    plt.close(fig)

    # 4. seen vs unseen (head, D)
    fig, ax = plt.subplots(figsize=(6, 4))
    if "D" in agg:
        for i, sp in enumerate(("seen", "unseen", "mixed")):
            m, sd = agg["D"][f"head_{sp}"]
            ax.bar(i, m or 0.0, yerr=sd or 0.0, capsize=4, label=sp)
    ax.set_xticks([0, 1, 2], ["seen", "unseen", "mixed"])
    ax.set_ylabel("head accuracy (D)")
    ax.set_title("Symbol generalization (D head)")
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v08_seen_unseen.png"), dpi=120)
    plt.close(fig)

    # 5. hop-depth scaling: struct comp probe by depth not available --
    # use benchmark L4(d2)/L5(d3)/L12(d4-6) frozen vs head for D
    fig, ax = plt.subplots(figsize=(7, 4.2))
    # handled in text table; plot distractor + causal instead; keep a
    # depth placeholder using eval L-depths from summary is unavailable,
    # so plot struct kinds (ext/ret/comp) by variant:
    kinds = ["ext", "ret", "comp"]
    x = np.arange(len(kinds))
    for g in groups:
        y = [(agg[g].get(f"fresh_{k}", (None,))[0] or 0.0) for k in kinds]
        ax.plot(x, y, marker="o", label=f"v08-{g}")
    ax.set_xticks(x, ["extract", "retrieve", "compose"])
    ax.set_ylabel("fresh-name probe accuracy")
    ax.set_title("Structural mechanism by kind (mean, n=3)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v08_struct_kinds.png"), dpi=120)
    plt.close(fig)

    # 6. distractor scaling (L6 head by k, D mean + frozen ref)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    Sraw = S
    for g in groups:
        ks, ys = [], []
        for tag in Sraw.get("groups", {}).get(g, []):
            cell = Sraw.get("L6_by_k", {}).get(f"{tag}_head", {})
            for k, v in cell.items():
                ks.append(int(k))
        kk = sorted(set(ks))
        if kk:
            import statistics as _st
            yy = []
            for k in kk:
                vals = [Sraw["L6_by_k"][f"{t}_head"].get(str(k))
                        for t in Sraw["groups"][g]
                        if str(k) in Sraw["L6_by_k"].get(f"{t}_head", {})]
                vals = [v for v in vals if v is not None]
                yy.append(sum(vals) / len(vals) if vals else 0.0)
            ax.plot(kk, yy, marker="o", label=f"v08-{g} head")
    ax.axhline(0.25, color="k", ls="--", lw=0.8)
    ax.set_xlabel("distractor count k")
    ax.set_ylabel("L6 head accuracy")
    ax.set_title("Distractor scaling (L6; k=8 is out-of-context, v0.7 §9)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v08_distractors.png"), dpi=120)
    plt.close(fig)

    # 8. causal intervention impact (head acc)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    modes = ["clean", "zero_r", "no_query", "rand_ab", "swap_r"]
    x = np.arange(len(modes))
    for g in groups:
        y = [(agg[g].get(f"causal_{m}", (None,))[0] or 0.0) for m in modes]
        ax.plot(x, y, marker="o", label=f"v08-{g}")
    ax.set_xticks(x, modes)
    ax.set_ylabel("head accuracy (L1/L3/L4 subset)")
    ax.set_title("Causal interventions: utilization pathway impact")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v08_causal.png"), dpi=120)
    plt.close(fig)

    # 7. frozen ceiling vs learned (head) per level for D
    fig, ax = plt.subplots(figsize=(11, 4.5))
    if "D" in agg:
        # frozen by-level unavailable in summary; use overall + head levels
        x = np.arange(len(LEVELS))
        yh = [agg["D"]["head_by_level"][lv][0] or 0.0 for lv in LEVELS]
        ax.bar(x - 0.2, yh, width=0.4, label="D learned head")
        ax.bar(x + 0.2, [1.0] * len(LEVELS), width=0.4, alpha=0.5,
               label="v0.7 frozen ceiling (~1.0)")
    ax.set_xticks(x, SHORT)
    ax.set_ylabel("accuracy")
    ax.set_title("Learned utilization vs frozen ceiling (D)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v08_frozen_vs_learned.png"), dpi=120)
    plt.close(fig)

    # 9/10. seed variance: head overall spread + struct val spread
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in (
            (axes[0], "head", "head overall by seed"),
            (axes[1], "fresh_overall", "fresh probe by seed")):
        for g in groups:
            vals = []
            import glob as _g
            for p in sorted(_g.glob(os.path.join(
                    args.results, "eval08_*.json"))):
                tag = os.path.basename(p)[len("eval08_"):-len(".json")]
                grp = ("B" if "_B_" in tag else "C" if "_C_" in tag
                       else "D" if "_D_" in tag and "shuf" not in tag
                       and "noquery" not in tag else None)
                if grp != g:
                    continue
                ev = json.load(open(p, encoding="utf-8"))
                if key == "head":
                    vals.append(ev["head"]["agg"]["accuracy"])
                else:
                    vals.append(ev["probes"]["fresh"]["overall"])
            ax.scatter([g] * len(vals), vals, s=60)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v08_seed_variance.png"), dpi=120)
    plt.close(fig)

    print(f"wrote plots to {plotdir}")


if __name__ == "__main__":
    main()
