"""Plots for HDC-LM v0.9 (reads v09_summary.json + run histories).

Each plot answers one §25 question. Writes results_v09/plots_v09/*.png.

Usage: python plot_v09.py [--results experiments/results_v09]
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
    ap.add_argument("--results", default="experiments/results_v09")
    args = ap.parse_args()
    plotdir = os.path.join(args.results, "plots_v09")
    os.makedirs(plotdir, exist_ok=True)
    Sp = os.path.join(args.results, "v09_summary.json")
    S = json.load(open(Sp, encoding="utf-8")) if os.path.exists(Sp) else {
        "agg": {}, "groups": {}}
    agg = S["agg"]
    groups = [g for g in ("A", "B", "C", "D", "I", "F", "G", "H")
              if g in agg]

    # 1. training + validation loss curves
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for p in sorted(glob.glob(os.path.join(args.results, "*_exp_seed*",
                                            "history.json"))):
        tag = os.path.basename(os.path.dirname(p))
        h = json.load(open(p, encoding="utf-8"))
        lab = ("B" if "_B_" in tag else "C" if "_C_" in tag else "D"
               if "_D_" in tag and "shuf" not in tag and "noquery" not in tag
               else None)
        if lab and ("42" in tag):
            ax.plot(h["steps"], h["train_loss"], lw=1, alpha=0.7, label=lab)
    ax.set_xlabel("step")
    ax.set_ylabel("LM train loss")
    ax.set_title("v0.9 LM training curves (seed 42)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_loss_curves.png"), dpi=120)
    plt.close(fig)

    # 2. structural accuracy by training step (D42 history)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for p in sorted(glob.glob(os.path.join(args.results,
                                            "*_D_*_seed42*", "history.json"))):
        h = json.load(open(p, encoding="utf-8"))
        if "struct_val" in h and h["struct_val"]:
            st = h["steps"][::5][:len(h["struct_val"])]
            ax.plot(st, [s.get("all", 0) for s in h["struct_val"]],
                    marker="o", label="struct all")
            for k in ("ret", "comp"):
                ax.plot(st, [s.get(k, 0) for s in h["struct_val"]],
                        marker="x", label=f"struct {k}")
            break
    ax.set_xlabel("step")
    ax.set_ylabel("structural probe accuracy")
    ax.set_title("Structural learning curve (D42)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_struct_curve.png"), dpi=120)
    plt.close(fig)

    # 3. accuracy vs iteration count (K-sweep, D mean)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    if "D" in agg:
        ks = ["K1", "K2", "K3", "K4", "K6"]
        y = [(agg["D"].get(f"sweep_{k}", (None,))[0] or 0.0) for k in ks]
        ax.plot([1, 2, 3, 4, 6], y, marker="o")
    ax.set_xlabel("decoder iterations K (eval)")
    ax.set_ylabel("L3/L4/L11 head accuracy")
    ax.set_title("Accuracy vs iteration count")
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_acc_vs_K.png"), dpi=120)
    plt.close(fig)

    # 4. accuracy vs reasoning depth (L4 d2 / L5 d3 / L12 d4-6, head)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for g in groups:
        pts = []
        for lv, dd in (("L4_two_hop", "2"), ("L5_three_hop", "3")):
            v = agg[g]["head_by_level"][lv][0]
            pts.append((dd, v if v is not None else 0.0))
        depths: dict[str, list[float]] = {}
        for tag in S.get("groups", {}).get(g, []):
            cell = S.get("L12_by_depth", {}).get(f"{tag}_head", {})
            for dd, v in cell.items():
                depths.setdefault(dd, []).append(v)
        for dd in sorted(depths):
            pts.append((dd, sum(depths[dd]) / len(depths[dd])))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                label=f"{g} head")
    ax.axhline(0.25, color="k", ls="--", lw=0.8)
    ax.set_xlabel("chain depth")
    ax.set_ylabel("accuracy (answerable where applicable)")
    ax.set_title("Reasoning depth curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_depth.png"), dpi=120)
    plt.close(fig)

    # 5. seen vs unseen (head)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(3)
    for g in groups:
        y = [(agg[g].get(f"head_{sp}", (None,))[0] or 0.0)
             for sp in ("seen", "unseen", "mixed")]
        ax.plot(x, y, marker="o", label=f"{g}")
    ax.set_xticks(x, ["seen", "unseen", "mixed"])
    ax.set_ylabel("head accuracy")
    ax.set_title("Seen vs unseen entities")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_seen_unseen.png"), dpi=120)
    plt.close(fig)

    # 6. held-out composition (probe comp/comp3 by group)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(2)
    for g in groups:
        y = [(agg[g].get("probe_comp_hop0", (None,))[0] or 0.0),
             (agg[g].get("probe_comp3_hop0", (None,))[0] or 0.0)]
        ax.plot(x, y, marker="o", label=f"{g}")
    ax.set_xticks(x, ["2-hop probe", "3-hop probe"])
    ax.set_ylabel("accuracy")
    ax.set_title("Held-out composition probes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_heldout_comp.png"), dpi=120)
    plt.close(fig)

    # 7. distractor scaling (L6 head by k)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for g in groups:
        ks, yy = [], []
        for tag in S.get("groups", {}).get(g, []):
            cell = S.get("L6_by_k", {}).get(f"{tag}_head", {})
            for k, v in cell.items():
                ks.append(int(k))
        for k in sorted(set(ks)):
            vals = [S["L6_by_k"][f"{t}_head"].get(str(k))
                    for t in S["groups"][g]
                    if str(k) in S["L6_by_k"].get(f"{t}_head", {})]
            vals = [v for v in vals if v is not None]
            if vals:
                yy.append((k, sum(vals) / len(vals)))
        if yy:
            ax.plot([p[0] for p in yy], [p[1] for p in yy], marker="o",
                    label=f"{g}")
    ax.axhline(0.25, color="k", ls="--", lw=0.8)
    ax.set_xlabel("distractor count k")
    ax.set_ylabel("L6 head accuracy")
    ax.set_title("Distractor scaling (k=8 out-of-context per v0.7)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_distractors.png"), dpi=120)
    plt.close(fig)

    # 8. learned vs frozen ceiling (D head by level + ceiling bar)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(LEVELS))
    if "D" in agg:
        yh = [agg["D"]["head_by_level"][lv][0] or 0.0 for lv in LEVELS]
        ax.bar(x - 0.2, yh, width=0.4, label="D learned head")
        ax.bar(x + 0.2, [1.0] * len(LEVELS), width=0.4, alpha=0.5,
               label="frozen ceiling (~1.0)")
    ax.set_xticks(x, SHORT)
    ax.set_ylabel("accuracy")
    ax.set_title("Learned utilization vs frozen ceiling (D)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_frozen_vs_learned.png"), dpi=120)
    plt.close(fig)

    # 9. iterative vs non-iterative matched capacity (D vs I)
    fig, ax = plt.subplots(figsize=(6, 4))
    for g in ("D", "I"):
        if g in agg:
            m, sd = agg[g]["head"]
            ax.bar(g, m or 0.0, yerr=sd or 0.0, capsize=4)
    ax.set_ylabel("head accuracy")
    ax.set_title("Iterative (D, K=3) vs non-iterative (I, K=1)")
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_iter_vs_noniter.png"), dpi=120)
    plt.close(fig)

    # 10. causal intervention impact
    fig, ax = plt.subplots(figsize=(8, 4.2))
    modes = ["clean", "zero_q", "no_query", "rand_ab", "swap_q"]
    x = np.arange(len(modes))
    for g in groups:
        y = [(agg[g].get(f"causal_{m}", (None,))[0] or 0.0) for m in modes]
        ax.plot(x, y, marker="o", label=f"{g}")
    ax.set_xticks(x, modes)
    ax.set_ylabel("head accuracy (subset)")
    ax.set_title("Causal interventions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_causal.png"), dpi=120)
    plt.close(fig)

    # 11. performance vs parameter count
    fig, ax = plt.subplots(figsize=(6, 4))
    import glob as _g
    for p in sorted(_g.glob(os.path.join(args.results, "*_exp_seed42",
                                          "metrics.json"))):
        m = json.load(open(p, encoding="utf-8"))
        ax.scatter([m["parameters"]],
                   [m.get("struct_val", {}).get("all", 0)
                    if isinstance(m.get("struct_val"), dict) else 0],
                   s=80, label=m["experiment"][:14])
    ax.set_xlabel("parameters")
    ax.set_ylabel("structural probe (seed42)")
    ax.set_title("Performance vs parameter count")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_params_vs_perf.png"), dpi=120)
    plt.close(fig)

    # 12. latency vs iteration count (measured ksweep timings)
    fig, ax = plt.subplots(figsize=(6, 4))
    done = False
    for p in sorted(glob.glob(os.path.join(args.results, "eval09_*.json"))):
        ev = json.load(open(p, encoding="utf-8"))
        ks = ev.get("ksweep", {})
        if ks and all(isinstance(v, dict) for v in ks.values()):
            kk = sorted(ks, key=lambda s: int(s[1:]))
            ax.plot([int(s[1:]) for s in kk],
                    [ks[s]["sec_per_item"] * 1000 for s in kk],
                    marker="o")
            done = True
            break
    if not done:
        ax.text(0.5, 0.5, "no timing cells", ha="center")
    ax.set_xlabel("decoder iterations K (eval)")
    ax.set_ylabel("ms per benchmark item")
    ax.set_title("Latency vs iteration count")
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_latency_vs_K.png"), dpi=120)
    plt.close(fig)

    # 13. seed variance
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in ((axes[0], "head", "head overall by seed"),
                           (axes[1], "probe", "fresh probe by seed")):
        for g in groups:
            vals = []
            for p in sorted(glob.glob(os.path.join(
                    args.results, "eval09_*.json"))):
                tag = os.path.basename(p)[len("eval09_"):-len(".json")]
                import sys as _s
                _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                from analyze_v09 import group_of
                if group_of(tag) != g:
                    continue
                ev = json.load(open(p, encoding="utf-8"))
                if key == "head":
                    vals.append(ev["head"]["agg"]["accuracy"])
                else:
                    pr = ev.get("probes", {})
                    vals.append(pr.get("all_hop0",
                                       pr.get("onechar_all_hop0", 0.0)))
            ax.scatter([g] * len(vals), vals, s=60)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_seed_variance.png"), dpi=120)
    plt.close(fig)

    # 14. LM diagnostics (val loss + token acc by group)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(groups))
    y = [(agg[g]["lm_val_loss"][0] or 0.0) for g in groups]
    ax.bar(x, y, tick_label=groups)
    ax.set_ylabel("validation loss")
    ax.set_title("Ordinary LM performance by group")
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, "v09_lm.png"), dpi=120)
    plt.close(fig)

    print(f"wrote plots to {plotdir}")


if __name__ == "__main__":
    main()
