"""Lightweight plots for v0.2 results (matplotlib, saved PNGs, no dashboard).

Usage: python experiments/visualize.py [--results experiments/results]
Plots -> <results>/plots/: loss_curves, accuracy_by_depth, ablation_compare,
seen_vs_unseen, speed_vs_config.
"""

import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_summary(results: str) -> list[dict]:
    path = os.path.join(results, "summary.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(rows: list[dict], key: str):
    vals = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    return (sum(vals) / len(vals)) if vals else None


def plot_loss_curves(results: str, plots: str) -> None:
    fig, ax = plt.subplots()
    found = False
    for hist_path in sorted(glob.glob(os.path.join(results, "*", "history.json"))):
        label = os.path.basename(os.path.dirname(hist_path))
        h = json.load(open(hist_path, encoding="utf-8"))
        ax.plot(h["steps"], h["train_loss"], label=label, linewidth=1)
        found = True
    ax.set(xlabel="step", ylabel="train loss", title="Train loss vs steps")
    if found:
        ax.legend(fontsize=6)
    fig.savefig(os.path.join(plots, "loss_curves.png"), dpi=120)
    plt.close(fig)


def plot_accuracy_by_depth(rows: list[dict], plots: str) -> None:
    ablations = sorted({r["ablation"] for r in rows})
    depths = ["one_hop_accuracy", "two_hop_accuracy",
              "three_hop_accuracy", "four_hop_accuracy"]
    fig, ax = plt.subplots()
    x = range(1, 5)
    for ab in ablations:
        vals = [mean([r for r in rows if r["ablation"] == ab], d) for d in depths]
        ax.plot(x, vals, marker="o", label=ab)
    ax.set(xlabel="reasoning depth", ylabel="accuracy",
           title="Accuracy vs reasoning depth", xticks=[1, 2, 3, 4])
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(plots, "accuracy_by_depth.png"), dpi=120)
    plt.close(fig)


def _bar(ax, labels, vals, title, ylabel):
    vals = [v if v is not None else 0.0 for v in vals]
    ax.bar(labels, vals)
    ax.set(title=title, ylabel=ylabel)
    ax.tick_params(axis="x", labelrotation=25, labelsize=7)


def plot_ablation_compare(rows: list[dict], plots: str) -> None:
    ablations = sorted({r["ablation"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    _bar(axes[0], ablations, [mean([r for r in rows if r["ablation"] == ab], "accuracy")
                              for ab in ablations],
         "Overall reasoning accuracy", "accuracy")
    _bar(axes[1], ablations, [mean([r for r in rows if r["ablation"] == ab], "validation_loss")
                              for ab in ablations],
         "Validation loss", "loss")
    fig.tight_layout()
    fig.savefig(os.path.join(plots, "ablation_compare.png"), dpi=120)
    plt.close(fig)


def plot_seen_unseen(rows: list[dict], plots: str) -> None:
    ablations = sorted({r["ablation"] for r in rows})
    seen = [mean([r for r in rows if r["ablation"] == ab], "seen_accuracy")
            for ab in ablations]
    unseen = [mean([r for r in rows if r["ablation"] == ab], "unseen_accuracy")
              for ab in ablations]
    x = range(len(ablations))
    fig, ax = plt.subplots()
    ax.bar([i - 0.2 for i in x], [v or 0 for v in seen], width=0.4, label="seen")
    ax.bar([i + 0.2 for i in x], [v or 0 for v in unseen], width=0.4, label="unseen")
    ax.set(title="Seen vs unseen accuracy", xticks=list(x), xticklabels=ablations)
    ax.tick_params(axis="x", labelrotation=25, labelsize=7)
    ax.legend()
    fig.savefig(os.path.join(plots, "seen_vs_unseen.png"), dpi=120)
    plt.close(fig)


def plot_speed(rows: list[dict], plots: str) -> None:
    ablations = sorted({r["ablation"] for r in rows})
    fig, ax = plt.subplots()
    _bar(ax, ablations, [mean([r for r in rows if r["ablation"] == ab], "tokens_per_second")
                         for ab in ablations],
         "Training speed", "tokens/sec")
    fig.savefig(os.path.join(plots, "speed_vs_config.png"), dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results")
    args = ap.parse_args()
    plots = os.path.join(args.results, "plots")
    os.makedirs(plots, exist_ok=True)
    rows = read_summary(args.results)
    plot_loss_curves(args.results, plots)
    if rows:
        plot_accuracy_by_depth(rows, plots)
        plot_ablation_compare(rows, plots)
        plot_seen_unseen(rows, plots)
        plot_speed(rows, plots)
    print(f"plots written to {plots} ({len(rows)} summary rows)")


if __name__ == "__main__":
    main()
