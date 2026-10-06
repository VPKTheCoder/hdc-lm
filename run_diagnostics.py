"""Intelligence-diagnostics runner (HDC-LM v0.3, Phases 7-10).

Loads the trained v0.2 full-HDC checkpoints (seeds 42/43/44), runs the
controlled diagnostic suite (diagnostics_data.py) plus the v0.2 synthetic
reasoning items through the staged forward pass, and writes:

  experiments/results/diagnostics/diagnostics_seed{seed}.json
  experiments/results/diagnostics/diagnostics_summary.json
  experiments/results/diagnostics/plots/*.png

Representation extracted per item: last prompt position of each stage in
STAGES (no latent metadata is ever fed to the model; metadata is used only
to label probes after the fact).

Statistics: per-seed values + mean + population SD + sample counts.
No significance claims (n=3). Probe train/test splits are disjoint by
construction (even/odd indices); held-out probes train on seen entities
and test on novel entities.

Usage:
  python run_diagnostics.py [--seeds 42,43,44] [--results experiments/results/diagnostics]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

STAGES = ["token_hv",
          "block0.position_hv", "block0.bound_hv", "block0.trace",
          "block1.trace", "block1.memory_output", "block1.residual",
          "final_normed"]


def load_trained(seed: int, device):
    from model import build_model_from_config
    from tokenizer import CharTokenizer
    from utils import load_checkpoint
    import yaml
    rdir = os.path.join("experiments", "results",
                        f"full_hdc_baseline_seed{seed}")
    cfg = yaml.safe_load(open(os.path.join(rdir, "config.yaml"),
                              encoding="utf-8"))
    ckpt = torch.load(os.path.join(rdir, "checkpoint.pt"), map_location="cpu",
                      weights_only=False)
    tok_path = ckpt.get("tokenizer_path") or os.path.join("data", "synthetic",
                                                          "tokenizer.json")
    tok = CharTokenizer.load(tok_path)
    model = build_model_from_config(cfg, tok.vocab_size)
    load_checkpoint(os.path.join(rdir, "checkpoint.pt"), model)
    model.to(device).eval()
    return model, tok, cfg


@torch.no_grad()
def stage_vectors(model, tok, prompt: str, device, stages=STAGES) -> dict:
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, all_stages = model(x, return_diagnostics=True)
    out = {}
    for s in stages:
        v = all_stages[s]
        out[s] = v[0, -1, :].detach().cpu().float()
    return out


def encode_labels(strs: list) -> tuple[list[int], dict]:
    classes = sorted(set(strs))
    cidx = {c: k for k, c in enumerate(classes)}
    return [cidx[s] for s in strs], cidx


def split_stratified(labels: list) -> tuple[list[int], list[int]]:
    """Per-class even/odd split: every class appears in train AND test.

    (A naive global even/odd split can put disjoint label sets on each side
    when generation order cycles with the label -- e.g. relation items.)
    Falls back to global even/odd for singleton classes.
    """
    from collections import defaultdict
    by_class: dict = defaultdict(list)
    for i, lab in enumerate(labels):
        by_class[lab].append(i)
    tr, te = [], []
    for lab, idx in by_class.items():
        if len(idx) >= 2:
            tr.extend(idx[0::2])
            te.extend(idx[1::2])
        else:
            tr.extend(idx)
    if not te:  # all singletons: duplicate train as test is invalid; keep empty
        pass
    return sorted(tr), sorted(te)


def split_even_odd(n: int):
    tr = [i for i in range(n) if i % 2 == 0]
    te = [i for i in range(n) if i % 2 == 1]
    return tr, te


def probe_task(vecs_by_stage: dict[str, list], labels: list[str],
               name: str) -> dict:
    """Stratified-split centroid + linear-ridge probe accuracy per stage."""
    from probes import (centroid_nn_accuracy, ridge_probe_accuracy,
                        check_disjoint, pairwise_discrimination)
    import torch as _t
    n = len(labels)
    tr, te = split_stratified(labels)
    check_disjoint(tr, te)
    y, classes = encode_labels(labels)
    out = {"task": name, "n": n, "n_classes": len(classes),
           "n_train": len(tr), "n_test": len(te), "by_stage": {}}
    for s, vecs in vecs_by_stage.items():
        X = _t.stack(vecs)
        yt = _t.tensor([y[i] for i in tr])
        ye = _t.tensor([y[i] for i in te])
        c = centroid_nn_accuracy(X[tr], yt, X[te], ye)
        r = ridge_probe_accuracy(X[tr], yt, X[te], ye)
        d = pairwise_discrimination(X, y)
        out["by_stage"][s] = {"centroid": round(c["accuracy"], 4),
                              "ridge": round(r["accuracy"], 4),
                              "chance": round(c["chance"], 4),
                              "pairwise_auc": d["auc_pairwise"],
                              "mean_same_cos": d["mean_same"],
                              "mean_diff_cos": d["mean_diff"]}
    return out


def probe_heldout(vecs_by_stage: dict[str, list], labels: list[str],
                  seen_mask: list[bool], name: str) -> dict:
    """Train probe on seen entities, test on novel entities (held-out).

    Note: test classes never appear in train by construction, so centroid
    classification is expected to be ~0 -- the informative held-out metric
    is ``pairwise_auc`` computed on the novel subset alone (can the
    representation tell two held-out entities apart?).
    """
    from probes import (centroid_nn_accuracy, ridge_probe_accuracy,
                        pairwise_discrimination)
    import torch as _t
    y, _ = encode_labels(labels)
    tr = [i for i, m in enumerate(seen_mask) if m]
    te = [i for i, m in enumerate(seen_mask) if not m]
    out = {"task": name, "n_train": len(tr), "n_test": len(te),
           "by_stage": {}}
    if not tr or not te:
        return out
    for s, vecs in vecs_by_stage.items():
        X = _t.stack(vecs)
        yt, ye = _t.tensor([y[i] for i in tr]), _t.tensor([y[i] for i in te])
        c = centroid_nn_accuracy(X[tr], yt, X[te], ye)
        r = ridge_probe_accuracy(X[tr], yt, X[te], ye)
        d = pairwise_discrimination(X[te], [y[i] for i in te])
        out["by_stage"][s] = {"centroid": round(c["accuracy"], 4),
                              "ridge": round(r["accuracy"], 4),
                              "chance": round(c["chance"], 4),
                              "novel_pairwise_auc": d["auc_pairwise"],
                              "novel_mean_same_cos": d["mean_same"],
                              "novel_mean_diff_cos": d["mean_diff"]}
    return out


def collect_suite(model, tok, items: list[dict], device) -> dict[str, list]:
    from reason_eval import build_prompt
    vecs: dict[str, list] = {s: [] for s in STAGES}
    for it in items:
        sv = stage_vectors(model, tok, build_prompt(it), device)
        for s in STAGES:
            vecs[s].append(sv[s])
    return vecs


def run_seed(seed: int, diag_items: list[dict], device, out_dir: str) -> dict:
    import interventions as IV
    from preservation import separability
    from reason_eval import build_prompt
    import torch as _t
    model, tok, _ = load_trained(seed, device)
    ctx = 128
    res: dict = {"seed": seed}

    by_suite: dict[str, list[dict]] = {}
    for it in diag_items:
        by_suite.setdefault(it["suite"], []).append(it)

    # ---- A. token identity (entity probe, seen split + held-out) ----
    vecs = collect_suite(model, tok, by_suite["token_identity"], device)
    labs = [it["metadata"]["target"] for it in by_suite["token_identity"]]
    seen_m = [it["metadata"]["seen"] for it in by_suite["token_identity"]]
    res["A_entity"] = probe_task(vecs, labs, "A_token_identity")
    res["A_entity_heldout"] = probe_heldout(vecs, labs, seen_m,
                                           "A_token_identity_heldout")

    # ---- B. binding (entity / role / joint probes) ----
    vecs = collect_suite(model, tok, by_suite["binding"], device)
    bmeta = [it["metadata"] for it in by_suite["binding"]]
    res["B_entity"] = probe_task(
        vecs, [m["target_entity"] for m in bmeta], "B_entity")
    res["B_role"] = probe_task(
        vecs, [m["target_role"] for m in bmeta], "B_role")
    res["B_joint"] = probe_task(
        vecs, [m["target_entity"] + "|" + m["target_role"] for m in bmeta],
        "B_joint")

    # ---- C. order (answer-entity probe + flipped-pair similarity) ----
    vecs = collect_suite(model, tok, by_suite["order"], device)
    orders = by_suite["order"]
    res["C_answer"] = probe_task(
        vecs, [it["answer"] for it in orders], "C_answer_entity")
    # flipped-pair similarity: same entities/tokens, different order/relation.
    # Pairs share pair_id; low cosine => the distinction is preserved.
    def flipped_cosine(items: list[dict]) -> dict:
        from collections import defaultdict
        from reason_eval import build_prompt as _bp
        groups: dict = defaultdict(list)
        for it in items:
            pid = it.get("metadata", {}).get("pair_id")
            if pid:
                groups[pid].append(it)
        cos = {s: [] for s in STAGES}
        cos_same_len = {s: [] for s in STAGES}
        n_pairs, n_same_len = 0, 0
        for pid, g in groups.items():
            if len(g) != 2:
                continue
            pa, pb = _bp(g[0]), _bp(g[1])
            same_len = len(pa) == len(pb)
            va = stage_vectors(model, tok, pa, device)
            vb = stage_vectors(model, tok, pb, device)
            for s in STAGES:
                c = round(float(_t.nn.functional.cosine_similarity(
                    va[s], vb[s], dim=0).item()), 6)
                cos[s].append(c)
                if same_len:
                    cos_same_len[s].append(c)
            n_pairs += 1
            n_same_len += int(same_len)
        mean = lambda v: (round(sum(v) / len(v), 6) if v else None)
        return {s: mean(v) for s, v in cos.items()} | {
            "n_pairs": n_pairs,
            "same_len": {s: mean(v) for s, v in cos_same_len.items()},
            "n_same_len": n_same_len}

    res["C_flipped_cosine"] = flipped_cosine(
        [it for it in orders if it["metadata"].get("variant") == "pair"])
    res["C_triple_flipped_cosine"] = flipped_cosine(
        [it for it in orders if it["metadata"].get("variant") == "triple"])
    res["E_flipped_cosine"] = flipped_cosine(by_suite["relation"])

    # ---- D. recency (target probe by distance) ----
    rec = by_suite["recency"]
    vecs = collect_suite(model, tok, rec, device)
    res["D_target"] = probe_task(
        vecs, [it["answer"] for it in rec], "D_target_entity")
    by_dist: dict = {}
    for d in sorted({it["metadata"]["distance"] for it in rec}):
        sub = [it for it in rec if it["metadata"]["distance"] == d]
        sv = collect_suite(model, tok, sub, device)
        by_dist[str(d)] = probe_task(
            sv, [it["answer"] for it in sub], f"D_dist{d}")
    res["D_by_distance"] = by_dist

    # ---- E. relation ----
    vecs = collect_suite(model, tok, by_suite["relation"], device)
    res["E_relation"] = probe_task(
        vecs, [it["metadata"]["relation"] for it in by_suite["relation"]],
        "E_relation")
    # same-length-only control (above vs below): removes T/length confound.
    # A pair has same length iff both prompts encode to equal length.
    from collections import defaultdict
    from reason_eval import build_prompt as _bp2
    _groups: dict = defaultdict(list)
    for it in by_suite["relation"]:
        _groups[it["metadata"]["pair_id"]].append(it)
    _same = [it for pid, g in _groups.items() if len(g) == 2
             and len(tok.encode(_bp2(g[0]))) == len(tok.encode(_bp2(g[1])))
             for it in g]
    if len(_same) >= 4:
        _sv = collect_suite(model, tok, _same, device)
        res["E_relation_samelen"] = probe_task(
            _sv, [it["metadata"]["relation"] for it in _same],
            "E_relation_samelen")
    else:
        res["E_relation_samelen"] = {"task": "E_relation_samelen",
                                    "n": len(_same), "note": "too few"}

    # ---- F+G. compositional + multihop (final + intermediate probes) ----
    comp = by_suite["compositional"]
    vecs = collect_suite(model, tok, comp, device)
    res["F_final"] = probe_task(
        vecs, [it["metadata"]["final"] for it in comp], "F_final")
    res["F_intermediate"] = probe_task(
        vecs, [it["metadata"]["intermediates"][0] for it in comp],
        "F_intermediate")
    mh = by_suite["multihop"]
    by_depth: dict = {}
    for d in (1, 2, 3, 4):
        sub = [it for it in mh if it["metadata"]["depth"] == d]
        sv = collect_suite(model, tok, sub, device)
        by_depth[str(d)] = {
            "final": probe_task(sv, [it["metadata"]["final"] for it in sub],
                                f"G_d{d}_final"),
            "hop1": probe_task(sv, [it["metadata"]["hop1"] for it in sub],
                               f"G_d{d}_hop1"),
            "n": len(sub),
        }
    res["G_by_depth"] = by_depth

    # ---- Preservation: diff-entity same-context separation ----
    tok_items = by_suite["token_identity"][:16]
    tv = collect_suite(model, tok, tok_items, device)
    labs = [it["metadata"]["target"] for it in tok_items]
    res["P_entity_separation"] = {}
    for s in STAGES:
        res["P_entity_separation"][s] = separability(_t.stack(tv[s]), labs)
    # small similarity matrices for heatmap plotting (8 items, 2 stages)
    from probes import cosine_similarity_matrix
    sim_items = by_suite["token_identity"][:8]
    sim_vecs = collect_suite(model, tok, sim_items, device)
    res["P_sim_matrices"] = {
        s: [[round(float(x), 3) for x in row]
            for row in cosine_similarity_matrix(_t.stack(sim_vecs[s])).tolist()]
        for s in ("token_hv", "final_normed")}
    res["P_sim_labels"] = [it["metadata"]["target"] for it in sim_items]

    # ---- Interventions (subset): entity-swap, order-flip, zero-memory,
    #        remove-recurrence ----
    iv_recs: dict[str, list] = {}
    pairs = [(by_suite["token_identity"][i], by_suite["token_identity"][i + 1])
             for i in range(0, min(12, len(by_suite["token_identity"]) - 1), 2)]
    for stage in ["block0.trace", "block1.trace", "block1.memory_output",
                  "block1.residual", "final_normed"]:
        recs = [IV.run_intervention(model, tok, a, {}, device,
                                    context_length=ctx, donor_item=b,
                                    stage_filter=stage)
                for a, b in pairs]
        iv_recs[f"entity_swap@{stage}"] = {
            "switch_rate": round(sum(r["switched"] for r in recs) / len(recs), 4),
            "n": len(recs),
            "mean_abs_nll_delta_answer": round(
                sum(abs(r["nll_delta"][r["answer"]]) for r in recs) / len(recs), 4),
        }
    for name, iv in [("zero_memory_b1", IV.zero_stage("block1.memory_output")),
                     ("zero_trace_b1", IV.zero_stage("block1.trace")),
                     ("no_recurrence_b0", IV.remove_recurrence(0)),
                     ("no_recurrence_b1", IV.remove_recurrence(1))]:
        recs = [IV.run_intervention(model, tok, a, iv, device,
                                    context_length=ctx)
                for a, _ in pairs]
        iv_recs[name] = {
            "switch_rate": round(sum(r["switched"] for r in recs) / len(recs), 4),
            "n": len(recs),
            "mean_abs_nll_delta_answer": round(
                sum(abs(r["nll_delta"][r["answer"]]) for r in recs) / len(recs), 4),
        }
    res["interventions"] = iv_recs

    # ---- Reasoning-specific: staged reps for v0.2 synthetic eval items ----
    # Reuse saved per-item correctness (no rescoring); add recoverability of
    # the queried structure from the final representation + success contrast.
    synth_items = json.load(open(os.path.join("data", "synthetic", "eval.json"),
                                 encoding="utf-8"))
    ev = json.load(open(os.path.join(
        "experiments", "results", f"full_hdc_baseline_seed{seed}",
        "evaluation.json"), encoding="utf-8"))
    corr = {r["id"]: r["correct"] for r in ev["items"]}
    # sample for speed: all multihop (160) + 80 others
    mh_items = [it for it in synth_items if it["task"] == "multihop"]
    other = [it for it in synth_items if it["task"] != "multihop"][:80]
    sample = mh_items + other
    fin, hop1_ok, fin_ok, succ, fail = [], [], [], [], []
    for it in sample:
        sv = stage_vectors(model, tok, build_prompt(it), device)
        fin.append(sv["final_normed"])
        ok = bool(corr.get(it["id"], False))
        (succ if ok else fail).append(sv["final_normed"])
    res["R_sample"] = {"n": len(sample),
                       "n_success": len(succ), "n_fail": len(fail)}
    if succ and fail:
        import torch.nn.functional as _F
        S = _t.stack(succ)
        F_ = _t.stack(fail)
        Sn = S / (S.norm(dim=1, keepdim=True) + 1e-8)
        Fn = F_ / (F_.norm(dim=1, keepdim=True) + 1e-8)
        res["R_success_fail"] = {
            "mean_within_success_cos": round(
                float((Sn @ Sn.T).mean().item()), 4),
            "mean_within_fail_cos": round(
                float((Fn @ Fn.T).mean().item()), 4),
            "mean_success_fail_cos": round(
                float((Sn @ Fn.T).mean().item()), 4),
        }
    # per-depth correctness carried over from v0.2 eval (reference)
    res["R_v02_metrics"] = ev["metrics"]

    with open(os.path.join(out_dir, f"diagnostics_seed{seed}.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return res


def summarize(per_seed: list[dict]) -> dict:
    """Mean + population SD across seeds for key scalar series."""
    import statistics as _st
    keys = ["A_entity", "B_entity", "B_role", "B_joint", "C_answer",
            "D_target", "E_relation", "E_relation_samelen",
            "F_final", "F_intermediate"]
    out: dict = {"seeds": [r["seed"] for r in per_seed]}
    for k in keys:
        if not per_seed or "by_stage" not in per_seed[0].get(k, {}):
            out[k + ".centroid"] = {"note": "missing/too-few"}
            continue
        for probe in ("centroid", "ridge"):
            series = {s: [] for s in STAGES}
            for r in per_seed:
                for s in STAGES:
                    series[s].append(r[k]["by_stage"][s][probe])
            out[f"{k}.{probe}"] = {
                s: {"mean": round(sum(v) / len(v), 4),
                    "sd": round(_st.pstdev(v), 4) if len(v) > 1 else 0.0,
                    "per_seed": [round(x, 4) for x in v], "n_seeds": len(v)}
                for s, v in series.items()}
    for d in ("1", "2", "3", "4"):
        for part in ("final", "hop1"):
            for probe in ("centroid",):
                series = {s: [] for s in STAGES}
                for r in per_seed:
                    for s in STAGES:
                        series[s].append(
                            r["G_by_depth"][d][part]["by_stage"][s][probe])
                out[f"G_d{d}_{part}.{probe}"] = {
                    s: {"mean": round(sum(v) / len(v), 4),
                        "sd": round(_st.pstdev(v), 4) if len(v) > 1 else 0.0,
                        "per_seed": [round(x, 4) for x in v]}
                    for s, v in series.items()}
    ivkeys = set()
    for r in per_seed:
        ivkeys.update(r["interventions"].keys())
    for k in sorted(ivkeys):
        vals = [r["interventions"][k]["switch_rate"] for r in per_seed]
        out[f"IV.{k}"] = {"mean": round(sum(vals) / len(vals), 4),
                          "sd": round(_st.pstdev(vals), 4) if len(vals) > 1 else 0.0,
                          "per_seed": vals}
    return out


def plots(summary: dict, per_seed: list[dict], plot_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(plot_dir, exist_ok=True)
    short = [s.replace("block", "b").replace(".memory_output", ".mem")
             .replace(".position_hv", ".pos").replace("final_normed", "final")
             .replace("token_hv", "tok") for s in STAGES]

    def stage_curve(ax, key, label):
        d = summary[key]
        ax.errorbar(range(len(STAGES)), [d[s]["mean"] for s in STAGES],
                    yerr=[d[s]["sd"] for s in STAGES], marker="o",
                    label=label, capsize=2)

    fig, ax = plt.subplots(figsize=(9, 4))
    for k, lab in [("A_entity.centroid", "entity (A)"),
                   ("B_role.centroid", "role (B)"),
                   ("E_relation.centroid", "relation (E)"),
                   ("C_answer.centroid", "order-answer (C)")]:
        stage_curve(ax, k, lab)
    ax.set_xticks(range(len(STAGES)), short, rotation=20, fontsize=7)
    ax.set(title="Probe accuracy by stage (centroid, even/odd split)",
           ylabel="accuracy")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "probe_by_stage.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    for k, lab in [("F_final.centroid", "2-hop final (F)"),
                   ("F_intermediate.centroid", "2-hop intermediate (F)"),
                   ("G_d4_final.centroid", "4-hop final (G)"),
                   ("G_d4_hop1.centroid", "4-hop hop1 (G)")]:
        stage_curve(ax, k, lab)
    ax.set_xticks(range(len(STAGES)), short, rotation=20, fontsize=7)
    ax.set(title="Multihop information retention by stage", ylabel="accuracy")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "multihop_retention.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    r0 = per_seed[0]["D_by_distance"]
    for d in sorted(r0):
        vals = [r0[d]["by_stage"][s]["centroid"] for s in STAGES]
        ax.plot(range(len(STAGES)), vals, marker="o",
                label=f"distance {d} (seed{per_seed[0]['seed']})")
    ax.set_xticks(range(len(STAGES)), short, rotation=20, fontsize=7)
    ax.set(title="Recency retention vs stage (seed %d)" % per_seed[0]["seed"],
           ylabel="target-entity probe acc")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "retention_vs_distance.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ivs = sorted(k for k in summary if k.startswith("IV."))
    means = [summary[k]["mean"] for k in ivs]
    sds = [summary[k]["sd"] for k in ivs]
    lab = [k[3:].replace("entity_swap@", "swap:").replace("block", "b")
           for k in ivs]
    ax.bar(range(len(ivs)), means, yerr=sds, capsize=2)
    ax.set_xticks(range(len(ivs)), lab, rotation=25, fontsize=7)
    ax.set(title="Intervention switch rate (mean +- SD over seeds)",
           ylabel="prediction switch rate")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "intervention_sensitivity.png"), dpi=120)
    plt.close(fig)

    # similarity heatmaps: same 8 token-identity items at tok vs final (seed 0)
    labels = per_seed[0]["P_sim_labels"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axi, s in zip(axes, ["token_hv", "final_normed"]):
        mat = per_seed[0]["P_sim_matrices"][s]
        im = axi.imshow(mat, vmin=-1, vmax=1, cmap="coolwarm")
        axi.set_title(f"cosine similarity ({s}, seed {per_seed[0]['seed']})")
        axi.set_xticks(range(len(labels)), labels, rotation=45, fontsize=7)
        axi.set_yticks(range(len(labels)), labels, fontsize=7)
        for i in range(len(labels)):
            for j in range(len(labels)):
                axi.text(j, i, f"{mat[i][j]:.2f}", ha="center",
                         va="center", fontsize=6)
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(os.path.join(plot_dir, "similarity_matrices.png"), dpi=120)
    plt.close(fig)
    print(f"plots written to {plot_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--results", default="experiments/results/diagnostics")
    ap.add_argument("--diag-seed", type=int, default=7)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    from utils import select_device
    import diagnostics_data as DD
    device = select_device(args.device)
    os.makedirs(args.results, exist_ok=True)
    diag_items = DD.generate_all(args.diag_seed)
    DD.save_suite(diag_items, os.path.join(args.results, "diagnostic_suite.json"))
    seeds = [int(s) for s in args.seeds.split(",")]
    per_seed = [run_seed(s, diag_items, device, args.results) for s in seeds]
    summary = summarize(per_seed)
    with open(os.path.join(args.results, "diagnostics_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    plots(summary, per_seed, os.path.join(args.results, "plots"))
    print(f"diagnostics complete for seeds {seeds}")


if __name__ == "__main__":
    main()
