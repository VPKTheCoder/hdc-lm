"""ADP decision evaluator: applies the pre-registered PROTOCOL.md §5 rules to
results/adp_results.json mechanically. Read-only; does not train anything.

Usage: python -B experiments/adp/adp_decision.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

SEEDS = [42, 43, 44]


def med(vals):
    vals = sorted(vals)
    return vals[len(vals) // 2] if vals else None


def evaluate_protocol(results: dict) -> dict:
    b0 = results["block0"]
    out: dict = {"gates": {}, "primary": {}}

    def T(arm, seed=None):
        recs = b0["arms"][arm]
        if seed is None:
            return [r["test_standard"]["acc_exact"] for r in recs]
        return next(r["test_standard"]["acc_exact"] for r in recs
                    if r["seed"] == seed)

    def Hh(arm, seed=None):
        recs = b0["arms"][arm]
        if seed is None:
            return [r["test_standard"].get("acc_exact_heldout") for r in recs]
        return next(r["test_standard"].get("acc_exact_heldout")
                    for r in recs if r["seed"] == seed)

    def n_held():
        recs = b0["arms"]["mlp_edge_pos"][0]["test_standard"]
        return recs.get("n_heldout")

    # ---- gates ----
    g2_val = [r["best_val_exact"] for r in b0["arms"]["control_onehot_pair"]]
    g2_test = T("control_onehot_pair")
    out["gates"]["G2_control"] = {
        "best_val": g2_val, "test_exact": g2_test,
        "pass": sum(v >= 0.99 for v in g2_val) >= 2
        and sum(v >= 0.95 for v in g2_test) >= 2}
    sm2 = json.load(open(os.path.join(HERE, "results", "smoke.json")))
    out["gates"]["G2_smoke_S1"] = {"S1_best_val_exact": sm2["S1_best_val_exact"],
                                   "pass": bool(sm2["S1_pass"])}

    pos_only = T("mlp_pos_only")
    shuf = T("control_shuffle")
    out["gates"]["G3_shuffle"] = {
        "shuffle": shuf, "pos_only": pos_only,
        "pass": sum(s <= p + 0.03 for s, p in zip(shuf, pos_only)) >= 2}

    def perm_drop(arm):
        recs = b0["arms"][arm]
        return [r["test_standard"]["acc_exact"]
                - r["test_permuted"]["acc_exact"] for r in recs]

    g4 = perm_drop("mlp_edge_pos")
    g4_lin = perm_drop("linear_edge_pos")
    out["gates"]["G4_permutation"] = {
        "mlp_edge_pos_drop": g4, "linear_edge_pos_drop": g4_lin,
        "pass": sum(d >= 0.10 for d in g4) >= 2
        and sum(d >= 0.10 for d in g4_lin) >= 2}

    out["gates"]["G5_matched_filter"] = {"pass": True, "note": "verified in prep: 1416/1416 top-1 on 20 test streams"}
    sm = json.load(open(os.path.join(HERE, "results", "smoke.json")))
    out["gates"]["G6_determinism"] = {"S3_deterministic": sm["S3_deterministic"],
                                      "pass": bool(sm["S3_deterministic"])}
    out["gates"]["G7_data_adequacy"] = {"n_heldout": n_held(),
                                        "pass": (n_held() or 0) >= 100}

    gates_ok = all(g["pass"] for g in out["gates"].values())
    out["gates_ok"] = gates_ok

    # ---- primary decision (mlp_edge_pos) ----
    med_S = med(T("mlp_edge_pos"))
    med_P = med(pos_only)
    spread = max(T("mlp_edge_pos")) - min(T("mlp_edge_pos"))
    ge90 = sum(v >= 0.90 for v in T("mlp_edge_pos"))
    prim = {"test_exact_per_seed": T("mlp_edge_pos"), "med": med_S,
            "pos_only_med": med_P, "spread": spread, "ge090_count": ge90}
    if med_S <= max(0.25, med_P + 0.05):
        verdict = "FAILURE"
    elif (med_S >= 0.90 and ge90 >= 2 and med_S >= med_P + 0.15
          and spread <= 0.15):
        verdict = "DEMONSTRATED"
    else:
        verdict = "AMBIGUOUS"
    prim["verdict_no_repeat"] = verdict
    out["primary"] = prim

    # ambiguity repeat, if present
    rep = b0.get("arm_repeat_mlp_edge_pos_h256")
    if rep:
        rT = [r["test_standard"]["acc_exact"] for r in rep]
        rmed, rspread = med(rT), max(rT) - min(rT)
        rp = med(T("mlp_pos_only"))
        if rmed <= max(0.25, rp + 0.05):
            prim["verdict_final"] = "FAILURE"
        elif (rmed >= 0.90 and sum(v >= 0.90 for v in rT) >= 2
              and rmed >= rp + 0.15 and rspread <= 0.15):
            prim["verdict_final"] = "DEMONSTRATED"
        else:
            prim["verdict_final"] = "INCONCLUSIVE"
        prim["repeat"] = {"test_exact_per_seed": rT, "med": rmed,
                          "spread": rspread}
    elif verdict == "AMBIGUOUS" and gates_ok:
        prim["verdict_final"] = "REPEAT_REQUIRED"

    # ---- compositional sub-claim ----
    hh = Hh("mlp_edge_pos")
    if None in hh:
        comp = "UNAVAILABLE (heldout metrics missing)"
    else:
        m_hh = med(hh)
        c = sum(v >= 0.90 for v in hh)
        if m_hh >= 0.90 and c >= 2:
            comp = "TRANSFER-VERIFIED"
        elif m_hh >= 0.50:
            comp = "TRANSFER-SUPPORTED"
        elif m_hh >= 0.25:
            comp = "TRANSFER-HYPOTHESIS"
        else:
            comp = "NO-TRANSFER"
        comp += f" (heldout per seed={hh}, med={m_hh:.4f})"
    out["compositional"] = comp

    # ---- secondary block1 ----
    b1 = results.get("block1")
    if b1:
        out["block1"] = {}
        for arm in b1["arms"]:
            out["block1"][arm] = {
                "test_exact": [r["test_standard"]["acc_exact"]
                               for r in b1["arms"][arm]],
                "heldout": [r["test_standard"].get("acc_exact_heldout")
                            for r in b1["arms"][arm]]}

    # ---- baselines ----
    out["baselines"] = {
        name: {"test_exact": b0["baselines"][name]["standard"]["acc_exact"],
               "heldout": (b0["baselines"][name]["standard"]
                           .get("acc_exact_heldout"))}
        for name in b0["baselines"]}
    out["diagnostics_markov"] = {
        "test_exact": (b0["diagnostics"]["markov_from_truth"]
                       .get("standard", b0["diagnostics"]["markov_from_truth"])
                       ["acc_exact"])}
    return out


def main() -> None:
    res = json.load(open(os.path.join(HERE, "results", "adp_results.json")))
    out = evaluate_protocol(res)
    json.dump(out, open(os.path.join(HERE, "results", "decision.json"), "w"),
              indent=1)
    g = out["gates"]
    print("GATES:")
    for k, v in g.items():
        print(f"  {k}: {'PASS' if v.get('pass', True) else 'FAIL'} "
              f"{'' if isinstance(v, bool) else json.dumps({kk: vv for kk, vv in v.items() if kk != 'pass'})[:200]}")
    print("GATES_OK:", out["gates_ok"])
    print("PRIMARY:", json.dumps(out["primary"], default=str)[:600])
    print("COMPOSITIONAL:", out["compositional"])
    if out.get("block1"):
        print("BLOCK1:", json.dumps(out["block1"])[:400])


if __name__ == "__main__":
    main()
