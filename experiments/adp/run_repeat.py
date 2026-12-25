"""Pre-registered ambiguity repeat (PROTOCOL.md v1.2 section 5):

`mlp_edge_pos` at HIDDEN=256 (~4x params), seeds {42, 43, 44}, identical
training/selection/test-once procedure. Appends results to
results/adp_results.json under block0["arm_repeat_mlp_edge_pos_h256"].

The test pool is evaluated exactly once per (seed) in this repeat, as part of
the same final evaluation (the protocol states rules are re-applied to the
repeat results). No other arm is re-run.
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import torch  # noqa: E402

import adp_train  # noqa: E402
import run_adp  # noqa: E402

REPEAT_HIDDEN = 256


def main() -> None:
    adp_train.set_threads(1)
    run_adp.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = run_adp.RESULTS_DIR / "adp_results.json"
    results = json.load(open(path))
    assert "arm_repeat_mlp_edge_pos_h256" not in results["block0"], \
        "repeat already recorded — refusing to re-run"

    data = run_adp.load_features(0)
    heldout = run_adp.heldout_keys(data)
    orig_hidden = adp_train.HIDDEN
    adp_train.HIDDEN = REPEAT_HIDDEN
    recs = []
    try:
        for seed in run_adp.SEEDS:
            tr = adp_train.train_arm("mlp_edge_pos", seed, data)
            test_m = run_adp.evaluate_arm(tr["state"], "mlp_edge_pos", data,
                                          data["test"], heldout, "block0")
            pt = run_adp.permute_edges(data["test"], seed=777 + seed)
            perm_m = run_adp.evaluate_arm(tr["state"], "mlp_edge_pos", data,
                                          pt, heldout, "block0")
            rec = {"seed": seed, "params": tr["params"],
                   "steps_run": tr["steps_run"],
                   "convergence": tr["convergence"], "wall_s": tr["wall_s"],
                   "best_step": tr["best_step"],
                   "best_val_exact": tr["best_val_exact"],
                   "test_standard": test_m, "test_permuted": perm_m,
                   "hidden": REPEAT_HIDDEN,
                   "history_val": tr["history"]["val"]}
            recs.append(rec)
            run_adp.log(
                f"repeat(block0) mlp_edge_pos_h{REPEAT_HIDDEN} seed{seed}: "
                f"steps={tr['steps_run']} "
                f"val_exact={tr['best_val_exact']:.4f} "
                f"test_exact={test_m['acc_exact']:.4f} "
                f"test_heldout={test_m.get('acc_exact_heldout')} "
                f"perm_exact={(perm_m or {}).get('acc_exact')} "
                f"({tr['wall_s']:.1f}s train)")
            torch.save({"state": tr["state"], "arm": f"mlp_edge_pos_h{REPEAT_HIDDEN}",
                        "seed": seed, "block": 0, "in_dim": tr["in_dim"]},
                       run_adp.RESULTS_DIR /
                       f"ckpt_block0_mlp_edge_pos_h{REPEAT_HIDDEN}_seed{seed}.pt")
    finally:
        adp_train.HIDDEN = orig_hidden
    results["block0"]["arm_repeat_mlp_edge_pos_h256"] = recs
    json.dump(results, open(path, "w"), indent=1)
    run_adp.log("repeat results appended to results/adp_results.json")


if __name__ == "__main__":
    main()
