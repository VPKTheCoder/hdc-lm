"""ADP orchestrator: features -> smoke test -> pre-registered full run.

Usage:
  python -B experiments/adp/run_adp.py --stage prep     # dataset + features
  python -B experiments/adp/run_adp.py --stage smoke    # smoke gates only
  python -B experiments/adp/run_adp.py --stage full     # train all arms + eval
  python -B experiments/adp/run_adp.py --stage all      # prep + smoke + full

Discipline: the test pool is evaluated exactly ONCE per arm (after best-val
state is frozen). All randomness is seeded; results are JSON + this log.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402  (used by _logit_onehot)

import adp_data  # noqa: E402
import adp_features  # noqa: E402
import adp_train  # noqa: E402
import adp_eval  # noqa: E402
from adp_eval import metrics  # noqa: E402  (used unqualified in evaluate_arm)
from adp_train import ARM_SPECS  # noqa: E402  (used unqualified in full)

DATA_DIR = Path(HERE) / "data"
RESULTS_DIR = Path(HERE) / "results"
SEEDS = [42, 43, 44]
ARMS = ["linear_edge", "linear_edge_pos", "mlp_edge_nopos", "mlp_edge_pos",
        "mlp_pos_only", "control_onehot_pair", "control_shuffle"]
# Block 1 is the secondary trace (what the v0.9 decoders actually consumed).
# Budget-limited subset, fixed in PROTOCOL.md BEFORE any training:
BLOCK1_ARMS = ["mlp_edge_pos", "mlp_pos_only", "control_onehot_pair",
               "control_shuffle"]


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(RESULTS_DIR / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def prep_features(block: int) -> dict:
    """Extract frozen edges + labels for all pools; save and return data."""
    sub = adp_features.FrozenSubstrate(REPO)
    man = json.load(open(DATA_DIR / "splits.json", encoding="utf-8"))
    chars = sub.chars
    ch2i = {c: i for i, c in enumerate(chars)}
    n_cls = len(chars)
    data: dict = {"n_cls": n_cls, "chars": chars, "block": block,
                  "gamma": sub.gamma, "ckpt_sha256": sub.sha256}
    for pool in ("train", "val", "test"):
        texts = [it["text"] for it in man["streams"][pool]]
        e, mask, lens = sub.edges(texts, block=block)
        sel = mask.nonzero(as_tuple=False)
        rows, poss, prev, cur = [], [], [], []
        for b_i, t_i in sel.tolist():
            text = texts[b_i]
            rows.append(e[b_i, t_i, :])
            poss.append(t_i)
            prev.append(ch2i[text[t_i - 1]])
            cur.append(ch2i[text[t_i]])
        E = torch.stack(rows)
        data[pool] = {"edges": E, "pos": torch.tensor(poss, dtype=torch.long),
                      "prev": torch.tensor(prev, dtype=torch.long),
                      "cur": torch.tensor(cur, dtype=torch.long),
                      "n_streams": len(texts)}
        assert E.size(0) == sum(L - 1 for L in lens), "valid-edge count mismatch"
        log(f"prep block{block} {pool}: streams={len(texts)} edges={E.size(0)}")
    # standardization from TRAIN only (per-dim, continuous edge block)
    mu = data["train"]["edges"].mean(dim=0)
    sd = data["train"]["edges"].std(dim=0)
    sd = torch.clamp(sd, min=1e-6)
    for pool in ("train", "val", "test"):
        data[pool]["edges"] = (data[pool]["edges"] - mu) / sd
    data["norm"] = {"mu": mu.tolist(), "sd": sd.tolist()}
    torch.save({"data": {k: v for k, v in data.items() if k != "chars"},
                "chars": chars},
               DATA_DIR / f"features_block{block}.pt")
    return data


def load_features(block: int) -> dict:
    obj = torch.load(DATA_DIR / f"features_block{block}.pt",
                     map_location="cpu", weights_only=False)
    obj["data"]["chars"] = obj["chars"]
    return obj["data"]


def heldout_keys(data: dict) -> set[int]:
    man = json.load(open(DATA_DIR / "splits.json", encoding="utf-8"))
    chars = data["chars"]
    ch2i = {c: i for i, c in enumerate(chars)}
    n = data["n_cls"]
    return {ch2i[u] * n + ch2i[v] for u, v in man["heldout"]}


def permute_edges(feats: dict, seed: int) -> dict:
    """Eval-time permutation control: shuffle edge rows across the pool."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(feats["edges"].size(0), generator=g)
    out = dict(feats)
    out["edges"] = feats["edges"][perm]
    return out


def evaluate_arm(state: dict, arm: str, data: dict, feats: dict,
                 heldout: set[int], block_tag: str) -> dict:
    """Single frozen-state evaluation on a pool (no training)."""
    from adp_train import TwoHeadDecoder, build_input, build_onehot_input, ARM_SPECS
    mode, linear, uses_std = ARM_SPECS[arm]
    n_cls = data["n_cls"]
    if mode == "onehot_pair":
        in_dim = 2 * n_cls + adp_train.POS_DIM
    else:
        in_dim = {"edge": data["train"]["edges"].size(1),
                  "edge_pos": data["train"]["edges"].size(1) + adp_train.POS_DIM,
                  "pos_only": adp_train.POS_DIM}[mode]
    model = TwoHeadDecoder(in_dim, adp_train.HIDDEN, n_cls, linear)
    model.load_state_dict(state)
    model.eval()
    y_prev, y_cur = feats["prev"], feats["cur"]
    with torch.no_grad():
        if mode == "onehot_pair":
            x = build_onehot_input(y_prev, y_cur, feats["pos"], n_cls)
        else:
            x = build_input(feats["edges"], feats["pos"], mode, n_cls)
        lp, lc = model(x)
    return metrics(lp, lc, y_prev, y_cur, heldout_ids=heldout,
                   pair_ids=(y_prev * n_cls + y_cur))


def smoke() -> dict:
    """Smoke gates S1-S3 (PROTOCOL.md v1.2). No test-pool contact."""
    log("== SMOKE ==")
    data = load_features(0)
    n_cls = data["n_cls"]
    # S2 feature checks live in tests/test_adp_*.py; here: mask sanity
    for pool in ("train", "val"):
        assert data[pool]["prev"].min() >= 0 and data[pool]["prev"].max() < n_cls
        assert data[pool]["edges"].size(0) == data[pool]["prev"].size(0)
        assert data[pool]["edges"].size(0) > 0
    log("S2 (mask/label sanity) OK")
    # S1: one-hot positive control on the FULL train/val pools, 3000 steps
    # (v1.2: subset runs were coverage-capped, not machinery-limited)
    r1 = adp_train.train_arm("control_onehot_pair", 42, data, max_steps=3000)
    s1_val = r1["best_val_exact"]
    log(f"S1 one-hot control (full pools, 3000 steps) "
        f"best val exact = {s1_val:.4f} (steps={r1['steps_run']}, "
        f"{r1['wall_s']:.1f}s)")
    # S3: determinism — repeat the same arm on a cheap subset
    sub = {"n_cls": n_cls}
    for pool in ("train", "val"):
        take = {"train": 2000, "val": 600}[pool]
        n = min(take, data[pool]["prev"].size(0))
        sub[pool] = {"edges": data[pool]["edges"][:n],
                     "pos": data[pool]["pos"][:n],
                     "prev": data[pool]["prev"][:n],
                     "cur": data[pool]["cur"][:n]}
    r2 = adp_train.train_arm("control_onehot_pair", 42, sub, max_steps=300)
    r3 = adp_train.train_arm("control_onehot_pair", 42, sub, max_steps=300)
    s3 = (r2["best_val_exact"] == r3["best_val_exact"]
          and r2["history"]["val"] == r3["history"]["val"])
    log(f"S3 determinism: {'OK' if s3 else 'FAILED'}")
    smoke_res = {"S1_best_val_exact": s1_val, "S1_pass": s1_val >= 0.90,
                 "S1_steps_run": r1["steps_run"],
                 "S3_deterministic": bool(s3),
                 "params": r1["params"], "wall_s": r1["wall_s"]}
    ok = smoke_res["S1_pass"] and smoke_res["S3_deterministic"]
    log(f"SMOKE {'PASS' if ok else 'FAIL'}: {json.dumps(smoke_res)}")
    json.dump(smoke_res, open(RESULTS_DIR / "smoke.json", "w"), indent=1)
    if not ok:
        raise RuntimeError("smoke test failed — full run NOT started")
    return smoke_res


def full(block: int = 0, arms: list[str] | None = None) -> dict:
    man = json.load(open(DATA_DIR / "splits.json", encoding="utf-8"))
    data = load_features(block)
    n_cls = data["n_cls"]
    heldout = heldout_keys(data)
    train_feats = data["train"]
    base = adp_eval.TrainBaselines(train_feats["prev"], train_feats["cur"],
                                   train_feats["pos"], n_cls,
                                   adp_train.POS_DIM)
    arms = arms if arms is not None else list(ARMS)
    results: dict = {"block": block, "seeds": SEEDS, "arms_run": arms,
                     "arms": {}, "baselines": {}, "diagnostics": {}}
    t_all = time.time()
    for arm in arms:
        results["arms"][arm] = []
        for seed in SEEDS:
            t0 = time.time()
            tr = adp_train.train_arm(arm, seed, data)
            # frozen-state test evaluation (once)
            test_m = evaluate_arm(tr["state"], arm, data, data["test"],
                                  heldout, f"block{block}")
            # eval-time edge permutation control (edge-arms only)
            perm_m = None
            if ARM_SPECS[arm][0] in ("edge", "edge_pos"):
                pt = permute_edges(data["test"], seed=777 + seed)
                perm_m = evaluate_arm(tr["state"], arm, data, pt, heldout,
                                      f"block{block}")
            rec = {"seed": seed, "params": tr["params"],
                   "steps_run": tr["steps_run"], "convergence": tr["convergence"],
                   "wall_s": tr["wall_s"], "best_step": tr["best_step"],
                   "best_val_exact": tr["best_val_exact"],
                   "test_standard": test_m, "test_permuted": perm_m,
                   "history_val": tr["history"]["val"]}
            results["arms"][arm].append(rec)
            torch.save({"state": tr["state"], "arm": arm, "seed": seed,
                        "block": block, "in_dim": tr["in_dim"]},
                       RESULTS_DIR / f"ckpt_block{block}_{arm}_seed{seed}.pt")
            log(f"block{block} {arm} seed{seed}: steps={tr['steps_run']} "
                f"val_exact={tr['best_val_exact']:.4f} "
                f"test_exact={test_m['acc_exact']:.4f} "
                f"test_heldout={test_m.get('acc_exact_heldout')} "
                f"perm_exact={(perm_m or {}).get('acc_exact')} "
                f"({tr['wall_s']:.1f}s train)")
    # baselines on test (standard + compositional metrics)
    tb = data["test"]
    for name, fn in [("majority_char", base.majority_char),
                     ("freq_pair", base.freq_pair),
                     ("pos_majority_pair", base.pos_majority_pair)]:
        if name == "pos_majority_pair":
            pp, pc = fn(tb["pos"])
        else:
            pp, pc = fn(tb["pos"].size(0))
        res = {"standard": adp_eval.metrics(
            _logit_onehot(pp, n_cls), _logit_onehot(pc, n_cls),
            tb["prev"], tb["cur"], heldout_ids=heldout,
            pair_ids=(tb["prev"] * n_cls + tb["cur"]))}
        results["baselines"][name] = res
    mp, mc = base.markov_from_truth(tb["prev"])
    results["diagnostics"]["markov_from_truth"] = adp_eval.metrics(
        _logit_onehot(mp, n_cls), _logit_onehot(mc, n_cls),
        tb["prev"], tb["cur"], heldout_ids=heldout,
        pair_ids=(tb["prev"] * n_cls + tb["cur"]))
    log(f"full block{block} total {time.time() - t_all:.1f}s")
    return results


def _logit_onehot(idx: torch.Tensor, n_cls: int) -> torch.Tensor:
    """One-hot 'logits' (argmax-stable CE)."""
    return F.one_hot(idx, n_cls).float() * 20.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["prep", "smoke", "full", "all"])
    ap.add_argument("--block", type=int, default=0)
    args = ap.parse_args()
    adp_train.set_threads(1)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("prep", "all"):
        adp_data.build_dataset(REPO, DATA_DIR)
        prep_features(0)
        prep_features(1)
    if args.stage in ("smoke", "all"):
        smoke()
    if args.stage in ("full", "all"):
        res0 = full(0)
        res1 = full(1, arms=BLOCK1_ARMS)
        json.dump({"block0": res0, "block1": res1},
                  open(RESULTS_DIR / "adp_results.json", "w"), indent=1)
        log("wrote results/adp_results.json")


if __name__ == "__main__":
    main()
