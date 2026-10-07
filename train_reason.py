"""Stage-2 training + evaluation for the trilinear readout (HDC-LM v0.6).

Protocol:
* Base checkpoints FROZEN (fixed_099 seeds 42/43/44; baseline for the
  L1/L2 reference only). No gradients into the base, ever.
* Train items: FRESH L1_retrieval + L3_swap (seen pool, gen seed 101 --
  disjoint from the Stage-1 benchmark seed 7), n=96 each.
* Features: prefix block1.trace + raw query-role HV + step-keyed
  candidate keys, precomputed once per checkpoint and reused.
* Optimizer: Adam, lr 0.05, full-batch, 400 steps, CPU. w inits seeded
  42/43/44 (report mean +- SD). Loss: CE over the closed candidate set.
* Eval: held-out L1/L3 (seed 7 benchmark), L8/L9 transfer, L3+distractors
  scaling (k=0,2,4,8), ablations no_query / rand_query, reasoning metrics
  primary. LM loss: unchanged by construction (frozen base + side scorer).

Usage: python train_reason.py [--results experiments/results_v06]
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import reason_data as RD
import readouts as RO
import binding_diagnostics as BX
from reason_eval import build_prompt
from reason_block import TrilinearReadout, ce_loss

TRAIN_SEED = 101
N_TRAIN_PER_LEVEL = 96


@torch.no_grad()
def featurize(model, tok, items: list[dict], device):
    """Frozen features per item: prefix b1 trace, query-role HV, cand keys."""
    step1 = BX.step_code_of(model, 1)
    feats = []
    for it in items:
        pre = " ".join(it["premises"])
        full = build_prompt(it)
        p_len = len(tok.encode(pre))
        ids = tok.encode(full)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        _, stages = model(x, return_diagnostics=True)
        T = stages["block1.trace"][0, p_len - 1, :].detach().cpu().float()
        qi = RO.parse_query(it["query"])
        assert qi.kind == "who_role", f"train supports who_role, got {qi}"
        q = BX.content_hv(model, tok, qi.role)
        keys = []
        for c in it["candidates"]:
            s = RO.cand_symbol(c)
            if s is None:
                keys.append(RO.char_key(
                    {ch: BX.content_hv(model, tok, ch)
                     for ch in "Aster"}, c))
            else:
                keys.append(RO.keyed(
                    {s: BX.content_hv(model, tok, s)}, s, step1))
        keys = torch.stack(keys)
        feats.append({"id": it["id"], "T": T, "q": q, "keys": keys,
                      "candidates": it["candidates"],
                      "answer": it["answer"],
                      "answer_idx": it["candidates"].index(it["answer"])})
    return feats


def train_module(feats: list[dict], w_seed: int, use_query: bool = True,
                 rand_query: bool = False, steps: int = 400,
                 lr: float = 0.05) -> tuple:
    """Train one readout. Returns (module, history)."""
    g = torch.Generator().manual_seed(w_seed)
    mod = TrilinearReadout(dim=128, use_query=use_query)
    with torch.no_grad():
        mod.w.copy_(torch.randn(128, generator=g) * 0.01 + 1.0)
    if rand_query:
        rq = torch.randn(128, generator=g)
        rq = rq / rq.norm() * 12.6
    opt = torch.optim.Adam(mod.parameters(), lr=lr)
    hist = []
    for _ in range(steps):
        opt.zero_grad()
        tot = torch.zeros(())
        for f in feats:
            q = rq if rand_query else f["q"]
            scores = mod(f["T"], q, f["keys"])
            tot = tot + ce_loss(scores, f["answer_idx"])
        loss = tot / len(feats)
        loss.backward()
        opt.step()
        hist.append(round(float(loss.item()), 4))
    return mod, hist


@torch.no_grad()
def evaluate(mod, feats: list[dict], rand_query_vec=None) -> dict:
    n_correct, margins = 0, []
    for f in feats:
        q = rand_query_vec if rand_query_vec is not None else f["q"]
        scores = mod(f["T"], q, f["keys"])
        pred = int(scores.argmax().item())
        n_correct += int(pred == f["answer_idx"])
        true_s = scores[f["answer_idx"]].item()
        others = [s for j, s in enumerate(scores.tolist())
                  if j != f["answer_idx"]]
        margins.append(true_s - max(others))
    import statistics as _st
    return {"acc": round(n_correct / len(feats), 4), "n": len(feats),
            "n_correct": n_correct,
            "margin_mean": round(sum(margins) / len(margins), 4),
            "margin_sd": round(_st.pstdev(margins), 4) if len(margins) > 1
            else 0.0}


def l3_with_distractors(rng: random.Random, n: int, k: int,
                        split: str) -> list[dict]:
    """L3 swap items + k unrelated facts appended (distractor scaling)."""
    items = RD.gen_L3(rng, n, split)
    ents, roles = (RD.SEEN_ENTITIES, RD.SEEN_ROLES) if split == "seen" \
        else (RD.UNSEEN_ENTITIES, RD.UNSEEN_ROLES)
    for it in items:
        chain_ents = set(it["metadata"]["entities"])
        for _ in range(k):
            e = rng.choice([x for x in ents if x not in chain_ents])
            r = rng.choice(roles)
            it["premises"] = it["premises"] + [f"{e} is the {r}."]
        it["id"] = it["id"] + f"-d{k}"
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results_v06")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()
    from utils import select_device, count_parameters
    device = select_device(args.device)
    t0 = time.time()

    train_items = (RD.gen_L1(random.Random(TRAIN_SEED), N_TRAIN_PER_LEVEL,
                             "seen") +
                   RD.gen_L3(random.Random(TRAIN_SEED + 1), N_TRAIN_PER_LEVEL,
                             "seen"))
    bench = RD.generate_all(seed=7, n_per_cell=48, n_L6_per_k=24)
    held = [it for it in bench if it["level"] in ("L1_retrieval", "L3_swap")]
    l8 = [it for it in bench if it["level"] == "L8_reassign"]
    l9 = [it for it in bench if it["level"] == "L9_generalization"]

    out = {"train_n": len(train_items), "config": {
        "train_seed": TRAIN_SEED, "n_train_per_level": N_TRAIN_PER_LEVEL,
        "optimizer": "Adam", "lr": 0.05, "steps": 400, "batch": "full"}}
    for ckpt_seed in [int(s) for s in args.seeds.split(",")]:
        model, tok, _ = BX.load_variant_model("fixed_099", ckpt_seed,
                                              device)
        base_total, _ = count_parameters(model)
        out.setdefault("base_params", base_total)
        tr_feats = featurize(model, tok, train_items, device)
        held_feats = featurize(model, tok, held, device)
        l8_feats = featurize(model, tok, l8, device)
        l9_feats = featurize(model, tok, l9, device)
        # distractor scaling sets (fresh RNG, seen+unseen)
        dscale = {}
        for k in (0, 2, 4, 8):
            for split in ("seen", "unseen"):
                items = l3_with_distractors(random.Random(5000 + k), 48,
                                            k, split)
                dscale[f"k{k}|{split}"] = featurize(model, tok, items,
                                                    device)
        ck = out.setdefault(f"ckpt{ckpt_seed}", {})
        for w_seed in (42, 43, 44):
            mod, hist = train_module(tr_feats, w_seed, use_query=True)
            tag = f"w{w_seed}"
            ck[tag] = {
                "n_module_params": mod.n_params(),
                "train_loss_first": hist[0], "train_loss_last": hist[-1],
                "train_acc": evaluate(mod, tr_feats)["acc"],
                "held": {lv: evaluate(mod, [f for f in held_feats
                                            if f["id"].startswith(lv)])["acc"]
                         for lv in ("L1", "L3")},
                "L8": evaluate(mod, l8_feats)["acc"],
                "L9": evaluate(mod, l9_feats)["acc"],
                "distractors": {k: evaluate(mod, f)["acc"]
                                for k, f in dscale.items()},
            }
            # ablations (same w_seed)
            mod_nq, _ = train_module(tr_feats, w_seed, use_query=False)
            ck[tag]["abl_no_query"] = {
                "held_L1": evaluate(mod_nq, [f for f in held_feats
                                             if f["id"].startswith("L1")])["acc"],
                "held_L3": evaluate(mod_nq, [f for f in held_feats
                                             if f["id"].startswith("L3")])["acc"],
                "L8": evaluate(mod_nq, l8_feats)["acc"],
            }
            mod_rq, _ = train_module(tr_feats, w_seed, rand_query=True)
            ck[tag]["abl_rand_query"] = {
                "held_L1": evaluate(mod_rq, [f for f in held_feats
                                             if f["id"].startswith("L1")])["acc"],
                "held_L3": evaluate(mod_rq, [f for f in held_feats
                                             if f["id"].startswith("L3")])["acc"],
            }
            # causal test: trained module, shuffled query roles at test time
            g = torch.Generator().manual_seed(9)
            rq = torch.randn(128, generator=g)
            rq = rq / rq.norm() * 12.6
            ck[tag]["shuffled_query_test"] = {
                "held_L3": evaluate(mod, [f for f in held_feats
                                          if f["id"].startswith("L3")],
                                    rand_query_vec=rq)["acc"],
            }
    out["wall_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(args.results, "stage2_v06.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "config"},
                     indent=1)[:3000], flush=True)
    print(f"stage 2 complete in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
