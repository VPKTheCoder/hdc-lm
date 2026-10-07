"""Final v0.5 probes: prediction heuristic, cross-bundle cosine, trace norms."""

import random
import torch

import binding_data as BD
import binding_diagnostics as BX
from reason_eval import build_prompt, score_candidates
from utils import select_device

device = select_device("cpu")
model, tok, _ = BX.load_variant_model("fixed_099", 42, device)
dim = model.config["dimension"]

# 1. prediction distribution on swap items (heuristic check)
rng = random.Random(6000)
swaps = BD.gen_swap_configs(rng, 24)
from collections import Counter
preds = Counter()
for sw in swaps:
    ia, ib = BD.swap_prompt_items(sw)
    for it in (ia, ib):
        sc = score_candidates(model, tok, build_prompt(it),
                              it["candidates"], device, 128)
        pred = min(sc, key=lambda c: (sc[c], c))
        # position of predicted entity's premise: 1st or 2nd?
        ents = [e for e, _ in
                [tuple(p) for p in it["metadata"]["config"]]]
        plabel = "1st" if pred.strip(". ") == ents[0] else (
            "2nd" if pred.strip(". ") == ents[1] else "other")
        preds[plabel] += 1
print("predicted premise position:", dict(preds), "(n=48)")

# 2. cross-binding bundle cosine: bundle(AX,BY) vs bundle(AY,BX)
cb = {c: BX.content_hv(model, tok, c) for c in BD.ENTITIES + BD.ROLES}
step = BX.step_code_of(model, 0)
rng2 = random.Random(0)
same, cross = [], []
retr = []
for _ in range(64):
    e1, e2 = rng2.sample(BD.ENTITIES, 2)
    r1, r2 = rng2.sample(BD.ROLES, 2)
    pv = {p: BX.pair_hv(p, cb, step, "pos_stepbound",
                        position=i) for i, p in
          enumerate([(e1, r1), (e2, r2), (e1, r2), (e2, r1)])}
    ba = BX.bundle_decay([pv[(e1, r1)], pv[(e2, r2)]], 0.99)
    bb = BX.bundle_decay([pv[(e1, r2)], pv[(e2, r1)]], 0.99)
    same.append(BX.cos(ba, ba))
    cross.append(BX.cos(ba, bb))
    # which config does ba retrieve: config-a prompt or config-b?
    retr.append(float(BX.cos(ba, ba) > BX.cos(ba, bb)))
import statistics as st
print(f"cross-bundle cos: mean={sum(cross)/len(cross):.4f} "
      f"min={min(cross):.4f} max={max(cross):.4f}")
print("self-match wins:", sum(retr), "/", len(retr))

# 3. trace norm vs bundle size (fixed_099 seed42, stepbound)
print("trace norms (raw bundle, then model-normalized):")
for n in [1, 2, 4, 8, 16, 32]:
    rr = random.Random(n)
    pool = BD.all_pairs()
    members = rr.sample(pool, n)
    pv = {p: BX.pair_hv(p, cb, step, "stepbound") for p in members}
    b = BX.bundle_decay([pv[m] for m in members], 0.99)
    print(f"n={n:3d} raw_norm={float(b.norm()):6.2f}")
