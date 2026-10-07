"""Follow-up probes for v0.5 open points (analysis only)."""

import json
import torch

import binding_data as BD
import binding_diagnostics as BX
from utils import select_device

device = select_device("cpu")
model, tok, _ = BX.load_variant_model("fixed_099", 42, device)
dim = model.config["dimension"]
H = BX.codebook_matrix(model, tok)
norms = H.norm(dim=1)

print("### char norms of interest")
for c in ["A", "B", "X", "Y", "D", "o", "m", "e", " ", "w", "a", "i", "t",
          "d", ".", "?"]:
    print(repr(c), "id", tok.encode(c), "norm",
          round(float(norms[tok.encode(c)[0]].item()), 3))
print("vocab norm max/min:",
      round(float(norms.max().item()), 3), round(float(norms.min().item()), 3))

print("### step code b0 stats")
s = BX.step_code_of(model, 0)
print("norm", round(float(s.norm().item()), 4), "mean_abs",
      round(float(s.abs().mean().item()), 4), "min_abs",
      round(float(s.abs().min().item()), 6))

print("### intervention NLL deltas (fixed_099 seed42)")
r = json.load(open("experiments/results_v05/binding_v05_fixed_099_seed42.json"))
for k, v in r["interventions"].items():
    print(k, "switch=", v["switch_rate"],
          "mean|dNLL|=", v["mean_abs_nll_delta_answer"])

print("### base accuracy on swap items?")
from reason_eval import build_prompt, score_candidates
import random as _rnd
rng = _rnd.Random(6000)
swaps = BD.gen_swap_configs(rng, 24)
correct = 0
for sw in swaps:
    for side in ("a", "b"):
        ia, ib = BD.swap_prompt_items(sw)
        it = ia if side == "a" else ib
        sc = score_candidates(model, tok, build_prompt(it), it["candidates"],
                              device, 128)
        pred = min(sc, key=lambda c: (sc[c], c))
        correct += int(pred == it["answer"])
print("swap-item accuracy:", correct, "/48")

print("### distance mechanism: cos components gap0 vs gap13")
cb = {c: BX.content_hv(model, tok, c) for c in BD.ENTITIES + BD.ROLES}
step = BX.step_code_of(model, 0)
members = [("A", "X"), ("B", "Y"), ("C", "Z"), ("D", "W")]
pv = {p: BX.pair_hv(p, cb, step, "pos_stepbound",
                     position=i) for i, p in enumerate(members)}
filler_hvs = [BX.content_hv(model, tok, c) for c in BD.FILLER]
B = BX.bundle_decay([pv[m] for m in members], 0.99)
print("||B||", round(float(B.norm().item()), 2),
      "||target||", round(float(pv[members[0]].norm().item()), 2),
      "||filler '.'||",
      round(float(BX.content_hv(model, tok, '.').norm().item()), 2),
      "||filler ' '||",
      round(float(BX.content_hv(model, tok, ' ').norm().item()), 2))
for n_fill in (0, 13):
    seq = [pv[m] for m in members] + [filler_hvs[i % len(filler_hvs)]
                                      for i in range(n_fill)]
    tr = BX.trace_normalize(BX.bundle_decay(seq, 0.99), dim)
    ct = BX.cos(tr, pv[members[0]])
    cd = max(BX.cos(tr, pv[d]) for d in [("A", "Y"), ("B", "X"),
                                         ("E", "V"), ("F", "U")])
    print(f"n_fill={n_fill} cos_target={ct:.4f} cos_bestdist={cd:.4f}")
