"""FINAL-CAPABILITY AUDIT: is the frozen v0.7 readout encoder-independent?

Claims to verify BEFORE treating them as facts (challenge §1):
  "The v0.7 frozen directional readout achieves approximately 0.98 accuracy
   even with a randomly initialized, untrained encoder."

Method (read-only, no training):
  1. Generate a FRESH reduced benchmark with a new recorded seed (nothing
     from the historical v0.6/v0.7 item sets): v07_data.generate_v07 with
     seed AUDIT_SEED.
  2. Build TWO models from the same architecture:
       (a) REAL     = frozen v0.7-E seed-42 checkpoint (unmodified).
       (b) UNTRAINED= same flags/shapes, random init (torch seed 123),
                      never trained on anything.
  3. Run the existing frozen readout battery (eval_v07.frozen_eval,
     dir keys + sym control) on BOTH with identical items.
  4. Report per-level answerable accuracy for dir on both models.

Interpretation: if UNTRAINED ~= REAL ~= high, the substrate readout is
deterministic-encoder evidence (a cipher with a public key schedule); if
UNTRAINED is materially below REAL, the challenge's claim is NOT verified
and this discrepancy is documented.

Usage: python -B experiments/final_capability/audit_random_encoder.py
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))  # repo root

import torch

torch.manual_seed(123)
torch.set_num_threads(1)

from eval_v07 import frozen_eval, aggregate  # noqa: E402
from v07_data import generate_v07  # noqa: E402
from v07_model import build_v07_from_config  # noqa: E402
from v09_model import build_v09_from_config  # noqa: E402
from tokenizer import CharTokenizer  # noqa: E402

AUDIT_SEED = 20261017
CKPT = "experiments/results_v07/v07_E_full_exp_seed42/checkpoint.pt"


def load_real():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    tok = CharTokenizer.load("data/synthetic/tokenizer.json")
    model = build_v09_from_config(cfg, tok.vocab_size)
    missing, unexpected = model.load_state_dict(
        ckpt["model_state"], strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def load_untrained():
    torch.manual_seed(123)
    cfg = {
        "model": {
            "dimension": 128, "context_length": 128, "num_layers": 2,
            "memory_size": 256, "reasoning_steps": 1,
            "binding": "elementwise", "bundling": "sum",
            "positional_encoding": "permutation", "dropout": 0.0,
            "ablations": {"fixed_decay": 0.99, "adaptive_decay": False,
                          "no_recurrence": False, "no_binding": False,
                          "no_permutation": False,
                          "randomized_positions": False,
                          "constrained_decay": False, "context_path": False,
                          "frozen_embeddings": False},
            "v07": {"directional_binding": True,
                    "structured_position": True,
                    "structured_memory": True},
        }
    }
    tok = CharTokenizer.load("data/synthetic/tokenizer.json")
    model = build_v09_from_config(cfg, tok.vocab_size)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def main() -> None:
    t0 = time.time()
    items = generate_v07(seed=AUDIT_SEED, n_per_cell=16, n_L6_per_k=8,
                         n_L12=16, n_NL=16, include_base=True)
    print(f"fresh benchmark: {len(items)} items (audit seed {AUDIT_SEED})",
          flush=True)

    out = {}
    for name, loader in (("untrained", load_untrained), ("real", load_real)):
        model, tok = loader()
        res = frozen_eval(model, tok, items, "cpu")
        agg = aggregate(res["dir"])
        sym = aggregate(res["sym"])
        out[name] = {"dir": agg, "sym_accuracy": sym["accuracy"],
                     "n_scored": agg["n_scored"]}
        print(f"\n=== {name} (dir keys, answerable accuracy) ===",
              flush=True)
        print(json.dumps(agg, indent=1), flush=True)
        print(f"sym control accuracy: {sym['accuracy']}", flush=True)

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "audit_random_encoder.json"), "w",
              encoding="utf-8") as f:
        json.dump({"seed": AUDIT_SEED,
                   "untrained": out["untrained"],
                   "real": out["real"]}, f, indent=2)
    print(f"\nwall: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
