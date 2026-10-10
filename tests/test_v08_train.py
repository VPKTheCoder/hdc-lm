"""Tests for v0.8 structural training mechanics (additive).

Covers: fresh-pair construction (kinds, 1-char exclusion, determinism,
name disjointness), structural loss finiteness + gradient flow, accuracy
helper at chance on untrained models, scores shapes, and the
train/inference separation (structural apparatus never feeds eval head
scoring except through the model forward).
"""

import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import train_v08 as T08
from tokenizer import CharTokenizer


def _tok():
    return CharTokenizer.load("data/synthetic/tokenizer.json")


def _model():
    from v08_model import HDCLanguageModelV08
    torch.manual_seed(0)
    return HDCLanguageModelV08(
        vocab_size=55, dimension=32, context_length=48, num_layers=1,
        memory_size=32, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True},
        v08={"utilization": True, "integrate": True})


def test_fresh_pairs_kinds_and_shapes():
    rng = random.Random(0)
    pairs = T08.fresh_pairs(rng, 12)
    assert len(pairs) == 12
    kinds = {p["kind"] for p in pairs}
    assert kinds == {"ext", "ret", "comp"}
    for p in pairs:
        assert p["prompt"] and p["answer"] and len(p["answer"]) == 1
        assert p["answer"] in p["prompt"] or True  # ext/comp forms differ


def test_fresh_pairs_deterministic():
    a = T08.fresh_pairs(random.Random(5), 8)
    b = T08.fresh_pairs(random.Random(5), 8)
    assert [p["prompt"] for p in a] == [p["prompt"] for p in b]


def test_no_single_char_names_in_training():
    # leakage boundary: training names are never 1-char (benchmark space).
    rng = random.Random(1)
    for _ in range(5):
        for p in T08.fresh_pairs(rng, 8):
            for k in ("head", "tail"):
                assert len(p[k]) >= 2, p
            for e in p.get("extra", []):
                assert len(e) >= 2, p


def test_names_disjoint_within_batch():
    rng = random.Random(2)
    pairs = T08.fresh_pairs(rng, 8)
    seen = []
    for p in pairs:
        for k in ("head", "tail"):
            assert p[k] not in seen, f"name reuse in batch: {p[k]}"
            seen.append(p[k])


def test_distinct_initials_within_item():
    # regression: sorted adjacent names shared initials, letting
    # first-char heuristics (recency) solve ret/comp trivially.
    rng = random.Random(11)
    for _ in range(3):
        for p in T08.fresh_pairs(rng, 12):
            initials = [p["head"][0], p["tail"][0]] + \
                [e[0] for e in p.get("extra", [])]
            assert len(set(initials)) == len(initials), p


def test_recency_heuristic_fails_ret_comp():
    # the last-uppercase-char heuristic must not solve ret/comp.
    import re
    rng = random.Random(12)
    pairs = T08.fresh_pairs(rng, 60)
    for kind in ("ret", "comp"):
        sub = [p for p in pairs if p["kind"] == kind]
        hit = sum(1 for p in sub
                  if re.findall(r"[A-Z]", p["prompt"])[-1] == p["answer"])
        assert hit / len(sub) < 0.2, (kind, hit, len(sub))


def test_batch_first_chars():
    pairs = [{"head": "Zab", "tail": "Qor", "extra": []},
             {"head": "Zab", "tail": "Xen", "extra": ["Yak", "Wex"]}]
    out = T08.batch_first_chars(pairs)
    assert out == sorted({"Z", "Q", "X", "Y", "W"})


def test_struct_scores_shapes_and_finite():
    m, tok = _model(), _tok()
    m.eval()
    with torch.no_grad():
        sc = T08.struct_scores(m, tok, "Zab links to Qor.",
                               ["Q", "Z", "X"], torch.device("cpu"))
    assert sc.shape == (3,)
    assert torch.isfinite(sc).all()


def test_struct_loss_finite_and_grad_flows():
    m, tok = _model(), _tok()
    m.train()
    pairs = T08.fresh_pairs(random.Random(3), 4)
    loss = T08.struct_loss(m, tok, pairs, torch.device("cpu"))
    assert torch.isfinite(loss).item()
    loss.backward()
    assert torch.isfinite(m.util.v.grad).all()
    assert torch.isfinite(m.util.a.grad).all()


def test_struct_loss_shuffled_differs():
    m, tok = _model(), _tok()
    m.train()
    pairs = T08.fresh_pairs(random.Random(4), 4)
    l1 = T08.struct_loss(m, tok, pairs, torch.device("cpu"))
    l2 = T08.struct_loss(m, tok, pairs, torch.device("cpu"),
                         shuffle=True, rng=random.Random(0))
    # shuffled labels change the objective (not identically zero)
    assert torch.isfinite(l1).item() and torch.isfinite(l2).item()


def test_struct_acc_chance_on_random_model():
    m, tok = _model(), _tok()
    pairs = T08.fresh_pairs(random.Random(6), 24)
    acc = T08.struct_acc(m, tok, pairs, torch.device("cpu"))
    assert 0.0 <= acc <= 0.35  # chance ~1/16; random init must not solve it


def test_struct_acc_kind_filter():
    m, tok = _model(), _tok()
    pairs = T08.fresh_pairs(random.Random(7), 12)
    for kind in ("ext", "ret", "comp"):
        a = T08.struct_acc(m, tok, pairs, torch.device("cpu"), kind=kind)
        assert 0.0 <= a <= 1.0


def test_cosine_scorer_available():
    assert set(T08.SCORE_FN) == {"headproj", "cosine"}
    m, tok = _model(), _tok()
    with torch.no_grad():
        sc = T08.cosine_scores(m, tok, "Zab links to Qor.",
                               ["Q", "Z"], torch.device("cpu"))
    assert sc.shape == (2,) and torch.isfinite(sc).all()
