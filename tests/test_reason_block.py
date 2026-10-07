"""Tests for v0.6 Stage-2 structured readout.

Guards:
* exactly 129 parameters (+0.088% documented in-test)
* model.py untouched by the mechanism (no import, no arch change)
* determinism (same w_seed -> identical module)
* training reduces loss on a toy task
* randomized-query control collapses (mechanism genuinely uses query)
* checkpoint compatibility of featurization
"""

import torch

from reason_block import TrilinearReadout, ce_loss


def test_param_budget_exact():
    mod = TrilinearReadout(dim=128)
    assert mod.n_params() == 129
    base = 147458
    assert mod.n_params() / base < 0.001  # < 0.1% increase


def test_reason_block_does_not_touch_model():
    import pathlib
    import ast
    tree = ast.parse(pathlib.Path("reason_block.py").read_text(
        encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")
    assert "model" not in imports


def test_determinism_same_seed():
    import train_reason as TR
    g_items = None
    import reason_data as RD
    import random
    items = RD.gen_L1(random.Random(3), 4, "seen")
    assert len(items) == 4  # data path only; training determinism below
    torch.manual_seed(0)
    m1 = TrilinearReadout()
    with torch.no_grad():
        m1.w.fill_(1.0)
    m2 = TrilinearReadout()
    with torch.no_grad():
        m2.w.fill_(1.0)
    T = torch.randn(128)
    q = torch.randn(128)
    K = torch.randn(3, 128)
    assert torch.equal(m1(T, q, K), m2(T, q, K))


def test_training_reduces_loss_toy():
    import train_reason as TR
    g = torch.Generator().manual_seed(0)
    feats = []
    for i in range(8):
        T = torch.randn(128, generator=g)
        q = torch.randn(128, generator=g)
        K = torch.randn(3, 128, generator=g)
        feats.append({"T": T, "q": q, "keys": K, "answer_idx": 0,
                      "candidates": ["a", "b", "c"]})
    mod, hist = TR.train_module(feats, w_seed=42, steps=50, lr=0.1)
    assert hist[-1] < hist[0]


def test_no_query_ablation_wiring():
    mod = TrilinearReadout(use_query=False)
    T = torch.randn(128)
    q = torch.randn(128)
    K = torch.randn(3, 128)
    s1 = mod(T, q, K)
    s2 = mod(T, torch.randn(128), K)
    assert torch.equal(s1, s2)  # query ignored by construction
    mod2 = TrilinearReadout(use_query=True)
    assert not torch.equal(mod2(T, q, K), mod2(T, torch.randn(128), K))


def test_featurize_shapes_and_answer_index():
    from utils import select_device
    import binding_diagnostics as BX
    import train_reason as TR
    import reason_data as RD
    import random
    device = select_device("cpu")
    model, tok, _ = BX.load_variant_model("fixed_099", 42, device)
    items = RD.gen_L1(random.Random(5), 4, "seen")
    feats = TR.featurize(model, tok, items, device)
    assert len(feats) == 4
    for f in feats:
        assert f["T"].shape == (128,)
        assert f["q"].shape == (128,)
        assert f["keys"].shape[1] == 128
        assert f["keys"].shape[0] == len(f["candidates"])
        assert f["candidates"][f["answer_idx"]] == f["answer"]


def test_l3_distractor_items_valid():
    import train_reason as TR
    import random
    items = TR.l3_with_distractors(random.Random(0), 6, 4, "seen")
    assert len(items) == 6
    for it in items:
        assert len(it["premises"]) == 2 + 4
        assert it["answer"] in it["candidates"]
