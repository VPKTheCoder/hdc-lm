"""Tests for v0.5 binding-integrity diagnostics (diagnostic-only guarantees).

Guards:
* default model path unchanged (no new flags; forward identical)
* binding/bundling diagnostic math matches the model recurrence exactly
* bind/unbind roundtrips on random vectors; guarded division never NaN
* retrieval/margin helpers correct on constructed cases
* dataset determinism (same seed -> identical suite)
* swap construction is a pure relational reassignment
* checkpoint loading for both v0.5 variants
* capacity-curve generator produces the documented grid
"""

import math
import random

import pytest
import torch

import binding_data as BD
import binding_diagnostics as BX


def test_binding_data_deterministic():
    t1 = BD.gen_bundle_trials(random.Random(5), 2)
    t2 = BD.gen_bundle_trials(random.Random(5), 2)
    assert t1 == t2
    s1 = BD.gen_swap_configs(random.Random(5), 10)
    s2 = BD.gen_swap_configs(random.Random(5), 10)
    assert s1 == s2


def test_swap_is_pure_reassignment():
    swaps = BD.gen_swap_configs(random.Random(0), 8)
    for sw in swaps:
        a, b = sw["config_a"], sw["config_b"]
        assert sorted([a[0][0], a[1][0]]) == sorted([b[0][0], b[1][0]])
        assert sorted([a[0][1], a[1][1]]) == sorted([b[0][1], b[1][1]])
        assert a != b
        # cross-binding is an involution
        assert BD.cross_binding(b) == a


def test_bundle_trial_grid():
    trials = BD.gen_bundle_trials(random.Random(1), 3)
    sizes = sorted({t["bundle_size"] for t in trials})
    kinds = sorted({t["distractor_kind"] for t in trials})
    assert sizes == BD.BUNDLE_SIZES
    assert kinds == sorted(BD.DISTRACTOR_KINDS)
    for t in trials:
        assert t["target"] in t["members"]
        assert len(t["members"]) == t["bundle_size"]
        assert t["target"] not in t["distractors"]


def test_symbols_single_token():
    from tokenizer import CharTokenizer
    tok = CharTokenizer.load("data/synthetic/tokenizer.json")
    for c in BD.ENTITIES + BD.ROLES + list(" ."):
        assert tok.encode(c) != [1], f"{c!r} is UNK"
        assert len(tok.encode(c)) == 1


def test_bind_unbind_roundtrip_random():
    g = torch.Generator().manual_seed(0)
    for _ in range(8):
        a = torch.randn(128, generator=g)
        b = torch.randn(128, generator=g) * 2.0  # away from zero
        rec, info = BX.unbind_hv(BX.bind_hv(a, b), b)
        assert torch.allclose(rec, a, atol=1e-4)
        assert info["guarded_fraction"] == 0.0


def test_unbind_never_nan_and_reports_guards():
    g = torch.Generator().manual_seed(1)
    a = torch.randn(64, generator=g)
    b = torch.randn(64, generator=g) * 0.1  # many near-zero dims
    b[0] = 0.0
    rec, info = BX.unbind_hv(BX.bind_hv(a, b), b)
    assert torch.isfinite(rec).all()
    assert info["guarded_fraction"] > 0.0
    assert info["n_guarded"] >= 1


def test_bundle_decay_matches_model_recurrence():
    from model import HDCLanguageModel
    torch.manual_seed(0)
    m = HDCLanguageModel(vocab_size=24, dimension=32, context_length=16,
                         num_layers=1, memory_size=64,
                         ablations={"fixed_decay": 0.9})
    m.eval()
    x = torch.randint(0, 24, (1, 8))
    with torch.no_grad():
        p = m.blocks[0]._position_encode(
            m.blocks[0].norm1(m.token_hv(x) * math.sqrt(32)))
        s_model = m.blocks[0].causal_bundle_trace(p)
        seq = [m.blocks[0]._bind_step(p[:, i, :]).squeeze(0) for i in range(8)]
        s_diag = torch.stack(
            [BX.bundle_decay(seq[: i + 1], 0.9) for i in range(8)])
    assert torch.allclose(s_model.squeeze(0), s_diag, atol=1e-5)


def test_retrieve_and_margin_correctness():
    d = 16
    g = torch.Generator().manual_seed(2)
    q = torch.randn(d, generator=g)
    same = q + 0.01 * torch.randn(d, generator=g)
    far = -q + 0.01 * torch.randn(d, generator=g)
    ranked, _ = BX.retrieve(q, [("same", same), ("far", far)], k=2)
    assert ranked[0] == "same"
    m = BX.margin_correct_vs_best_distractor(q, same, [far])
    assert m > 0.5


def test_capacity_trial_single_member_retrieves():
    g = torch.Generator().manual_seed(3)
    d = 128
    cb = {s: torch.randn(d, generator=g) for s in BD.ENTITIES + BD.ROLES}
    step = torch.randn(d, generator=g)
    pool = BD.all_pairs()
    pv = {p: BX.pair_hv(p, cb, step, "stepbound") for p in pool}
    t = {"members": [("A", "X")], "target": ("A", "X"),
         "distractors": [("B", "Y"), ("C", "Z")]}
    rec = BX.capacity_trial([tuple(m) for m in t["members"]],
                            tuple(t["target"]),
                            [tuple(x) for x in t["distractors"]],
                            pv, 0.99, d)
    assert rec["top1"] is True
    assert rec["margin"] > 0


def test_unbind_recovery_single_pair():
    g = torch.Generator().manual_seed(4)
    d = 128
    cb = {s: torch.randn(d, generator=g) for s in BD.ENTITIES + BD.ROLES}
    step = torch.randn(d, generator=g)
    pv = BX.pair_hv(("A", "X"), cb, step, "stepbound")
    raw_e = {s: cb[s] for s in BD.ENTITIES}
    raw_r = {s: cb[s] for s in BD.ROLES}
    ek = {s: BX.bind_hv(cb[s], step) for s in BD.ENTITIES}
    rk = {s: BX.bind_hv(cb[s], step) for s in BD.ROLES}
    out = BX.unbind_recovery(pv, ("A", "X"), raw_e, raw_r, ek, rk,
                             BD.ENTITIES, BD.ROLES)
    assert out["entity_top1"] and out["role_top1"]


def test_codebook_geometry_keys_and_rank():
    g = torch.Generator().manual_seed(5)
    H = torch.randn(55, 128, generator=g)
    geo = BX.codebook_geometry(H)
    for k in ("norm_mean", "cos_mean", "cos_sd", "nn_cos_mean",
              "effective_rank"):
        assert k in geo
    assert abs(geo["cos_mean"]) < 0.05  # random HVs ~ orthogonal
    assert geo["effective_rank"] > 40


def test_pair_modes_differ_only_as_documented():
    g = torch.Generator().manual_seed(6)
    d = 32
    cb = {s: torch.randn(d, generator=g) for s in ["A", "X"]}
    step = torch.randn(d, generator=g)
    base = BX.pair_hv(("A", "X"), cb, step, "content")
    assert torch.allclose(base, cb["A"] * cb["X"])
    sb = BX.pair_hv(("A", "X"), cb, step, "stepbound")
    assert torch.allclose(sb, base * step)
    p0 = BX.pair_hv(("A", "X"), cb, step, "pos_stepbound", position=0)
    assert torch.allclose(p0, sb)  # roll 0 == identity
    p1 = BX.pair_hv(("A", "X"), cb, step, "pos_stepbound", position=3)
    assert not torch.allclose(p1, sb)


def test_prompt_stage_keys_present():
    from utils import select_device
    device = select_device("cpu")
    model, tok, _ = BX.load_variant_model("fixed_099", 42, device)
    vecs = BX.prompt_stage_vectors(model, tok, "A is the X. Who is the X?",
                                   device)
    for s in BX.STAGES_V05:
        assert s in vecs and vecs[s].shape == (128,)
    # default path untouched: staged logits == fast logits
    import torch as _t
    ids = tok.encode("A is the X. Who is the X?")
    x = _t.tensor([ids], dtype=_t.long)
    with _t.no_grad():
        fast = model(x)
        staged, _ = model(x, return_diagnostics=True)
    assert _t.equal(fast, staged)


@pytest.mark.parametrize("variant", ["fixed_099", "baseline_full"])
@pytest.mark.parametrize("seed", [42, 43, 44])
def test_v05_checkpoints_load(variant, seed):
    from utils import select_device
    device = select_device("cpu")
    model, tok, cfg = BX.load_variant_model(variant, seed, device)
    assert model.config["dimension"] == 128
    assert tok.vocab_size == 55
    if variant == "fixed_099":
        assert abs(BX.gamma_of(model, 0) - 0.99) < 1e-6
        assert abs(BX.gamma_of(model, 1) - 0.99) < 1e-6


def test_swap_prompt_items_share_query_and_candidates():
    swaps = BD.gen_swap_configs(random.Random(9), 4)
    for sw in swaps:
        ia, ib = BD.swap_prompt_items(sw)
        assert ia["query"] == ib["query"]
        assert ia["candidates"] == ib["candidates"]
        assert ia["answer"] != ib["answer"]


def test_gap_prompt_lengths_match():
    from reason_eval import build_prompt
    from tokenizer import CharTokenizer
    tok = CharTokenizer.load("data/synthetic/tokenizer.json")
    for gap in (0, 1, 2, 4, 6):
        ia, ib = BD.gap_prompt(False, gap)
        assert len(tok.encode(build_prompt(ia))) == len(
            tok.encode(build_prompt(ib)))


def test_distance_fillers_use_same_binding_as_members():
    """Regression: raw filler content HVs (norm ~11) must not be bundled
    against pair HVs (norm ~1.6); fillers pass through the same binding."""
    from utils import select_device
    device = select_device("cpu")
    model, tok, _ = BX.load_variant_model("fixed_099", 42, device)
    cb_A = BX.content_hv(model, tok, "A")
    cb_X = BX.content_hv(model, tok, "X")
    step = BX.step_code_of(model, 0)
    pair = BX.pair_hv(("A", "X"), {"A": cb_A, "X": cb_X}, step,
                       "pos_stepbound", position=0)
    filler_bound = BX.bind_hv(
        BX.roll_by(BX.content_hv(model, tok, "D"), 4), step)
    filler_raw = BX.content_hv(model, tok, "D")
    # bound filler is the same ORDER as the pair (ratio < 3x),
    # raw filler would dominate ~50x in energy
    assert filler_bound.norm() / pair.norm() < 3.0
    assert (filler_raw.norm() ** 2) / (pair.norm() ** 2) > 20.0


def test_only_applied_stages_change_logits():
    """Regression: trace_norm/memory_input/residual/final_normed overrides
    are silent no-ops in forward_staged; applied stages are not."""
    import torch as _t
    from utils import select_device
    device = select_device("cpu")
    model, tok, _ = BX.load_variant_model("fixed_099", 42, device)
    ids = tok.encode("A is the X. B is the Y. Who is the X?")
    x = _t.tensor([ids], dtype=_t.long, device=device)
    model.eval()
    with _t.no_grad():
        ref, _ = model(x, return_diagnostics=True)
        for noop in ("block0.trace_norm", "block0.memory_input",
                     "block0.residual", "block1.memory_input",
                     "block1.residual", "final_normed"):
            got, _ = model(x, return_diagnostics=True,
                           interventions={noop: lambda old: _t.zeros_like(old)})
            assert _t.equal(ref, got), f"{noop} should be a silent no-op"
        got, _ = model(x, return_diagnostics=True,
                       interventions={"block1.trace":
                                      lambda old: _t.zeros_like(old)})
        assert not _t.equal(ref, got), "block1.trace zero must change logits"
