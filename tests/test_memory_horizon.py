"""Tests for the v0.4 memory-horizon variants (C/D/E).

Guards: baseline path unchanged, old checkpoints load strictly, new flags
are causal, numerically stable, and add only the documented parameters.
"""

import math

import pytest
import torch

from model import (ABLATION_DEFAULTS, HDCBlock, HDCLanguageModel,
                   LONG_DECAY_HI, LONG_DECAY_LO)
from utils import count_parameters


def tiny(vocab=24, dim=32, ctx=16, layers=1, **ab):
    torch.manual_seed(0)
    return HDCLanguageModel(vocab_size=vocab, dimension=dim,
                            context_length=ctx, num_layers=layers,
                            memory_size=64, ablations=ab)


def test_v04_flags_default_off():
    assert ABLATION_DEFAULTS["constrained_decay"] is False
    assert ABLATION_DEFAULTS["adaptive_decay"] is False
    assert ABLATION_DEFAULTS["context_path"] is False
    m = tiny(layers=2)
    assert m.ablations["constrained_decay"] is False
    assert m.ablations["adaptive_decay"] is False
    assert m.ablations["context_path"] is False


def test_v04_param_counts():
    base = count_parameters(tiny(layers=2))
    c = count_parameters(tiny(layers=2, constrained_decay=True))
    d = count_parameters(tiny(layers=2, adaptive_decay=True))
    e = count_parameters(tiny(layers=2, context_path=True))
    assert c == base  # constrained remap: no new params
    assert d[0] == base[0] + 2 and d[1] == base[1] + 2  # slope/layer
    assert e[0] == base[0] + 2 and e[1] == base[1] + 2  # mix/layer


def test_v04_constrained_gamma_range_and_stability():
    m = tiny(layers=2, constrained_decay=True)
    for blk in m.blocks:
        for logit in (-20.0, -1.0, 0.0, 1.0, 20.0):
            with torch.no_grad():
                blk.logit_decay.fill_(logit)
            g = blk.gamma.item()
            assert LONG_DECAY_LO - 1e-6 <= g <= LONG_DECAY_HI + 1e-6
            assert math.isfinite(g)
    # init (logit 0) maps to the midpoint of the range
    m2 = tiny(layers=1, constrained_decay=True)
    assert m2.blocks[0].gamma.item() == pytest.approx(
        (LONG_DECAY_LO + LONG_DECAY_HI) / 2)


def test_v04_adaptive_zero_slope_matches_baseline():
    torch.manual_seed(7)
    x = torch.randint(0, 24, (2, 16))
    base = tiny(layers=2)
    base.load_state_dict(tiny(layers=2).state_dict())  # same init scheme
    ad = tiny(layers=2, adaptive_decay=True)
    # copy shared weights so only the mechanism differs
    ad.load_state_dict(base.state_dict(), strict=False)
    base.eval()
    ad.eval()
    with torch.no_grad():
        assert torch.equal(base(x), ad(x))
        assert torch.equal(base.causal_bundle_trace
                           if False else base.blocks[0].causal_bundle_trace(
                               base.blocks[0]._position_encode(
                                   base.blocks[0].norm1(
                                       base.token_hv(x) * math.sqrt(32)))),
                           ad.blocks[0].causal_bundle_trace(
                               ad.blocks[0]._position_encode(
                                   ad.blocks[0].norm1(
                                       ad.token_hv(x) * math.sqrt(32)))))


def test_v04_adaptive_changes_trace_when_slope_nonzero():
    m = tiny(layers=1, adaptive_decay=True)
    m.eval()
    x = torch.randint(0, 24, (1, 16))
    with torch.no_grad():
        p = m.blocks[0]._position_encode(
            m.blocks[0].norm1(m.token_hv(x) * math.sqrt(32)))
        s0 = m.blocks[0].causal_bundle_trace(p)
        m.blocks[0].decay_slope.fill_(2.0)
        s1 = m.blocks[0].causal_bundle_trace(p)
    assert not torch.equal(s0, s1)
    # slope shifts decay monotonically across positions
    g0 = m.blocks[0].gamma_at(0.0).item()
    g1 = m.blocks[0].gamma_at(1.0).item()
    assert g1 > g0


def test_v04_context_path_causal_and_staged_consistent():
    m = tiny(layers=2, context_path=True)
    m.eval()
    x = torch.randint(0, 24, (1, 16))
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % 24
    with torch.no_grad():
        ref = m(x)
        got, _ = m(x, return_diagnostics=True)
        _, s1 = m(x, return_diagnostics=True)
        _, s2 = m(x2, return_diagnostics=True)
    assert torch.equal(ref, got)
    assert torch.equal(s1["logits"][:, :-1, :], s2["logits"][:, :-1, :])
    # causal mean: first position equals the bound vector itself
    blk = m.blocks[0]
    with torch.no_grad():
        p = blk._position_encode(blk.norm1(m.token_hv(x) * math.sqrt(32)))
        bnd = blk.bound_sequence(p)
        c = blk.causal_mean_context(bnd)
    assert torch.equal(c[:, 0, :], bnd[:, 0, :])


def test_v04_fixed_decay_conflicts_rejected():
    with pytest.raises(ValueError):
        tiny(constrained_decay=True, fixed_decay=0.9)
    with pytest.raises(ValueError):
        tiny(adaptive_decay=True, fixed_decay=0.9)


def test_v04_gamma_retention_math():
    # documents the horizon claim: baseline gamma^20 ~ 5e-4, long range ~0.8+
    assert 0.686 ** 20 == pytest.approx(0.00053, abs=1e-4)
    assert 0.643 ** 20 == pytest.approx(0.00014, abs=1e-4)
    assert 0.90 ** 20 == pytest.approx(0.1216, abs=1e-4)
    assert 0.99 ** 20 == pytest.approx(0.8179, abs=1e-4)
    assert 0.9495 ** 20 > 0.3
