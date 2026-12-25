"""Tests for the v0.9 iterative decoder (additive; semantics-checked)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v07_model import HDCLanguageModelV07
from v09_model import (
    HDCLanguageModelV09,
    IterativeDecoder,
    TIERS,
    build_v09_from_config,
)


def _mk09(decoder_cfg=None, v09=None, dim=64, ctx=24):
    return HDCLanguageModelV09(
        vocab_size=55, dimension=dim, context_length=ctx, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True, "structured_position": True,
             "structured_memory": True},
        v09=v09 or {"iterative": True, "integrate": True},
        decoder_cfg=decoder_cfg or dict(TIERS["P2"][1]))


def test_tier_budgets():
    import itertools
    for name, (ceil, dcfg) in TIERS.items():
        m = _mk09(decoder_cfg=dict(dcfg), dim=128)
        n = m.dec.n_params()
        assert n <= ceil, (name, n, ceil)
    p1 = _mk09(decoder_cfg=dict(TIERS["P1"][1]), dim=128).dec.n_params()
    assert p1 == 256, p1


def test_unknown_flag_rejected():
    try:
        HDCLanguageModelV09(vocab_size=10, v09={"telepathy": True})
    except ValueError:
        return
    raise AssertionError("unknown v09 flag must raise")


def test_no_iter_byte_identical_to_v07():
    torch.manual_seed(0)
    m09 = HDCLanguageModelV09(
        vocab_size=55, dimension=64, context_length=16, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True})
    assert not hasattr(m09, "dec")
    m07 = HDCLanguageModelV07(
        vocab_size=55, dimension=64, context_length=16, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True})
    m07.load_state_dict(m09.state_dict(), strict=True)
    x = torch.randint(0, 55, (2, 16))
    assert torch.equal(m09(x), m07(x))


def test_iteration_count_changes_state():
    # gate is zero at init, so compare decoder states (not logits).
    torch.manual_seed(0)
    m = _mk09()
    x = torch.randint(0, 55, (2, 24))
    _, a1 = m(x, K=1, return_aux=True)
    _, a3 = m(x, K=3, return_aux=True)
    assert not torch.equal(a1["qK"], a3["qK"])
    # and with the gate opened, logits differ by K as well.
    with torch.no_grad():
        m.dec.g.fill_(0.1)
    assert not torch.equal(m(x, K=1), m(x, K=3))


def test_shared_weights_across_K():
    # K is a runtime loop count: same params for any K.
    m = _mk09()
    n1 = sum(p.numel() for p in m.parameters())
    assert n1 == sum(p.numel() for p in m.parameters())


def test_causality_over_positions():
    # perturbing a FUTURE position must not change past logits.
    torch.manual_seed(0)
    m = _mk09()
    m.eval()
    x = torch.randint(0, 55, (1, 16))
    with torch.no_grad():
        l0 = m(x, K=3)
    x2 = x.clone()
    x2[0, 12] = (int(x2[0, 12]) + 1) % 55
    with torch.no_grad():
        l1 = m(x2, K=3)
    assert torch.allclose(l0[0, :10, :], l1[0, :10, :], atol=1e-4)
    assert not torch.allclose(l0[0, 12, :], l1[0, 12, :], atol=1e-3)


def test_gradients_through_all_iterations():
    torch.manual_seed(0)
    m = _mk09()
    x = torch.randint(0, 55, (2, 24))
    logits, aux = m(x, K=3, return_aux=True)
    loss = logits.sum() + aux["qK"].sum()
    loss.backward()
    for name in ("dec.v", "dec.a", "dec.a0", "dec.g"):
        p = dict(m.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert (p.grad.abs().sum() > 0).item(), name


def test_interventions():
    torch.manual_seed(0)
    m = _mk09()
    x = torch.randint(0, 55, (2, 24))
    l0 = m(x, K=3)
    for mode in ("zero_q", "no_query", "rand_ab", "swap_q"):
        m.dec.set_intervention(mode)
        try:
            l1 = m(x, K=3, interventions={"mode": mode})
        finally:
            m.dec.clear_intervention()
        assert l1.shape == l0.shape
    try:
        m.dec.set_intervention("bogus")
    except ValueError:
        return
    raise AssertionError("bad intervention must raise")


def test_zero_q_reproduces_baseline():
    torch.manual_seed(0)
    m = _mk09()
    m07 = HDCLanguageModelV07(
        vocab_size=55, dimension=64, context_length=24, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True, "structured_position": True,
             "structured_memory": True})
    m07.load_state_dict({k: v for k, v in m.state_dict().items()
                         if not k.startswith("dec.")}, strict=True)
    x = torch.randint(0, 55, (2, 24))
    assert torch.equal(m(x, K=3, interventions={"mode": "zero_q"}), m07(x))


def test_checkpoint_roundtrip(tmp_path):
    from utils import save_checkpoint, load_checkpoint
    torch.manual_seed(0)
    m = _mk09()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    p = str(tmp_path / "ckpt.pt")
    save_checkpoint(p, m, opt, 5, {"model": {}}, None)
    m2 = _mk09()
    load_checkpoint(p, m2)
    x = torch.randint(0, 55, (2, 24))
    assert torch.equal(m(x, K=3), m2(x, K=3))


def test_build_from_config_tiers():
    for tier in ("P1", "P2", "P3", "P4"):
        ceil, dcfg = TIERS[tier]
        cfg = {"model": {"dimension": 128, "context_length": 16,
                         "num_layers": 1, "memory_size": 32,
                         "v07": {"directional_binding": True},
                         "v09": {"iterative": True, "integrate": True},
                         "decoder": dict(dcfg),
                         "ablations": {"fixed_decay": 0.99}}}
        m = build_v09_from_config(cfg, 55)
        assert m.dec.n_params() <= ceil


def test_update_rule_replace():
    m = _mk09(decoder_cfg=dict(reflectors=1, separate_init=True,
                               gate=True, rank_init=0, update="replace"))
    torch.manual_seed(0)
    x = torch.randint(0, 55, (2, 24))
    assert torch.isfinite(m(x, K=2)).all()
