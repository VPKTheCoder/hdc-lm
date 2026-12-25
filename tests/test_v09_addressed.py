"""Tests for the v0.9-R addressed decoder (targeted redesign; additive)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v09_model import (
    AddressedDecoder,
    HDCLanguageModelV09,
    TIERS,
    build_v09_from_config,
)


def _mkR(dim=64, ctx=24):
    return HDCLanguageModelV09(
        vocab_size=55, dimension=dim, context_length=ctx, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True, "structured_position": True,
             "structured_memory": True},
        v09={"iterative": True, "integrate": True},
        decoder_cfg=dict(TIERS["R"][1]))


def test_R_tier_budget():
    ceil, dcfg = TIERS["R"]
    m = _mkR(dim=128)
    n = m.dec.n_params()
    assert isinstance(m.dec, AddressedDecoder)
    assert n == 4 * 128 + 1, n
    assert n <= ceil, (n, ceil)


def test_R_rejects_tier_kwargs():
    try:
        HDCLanguageModelV09(vocab_size=10, v09={"iterative": True},
                            decoder_cfg={"kind": "addressed",
                                         "reflectors": 2})
    except ValueError:
        return
    raise AssertionError("addressed + tier kwargs must raise")


def test_R_unknown_kind_rejected():
    try:
        HDCLanguageModelV09(vocab_size=10, v09={"iterative": True},
                            decoder_cfg={"kind": "telepathy"})
    except ValueError:
        return
    raise AssertionError("unknown decoder kind must raise")


def test_R_default_kind_unchanged():
    from v09_model import IterativeDecoder
    m = HDCLanguageModelV09(vocab_size=10, v09={"iterative": True},
                            decoder_cfg=dict(TIERS["P2"][1]))
    assert isinstance(m.dec, IterativeDecoder)


def test_R_forward_shapes():
    torch.manual_seed(0)
    m = _mkR()
    x = torch.randint(0, 55, (2, 24))
    logits, aux = m(x, K=3, return_aux=True)
    assert logits.shape == (2, 24, 55)
    assert aux["qK"].shape == (2, 24, 64)
    assert len(aux["qs"]) == 24 and len(aux["qs"][-1]) == 4


def test_R_iteration_changes_state():
    torch.manual_seed(0)
    m = _mkR()
    x = torch.randint(0, 55, (2, 24))
    _, a1 = m(x, K=1, return_aux=True)
    _, a3 = m(x, K=3, return_aux=True)
    assert not torch.equal(a1["qK"], a3["qK"])


def test_R_causality_over_positions():
    torch.manual_seed(0)
    m = _mkR()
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


def test_R_gradients_to_all_params():
    torch.manual_seed(0)
    m = _mkR()
    x = torch.randint(0, 55, (2, 24))
    logits, aux = m(x, K=3, return_aux=True)
    (logits.sum() + aux["qK"].sum()).backward()
    for name in ("dec.v", "dec.a", "dec.a0", "dec.g", "dec.tau"):
        p = dict(m.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert (p.grad.abs().sum() > 0).item(), name


def test_R_interventions():
    torch.manual_seed(0)
    m = _mkR()
    x = torch.randint(0, 55, (2, 24))
    l0 = m(x, K=3)
    for mode in ("zero_q", "no_query", "rand_ab", "swap_q"):
        l1 = m(x, K=3, interventions={"mode": mode})
        assert l1.shape == l0.shape
    try:
        m.dec.set_intervention("bogus")
    except ValueError:
        return
    raise AssertionError("bad intervention must raise")


def test_R_deterministic():
    torch.manual_seed(0)
    m = _mkR()
    m.eval()
    x = torch.randint(0, 55, (2, 24))
    with torch.no_grad():
        assert torch.equal(m(x, K=3), m(x, K=3))


def test_R_checkpoint_roundtrip(tmp_path):
    from utils import save_checkpoint, load_checkpoint
    torch.manual_seed(0)
    m = _mkR()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    p = str(tmp_path / "ckpt.pt")
    save_checkpoint(p, m, opt, 5, {"model": {}}, None)
    m2 = _mkR()
    load_checkpoint(p, m2)
    x = torch.randint(0, 55, (2, 24))
    assert torch.equal(m(x, K=3), m2(x, K=3))


def test_R_build_from_config():
    cfg = {"model": {"dimension": 128, "context_length": 16,
                     "num_layers": 1, "memory_size": 32,
                     "v07": {"directional_binding": True},
                     "v09": {"iterative": True, "integrate": True},
                     "decoder": dict(TIERS["R"][1]),
                     "ablations": {"fixed_decay": 0.99}}}
    m = build_v09_from_config(cfg, 55)
    assert isinstance(m.dec, AddressedDecoder)
    assert m.dec.n_params() == 513
