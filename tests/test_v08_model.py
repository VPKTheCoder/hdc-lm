"""Tests for the v0.8 utilization mechanism (additive).

Covers: flag validation, init-equivalence to v0.7 (zero-init gate),
parameter budget (exactly 2D), gradient flow through q/r/g, aux output
shapes, intervention API, integrate on/off semantics, checkpoint
roundtrip + old-checkpoint compat, and a training-step smoke test.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v07_model import HDCLanguageModelV07
from v08_model import (
    HDCLanguageModelV08,
    UtilizationModule,
    build_v08_from_config,
)


def _mk08(v08=None, v07=None, dim=64, ctx=24):
    return HDCLanguageModelV08(
        vocab_size=55, dimension=dim, context_length=ctx, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07=v07 or {"directional_binding": True, "structured_position": True,
                    "structured_memory": True},
        v08=v08 or {"utilization": True, "integrate": True})


def test_unknown_v08_flag_rejected():
    try:
        _mk08(v08={"telepathy": True})
    except ValueError:
        return
    raise AssertionError("unknown v08 flag must raise")


def test_param_budget_exactly_2d():
    m = _mk08()
    n_util = sum(p.numel() for p in m.util.parameters())
    assert n_util == 2 * 64, n_util
    total = sum(p.numel() for p in m.parameters())
    m07 = HDCLanguageModelV07(
        vocab_size=55, dimension=64, context_length=24, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True, "structured_position": True,
             "structured_memory": True})
    base = sum(p.numel() for p in m07.parameters())
    assert total - base == 128, (total, base)


def _mk07(dim=64, ctx=24):
    return HDCLanguageModelV07(
        vocab_size=55, dimension=dim, context_length=ctx, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True, "structured_position": True,
             "structured_memory": True})


def test_init_equivalent_to_v07_when_not_integrated():
    # integrate=False => LM path starts EXACTLY at v0.7 (unit gate only
    # affects the integrated path).
    torch.manual_seed(0)
    m08 = _mk08(v08={"utilization": True, "integrate": False})
    m07 = _mk07()
    m07.load_state_dict({k: v for k, v in m08.state_dict().items()
                         if not k.startswith("util.")}, strict=True)
    x = torch.randint(0, 55, (2, 24))
    assert torch.equal(m08(x), m07(x))


def test_integrated_path_live_at_init():
    # integrate=True (unit gate): r-path contributes from step 0, and
    # zeroing r reproduces the v0.7 baseline exactly (causal-test anchor).
    torch.manual_seed(0)
    m08 = _mk08(v08={"utilization": True, "integrate": True})
    m07 = _mk07()
    m07.load_state_dict({k: v for k, v in m08.state_dict().items()
                         if not k.startswith("util.")}, strict=True)
    x = torch.randint(0, 55, (2, 24))
    assert not torch.equal(m08(x), m07(x))
    m08.util.set_intervention("zero_r")
    try:
        assert torch.equal(m08(x), m07(x))
    finally:
        m08.util.clear_intervention()


def test_no_util_flags_byte_identical():
    torch.manual_seed(3)
    m08 = HDCLanguageModelV08(
        vocab_size=55, dimension=64, context_length=16, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True})
    assert not hasattr(m08, "util")
    m07 = HDCLanguageModelV07(
        vocab_size=55, dimension=64, context_length=16, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True})
    m07.load_state_dict(m08.state_dict(), strict=True)
    x = torch.randint(0, 55, (2, 16))
    assert torch.equal(m08(x), m07(x))


def test_integrate_off_ignores_r():
    torch.manual_seed(0)
    m = _mk08(v08={"utilization": True, "integrate": False})
    x = torch.randint(0, 55, (2, 24))
    logits, aux = m(x, return_aux=True)
    assert aux is not None and set(aux) == {"q", "r", "R", "s", "h"}
    assert aux["r"].shape == (2, 24, 64)
    # with integrate=False, zeroing r must not change logits
    m.util.set_intervention("zero_r")
    try:
        logits2 = m(x)
    finally:
        m.util.clear_intervention()
    assert torch.equal(logits, logits2)


def test_householder_is_rotation():
    from v08_model import householder
    torch.manual_seed(0)
    v = torch.randn(64)
    x = torch.randn(4, 64)
    y = householder(x, v)
    # orthogonal: norms preserved
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-4)
    # involution: H(H(x)) == x
    assert torch.allclose(householder(y, v), x, atol=1e-4)
    y.requires_grad_(True)
    v2 = v.clone().detach().requires_grad_(True)
    householder(y, v2).sum().backward()
    assert torch.isfinite(v2.grad).all()


def test_interventions_validated():
    u = UtilizationModule(32)
    for bad in ("freeze", "", 123):
        try:
            u.set_intervention(bad)
        except ValueError:
            continue
        raise AssertionError(f"intervention {bad!r} must raise")


def test_no_query_changes_r():
    torch.manual_seed(0)
    u = UtilizationModule(32)
    s = torch.randn(2, 5, 32)
    h = torch.randn(2, 5, 32)
    r0 = u(s, h, return_parts=True)[1]["r"]
    u.set_intervention("no_query")
    try:
        r1 = u(s, h, return_parts=True)[1]["r"]
    finally:
        u.clear_intervention()
    assert not torch.allclose(r0, r1)
    # no_query: q == ones, so r == s (*) roll(ones) == s
    assert torch.allclose(r1, s, atol=1e-5)


def test_shared_weights_across_positions():
    # same (v, a) applied at every position; prefix bundle is causal:
    # changing a FUTURE input must not change past outputs.
    torch.manual_seed(0)
    u = UtilizationModule(32)
    s = torch.randn(1, 6, 32)
    h = torch.randn(1, 6, 32)
    o1 = u(s, h)
    h2 = h.clone()
    h2[:, 5, :] += 10.0
    s2 = s.clone()
    s2[:, 5, :] += 10.0
    o2 = u(s2, h2)
    assert torch.allclose(o1[:, :5, :], o2[:, :5, :], atol=1e-4)
    assert not torch.allclose(o1[:, 5, :], o2[:, 5, :], atol=1e-3)


def test_gradients_flow_to_a_and_v():
    torch.manual_seed(0)
    m = _mk08()
    x = torch.randint(0, 55, (2, 24))
    logits, aux = m(x, return_aux=True)
    loss = logits.sum() + aux["r"].sum()
    loss.backward()
    assert torch.isfinite(m.util.a.grad).all()
    assert torch.isfinite(m.util.v.grad).all()
    assert (m.util.a.grad.abs().sum() > 0).item()
    assert (m.util.v.grad.abs().sum() > 0).item()


def test_structural_style_loss_differentiable():
    # contrastive filler-match over r (the v08 structural loss shape).
    torch.manual_seed(0)
    m = _mk08()
    x = torch.randint(0, 55, (2, 24))
    _, aux = m(x, return_aux=True)
    r = aux["r"][:, -1, :]
    keys = torch.randn(5, 64)
    scores = (r / (r.norm(dim=-1, keepdim=True) + 1e-8)) @ (
        keys / (keys.norm(dim=-1, keepdim=True) + 1e-8)).T / 0.1
    loss = torch.nn.functional.cross_entropy(
        scores, torch.tensor([1, 3]))
    loss.backward()
    assert torch.isfinite(m.util.a.grad).all()


def test_checkpoint_roundtrip(tmp_path):
    from utils import save_checkpoint, load_checkpoint
    torch.manual_seed(0)
    m = _mk08()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    p = str(tmp_path / "ckpt.pt")
    save_checkpoint(p, m, opt, 5, {"model": {}}, None)
    m2 = _mk08()
    load_checkpoint(p, m2)
    x = torch.randint(0, 55, (2, 24))
    assert torch.equal(m(x), m2(x))
    assert torch.equal(m.util.a, m2.util.a)


def test_old_v07_checkpoint_loads_nonstrict():
    torch.manual_seed(0)
    m07 = HDCLanguageModelV07(
        vocab_size=55, dimension=64, context_length=16, num_layers=2,
        memory_size=64, ablations={"fixed_decay": 0.99},
        v07={"directional_binding": True, "structured_position": True,
             "structured_memory": True})
    m08 = _mk08()
    missing, unexpected = m08.load_state_dict(m07.state_dict(),
                                              strict=False)
    assert sorted(missing) == ["util.a", "util.v"], missing
    assert unexpected == []


def test_pivot_init_and_ablation():
    import math
    from tokenizer import CharTokenizer
    from v08_model import pivot_vector
    torch.manual_seed(0)
    tok = CharTokenizer.load("data/synthetic/tokenizer.json")
    m = _mk08()
    p = pivot_vector(m, tok, "to")
    assert p.shape == (64,)
    m.util.reset_pivot(p)
    assert torch.allclose(m.util.a,
                          p / (p.abs().mean() + 1e-8), atol=1e-5)
    # pivot is init-only: a still learns (grad flows)
    x = torch.randint(0, 55, (2, 24))
    _, aux = m(x, return_aux=True)
    aux["r"].sum().backward()
    assert (m.util.a.grad.abs().sum() > 0).item()


def test_build_from_config():
    cfg = {"model": {"dimension": 64, "context_length": 16, "num_layers": 1,
                     "memory_size": 32,
                     "v07": {"directional_binding": True},
                     "v08": {"utilization": True, "integrate": True},
                     "ablations": {"fixed_decay": 0.99}}}
    m = build_v08_from_config(cfg, 55)
    assert m.v08_label().startswith("directional_binding+")
    assert "integrate" in m.v08_label() and "utilization" in m.v08_label()


def test_training_step_smoke():
    torch.manual_seed(0)
    m = _mk08()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    x = torch.randint(0, 55, (4, 24))
    y = torch.randint(0, 55, (4, 24))
    from model import HDCLanguageModel
    l0 = HDCLanguageModel.causal_loss(m(x), y).item()
    for _ in range(3):
        opt.zero_grad()
        loss = HDCLanguageModel.causal_loss(m(x), y)
        (loss + aux_r(m, x)).backward()
        opt.step()
    l1 = HDCLanguageModel.causal_loss(m(x), y).item()
    assert l1 < l0


def aux_r(m, x):
    _, aux = m(x, return_aux=True)
    return aux["r"].sum() * 0.0
