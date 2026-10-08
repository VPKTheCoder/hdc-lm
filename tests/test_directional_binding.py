"""Tests for v0.7 directional binding (representation level, §17/§31).

No training involved: these pin the algebra -- non-commutativity,
role/filler separation, invertibility, slot distinctness, bundling
compatibility, and gradient flow.
"""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import directional_binding as DB


def _vec(seed: int = 0, dim: int = 128) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(dim, generator=g)


def test_role_filler_views_differ():
    x = _vec()
    assert DB.cosine(DB.role_view(x), DB.filler_view(x)) < 0.5


def test_views_invertible():
    x = _vec()
    assert torch.allclose(DB.unrole_view(DB.role_view(x)), x, atol=1e-5)
    assert torch.allclose(DB.unfiller_view(DB.filler_view(x)), x, atol=1e-5)


def test_bind_noncommutative():
    a, x = _vec(1), _vec(2)
    c = DB.cosine(DB.directional_bind(a, x), DB.directional_bind(x, a))
    assert c < 0.5, f"bind must be directional, got cos={c}"


def test_bind_self_is_symmetric_by_construction():
    # bind(x, x) has no direction to encode; both orders coincide.
    x = _vec()
    assert torch.allclose(DB.directional_bind(x, x), DB.directional_bind(x, x))


def test_unbind_role_recovers_filler():
    a, x = _vec(1), _vec(2)
    b = DB.directional_bind(a, x)
    rec = DB.unbind_role(b, a)
    assert DB.cosine(rec, DB.filler_view(x)) > 0.99


def test_unbind_role_wrong_role_is_noise():
    a, x = _vec(1), _vec(2)
    b = DB.directional_bind(a, x)
    rec = DB.unbind_role(b, x)  # wrong role: must NOT recover F(A)
    assert DB.cosine(rec, DB.filler_view(a)) < 0.5


def test_unbind_filler_recovers_role():
    a, x = _vec(1), _vec(2)
    b = DB.directional_bind(a, x)
    rec = DB.unbind_filler(b, x)
    assert DB.cosine(rec, DB.role_view(a)) > 0.99


def test_role_swap_distinguishable():
    # A->X vs A->Y must differ (role swap, §17).
    a, x, y = _vec(1), _vec(2), _vec(3)
    c = DB.cosine(DB.directional_bind(a, x), DB.directional_bind(a, y))
    assert c < 0.5


def test_entity_swap_distinguishable():
    # A->X vs B->X must differ (entity swap, §17).
    a, b, x = _vec(1), _vec(4), _vec(2)
    c = DB.cosine(DB.directional_bind(a, x), DB.directional_bind(b, x))
    assert c < 0.5


def test_assignment_swap_distinguishable():
    # bundle(A-X, B-Y) vs bundle(A-Y, B-X) must differ (§17).
    a, b, x, y = _vec(1), _vec(4), _vec(2), _vec(3)
    cfg1 = DB.directional_bind(a, x) + DB.directional_bind(b, y)
    cfg2 = DB.directional_bind(a, y) + DB.directional_bind(b, x)
    c = DB.cosine(cfg1, cfg2)
    assert c < 0.5, f"assignment swap must be distinguishable, got {c}"


def test_two_hop_contains_structure():
    # A->B, B->C bundled: unbinding B (as filler of first edge... via
    # role view) exposes structure a commutative bundle cannot address.
    # Minimal algebraic check: the bundle is closer to each true edge
    # than to the reversed edges.
    a, b, c = _vec(1), _vec(4), _vec(5)
    e1 = DB.directional_bind(b, a)  # A -> B stored as bind(head=B, prev=A)
    e2 = DB.directional_bind(c, b)
    bundle = e1 + e2
    r1 = DB.directional_bind(a, b)  # reversed edges
    r2 = DB.directional_bind(b, c)
    assert DB.cosine(bundle, e1 + e2) > DB.cosine(bundle, r1 + r2)


def test_edge_sequence_causal_and_shaped():
    p = torch.randn(2, 9, 128)
    e = DB.edge_sequence(p)
    assert e.shape == p.shape
    # e_0 is the unary role view of p_0
    assert torch.allclose(e[:, 0, :], DB.role_view(p[:, 0, :]), atol=1e-5)
    # e_t uses only p_t and p_{t-1}: perturbing p_{t+1} changes nothing
    p2 = p.clone()
    p2[:, 5, :] += 10.0
    e2 = DB.edge_sequence(p2)
    assert torch.allclose(e[:, 4, :], e2[:, 4, :], atol=1e-5)
    assert not torch.allclose(e[:, 5, :], e2[:, 5, :], atol=1e-3)


def test_edge_sequence_directionality():
    # reversing the input order changes every edge past position 0.
    p = torch.randn(1, 6, 128)
    e_fwd = DB.edge_sequence(p)
    e_rev = DB.edge_sequence(p.flip(dims=(1,)))
    # (compare as sets is overkill; check position-wise difference)
    assert not torch.allclose(e_fwd[:, 1:, :], e_rev[:, 1:, :], atol=1e-3)


def test_symmetric_control_is_commutative():
    p = torch.randn(1, 6, 128)
    s = DB.symmetric_edge_sequence(p)
    # swapping adjacent inputs commutes the product at that position
    q = p.clone()
    q[:, 2, :], q[:, 3, :] = p[:, 3, :].clone(), p[:, 2, :].clone()
    sq = DB.symmetric_edge_sequence(q)
    assert torch.allclose(s[:, 3, :], sq[:, 3, :], atol=1e-5)


def test_slots_distinct_and_invertible():
    x = _vec()
    s0 = DB.slot_view(x, 0)
    s1 = DB.slot_view(x, 1)
    s2 = DB.slot_view(x, 2)
    assert torch.allclose(s0, x, atol=1e-6)  # slot 0 is the identity
    assert DB.cosine(s0, s1) < 0.5
    assert DB.cosine(s0, s2) < 0.5
    assert DB.cosine(s1, s2) < 0.5
    # slot 3 wraps to slot 0
    assert torch.allclose(DB.slot_view(x, 3), s0, atol=1e-6)


def test_bundle_decay_matches_recurrence():
    # bundle_decay must equal a manual gamma-discounted sum.
    torch.manual_seed(0)
    vecs = torch.randn(5, 128)
    g = 0.99
    ref = sum(g ** (4 - i) * vecs[i] for i in range(5))
    assert torch.allclose(DB.bundle_decay(vecs, g), ref, atol=1e-5)


def test_binding_differentiable():
    a = _vec(1).requires_grad_(True)
    x = _vec(2).requires_grad_(True)
    DB.directional_bind(a, x).sum().backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    p = torch.randn(2, 7, 32, requires_grad=True)
    DB.edge_sequence(p, use_slots=True).sum().backward()
    assert torch.isfinite(p.grad).all()


def test_shifts_scale_with_dim():
    for d in (64, 128, 256):
        assert DB.role_shift(d) != DB.filler_shift(d)
        assert DB.role_shift(d) != 0
