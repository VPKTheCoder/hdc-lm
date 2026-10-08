"""Directional (non-commutative) HDC binding for HDC-LM v0.7.

v0.6 diagnosis: the trace bundles commutative products
``bound = A (*) X = X (*) A``, so the representation encodes
"A and X co-occur" but never "A fills role X" / "A points to X".

This module implements the smallest principled fix: role and filler
occupy explicitly different representation subspaces -- realized as
two fixed, deterministic, invertible permutations -- BEFORE binding::

    role_hv   = R(content)      # R = roll(+D/4)
    filler_hv = F(content)      # F = roll(-D/4)

    bind(role, filler) = R(role) (*) F(filler)

Because ``R(x) != F(x)``, ``bind(A, X) != bind(X, A)`` even though
``(*)`` itself still commutes. Unbinding is directional too::

    unbind_role(bind(A, X), A)  -> F(X)   (recovers the filler)
    unbind_role(bind(A, X), X)  -> F(A)?? no: bind(A,X) (/) R(X)
                                    = R(A) (*) F(X) (/) R(X) = noise

Language use (causal, no parsing required): at each position ``t`` the
model binds the current content (role view) with the previous content
(filler view) -- an ordered adjacent-pair "edge" code::

    e_t = R(p_t) (*) F(p_{t-1}),   e_0 = R(p_0) (*) F(1) = R(p_0)

``F(1) = 1`` because rolling the all-ones vector is the identity, so
position 0 contributes the unary role view of the first token.
Every op is causal (``e_t`` uses only ``p_{<=t}``).

Structural positions (v0.7-C): token position ``t`` also selects one of
three fixed slot transforms ``S_{t mod 3}`` applied before the R/F
split, so subject/relation/object-like slots are geometrically
distinct without any parsing::

    p'_t = S_{t mod 3}(p_t),   S in {roll(0), roll(+D/6), roll(-D/6)}

All transforms are fixed permutations: zero parameters, exactly
invertible, gradient-friendly (reindexing). Dimensionality is unchanged.
"""

import torch

# ---------------------------------------------------------------------------
# fixed transform schedules (functions of D so any dimension works)
# ---------------------------------------------------------------------------


def role_shift(dim: int) -> int:
    """Roll applied to the role constituent."""
    return dim // 4


def filler_shift(dim: int) -> int:
    """Roll applied to the filler constituent (distinct from role_shift)."""
    return -(dim // 4)


def slot_shift(dim: int, slot: int) -> int:
    """Roll for structural slot ``slot`` (slot mod 3).

    Slots 0/1/2 map to rolls 0/+D/6/-D/6: three well-separated,
    deterministic, invertible position classes.
    """
    s = int(slot) % 3
    if s == 0:
        return 0
    if s == 1:
        return dim // 6
    return -(dim // 6)


def resonance_shift(dim: int) -> int:
    """Roll magnitude for the structured-memory resonance term (v0.7-D)."""
    return max(1, dim // 8)


# ---------------------------------------------------------------------------
# views
# ---------------------------------------------------------------------------


def role_view(x: torch.Tensor) -> torch.Tensor:
    """R(x): role subspace projection (fixed permutation)."""
    return torch.roll(x, shifts=role_shift(x.size(-1)), dims=-1)


def filler_view(x: torch.Tensor) -> torch.Tensor:
    """F(x): filler subspace projection (fixed permutation)."""
    return torch.roll(x, shifts=filler_shift(x.size(-1)), dims=-1)


def slot_view(x: torch.Tensor, slot: int) -> torch.Tensor:
    """S_slot(x): structural-slot projection (fixed permutation)."""
    return torch.roll(x, shifts=slot_shift(x.size(-1), slot), dims=-1)


def unrole_view(x: torch.Tensor) -> torch.Tensor:
    """R^{-1}(x): inverse role projection."""
    return torch.roll(x, shifts=-role_shift(x.size(-1)), dims=-1)


def unfiller_view(x: torch.Tensor) -> torch.Tensor:
    """F^{-1}(x): inverse filler projection."""
    return torch.roll(x, shifts=-filler_shift(x.size(-1)), dims=-1)


# ---------------------------------------------------------------------------
# binding / unbinding
# ---------------------------------------------------------------------------


def directional_bind(role: torch.Tensor, filler: torch.Tensor) -> torch.Tensor:
    """bind(role, filler) = R(role) (*) F(filler).

    Non-commutative across arguments: bind(A, X) != bind(X, A).
    Broadcasting follows torch semantics; differentiable.
    """
    return role_view(role) * filler_view(filler)


def _guarded_div(a: torch.Tensor, b: torch.Tensor,
                 eps: float = 1e-6) -> torch.Tensor:
    denom = b.clone()
    tiny = denom.abs() < eps
    denom[tiny] = eps
    return torch.where(tiny, torch.zeros_like(a), a / denom)


def unbind_role(bound: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
    """Recover the filler view: bound (/) R(role) ~= F(filler)."""
    return _guarded_div(bound, role_view(role))


def unbind_filler(bound: torch.Tensor, filler: torch.Tensor) -> torch.Tensor:
    """Recover the role view: bound (/) F(filler) ~= R(role)."""
    return _guarded_div(bound, filler_view(filler))


# ---------------------------------------------------------------------------
# sequence edge encoding (causal; what the LM actually bundles)
# ---------------------------------------------------------------------------


def edge_sequence(p: torch.Tensor, use_slots: bool = False) -> torch.Tensor:
    """Per-position directional edge codes. p: [B, T, D] -> e: [B, T, D].

    e_t = R(p'_t) (*) F(p'_{t-1}), p' = slot-transformed p when
    ``use_slots`` else p. e_0 uses the all-ones filler predecessor, i.e.
    e_0 = R(p'_0) (unary role view of the first token).

    Causal: e_t depends only on p_{<=t}. Zero parameters.
    """
    if p.dim() != 3:
        raise ValueError(f"edge_sequence expects [B, T, D], got {tuple(p.shape)}")
    b, t, d = p.shape
    if use_slots:
        rolls = [slot_shift(d, i) for i in range(t)]
        ps = torch.empty_like(p)
        for i in range(t):
            ps[:, i, :] = (torch.roll(p[:, i, :], shifts=rolls[i], dims=-1)
                           if rolls[i] else p[:, i, :])
    else:
        ps = p
    r = role_view(ps)
    f = filler_view(ps)
    out = torch.empty_like(p)
    out[:, 0, :] = r[:, 0, :]  # F(ones) == ones
    if t > 1:
        out[:, 1:, :] = r[:, 1:, :] * f[:, :-1, :]
    return out


def symmetric_edge_sequence(p: torch.Tensor) -> torch.Tensor:
    """Commutative control: e_t = p_t (*) p_{t-1} (no R/F separation).

    Used to prove the R/F split -- not recurrence or bigrams -- carries
    directionality (must fail L10-style direction tests).
    """
    if p.dim() != 3:
        raise ValueError(f"symmetric_edge_sequence expects [B, T, D], got {tuple(p.shape)}")
    out = torch.empty_like(p)
    out[:, 0, :] = p[:, 0, :]
    if p.size(1) > 1:
        out[:, 1:, :] = p[:, 1:, :] * p[:, :-1, :]
    return out


# ---------------------------------------------------------------------------
# diagnostics helpers (pure functions; also used by tests and readouts)
# ---------------------------------------------------------------------------


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Scalar cosine similarity between two vectors."""
    return float(torch.nn.functional.cosine_similarity(
        a.flatten(), b.flatten(), dim=0).item())


def bundle_decay(vecs: torch.Tensor, gamma: float) -> torch.Tensor:
    """Discount-bundle a [T, D] edge/pair sequence: s = sum_t g^(T-1-t) v_t.

    Matches HDCBlock.causal_bundle_trace's final position exactly
    (verified by tests); used for exact-geometry key reconstruction.
    """
    t = vecs.size(0)
    weights = torch.tensor([gamma ** (t - 1 - i) for i in range(t)],
                           dtype=vecs.dtype, device=vecs.device)
    return (vecs * weights.unsqueeze(-1)).sum(dim=0)
