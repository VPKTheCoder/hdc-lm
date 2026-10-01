"""Continuous-valued HDC primitives (differentiable, gradient-friendly).

Representation: H in R^D (dense hypervectors, float32).

Ops:
  bind(a, b)      = a * b            (element-wise multiplication)
  bundle(*vecs)   = sum(vecs)        (optionally normalized)
  permute(x)      = deterministic roll (differentiable permutation for order encoding)
  similarity(a,b) = cosine similarity (normalized dot product)

No torch.sign() in the trainable path (it would kill gradients).
"""

import torch


def bind(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element-wise binding. Supports broadcasting; differentiable."""
    return a * b


def bundle(*vecs: torch.Tensor, normalize: bool = False, dim: int = -1) -> torch.Tensor:
    """Continuous bundling = sum. Optionally L2-normalize the result.

    Args:
        vecs: tensors of identical shape to superpose.
        normalize: if True, return unit-length bundle (stabilizes deep stacks).
        dim: normalization dim (only used when normalize=True).
    """
    if len(vecs) == 0:
        raise ValueError("bundle() requires at least one tensor")
    out = vecs[0]
    for v in vecs[1:]:
        out = out + v
    if normalize:
        out = torch.nn.functional.normalize(out, p=2, dim=dim, eps=1e-8)
    return out


def bundle_normalized_sum(x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Bundle a set of vectors along dim -2 with optional weights, then normalize.

    Args:
        x: [..., N, D] set of N hypervectors.
        weights: [..., N] or [N] superposition weights (default uniform).
    Returns:
        [..., D] normalized bundle.
    """
    if weights is None:
        s = x.sum(dim=-2)
    else:
        s = (x * weights.unsqueeze(-1)).sum(dim=-2)
    return torch.nn.functional.normalize(s, p=2, dim=-1, eps=1e-8)


def permute(x: torch.Tensor, shift: int = 1, dim: int = -1) -> torch.Tensor:
    """Deterministic permutation via circular roll.

    Differentiable (just a reindexing). Invertible: unpermute(permute(x)) == x.
    Args:
        x: [..., D] hypervector(s).
        shift: number of positions to roll. May be negative.
        dim: dimension to roll along (default last).
    """
    if shift == 0:
        return x
    return torch.roll(x, shifts=shift, dims=dim)


def unpermute(x: torch.Tensor, shift: int = 1, dim: int = -1) -> torch.Tensor:
    """Inverse of permute()."""
    return permute(x, shift=-shift, dim=dim)


def permute_by_position(x: torch.Tensor, base_shift: int = 1) -> torch.Tensor:
    """Apply position-dependent permutation: position t is rolled by t * base_shift.

    Args:
        x: [B, T, D] sequence of hypervectors.
        base_shift: roll stride per position step.
    Returns:
        [B, T, D] with x[:, t, :] rolled by t * base_shift.
    """
    if x.dim() != 3:
        raise ValueError(f"permute_by_position expects [B, T, D], got {tuple(x.shape)}")
    b, t, d = x.shape
    shifts = (torch.arange(t, device=x.device) * base_shift) % d
    out = torch.empty_like(x)
    for i in range(t):
        out[:, i, :] = torch.roll(x[:, i, :], shifts=int(shifts[i].item()), dims=-1)
    return out


def cosine_similarity(a: torch.Tensor, b: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Cosine similarity (normalized dot product) along dim. Range [-1, 1]."""
    return torch.nn.functional.cosine_similarity(a, b, dim=dim, eps=eps)


def dot_similarity(a: torch.Tensor, b: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Raw dot-product similarity (unnormalized)."""
    return (a * b).sum(dim=dim)
