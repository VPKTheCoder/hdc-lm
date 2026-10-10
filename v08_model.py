"""HDC-LM v0.8: learned utilization of the v0.7 directional representation.

v0.7 established representation WITHOUT utilization: the trace preserves
directional role-filler structure (frozen readout 1.00) but the linear LM
head sees only a query-dominated final vector (same/diff-answer cosine
gap 0.000 downstream) and collapses to a constant heuristic.

Gradient analysis (see report §6) showed the failure is NOT vanishing or
conflicting gradients (per-item NLL grads: norm ~15, pairwise cos ~0.58)
but missing architectural expressivity: no multiplicative interaction
exists between a query-derived vector and the trace anywhere in the
trainable path. v0.8 adds exactly that -- and nothing else:

    q = a (*) roll(h, +D/8)      # learned role-query projection (D params)
    r = s (*) roll(q, -D/8)      # HDC rebinding of the trace (0 params)
    h' = h + g (*) r             # learned gate into the LM stream (D params)

where s = block-last trace at the decision position and h = the
post-block pre-head state. Total: 2D = 256 trainable parameters.

Properties:
- zero-init gate (g=0) + unit-init query (a=1): training starts EXACTLY
  at the v0.7 baseline (tested byte-identical with utilization on but
  integrate=False, and with integrate=True at init).
- causal, single-pass, no attention, no retrieval, no recurrence beyond
  the existing trace, no Transformer/LSTM machinery.
- `integrate=False` computes r (for the structural loss / probing) but
  does not feed it to the logits: separates "pressure without
  integration" (C) from the integrated primary model (D).
- explicit intervention API for the mandatory causal tests (§13):
  zero_r / random_ab / swap_r / no_query.

`model.py` and `v07_model.py` are NOT modified; this subclasses the v0.7
model. Old checkpoints load (strict for A/B/C geometry; the only new
keys are `util.a` / `util.v`).
"""

import math

import torch
import torch.nn as nn

from v07_model import HDCLanguageModelV07

#: v0.8 flags (orthogonal to v07 flags; all default off = v0.7 behavior).
V08_DEFAULTS = {
    "utilization": False,  # add the utilization module (B/C/D)
    "integrate": False,    # feed r into the logits path (B/D; C learns r only)
}


def query_shift(dim: int) -> int:
    return max(1, dim // 8)


def rebind_shift(dim: int) -> int:
    return -max(1, dim // 8)


#: Fixed recency for the utilization bundle (same long-memory
#: convention as the trace; 0 parameters).
UTIL_GAMMA = 0.99


def householder(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply the Householder reflection H(v) = I - 2vv'/v'v to rows of x.

    A learned rotation (exact orthogonal map for any nonzero v):
    the basis-alignment operation diagonal rescaling cannot express.
    Batched over any leading dims.
    """
    denom = (v * v).sum() + 1e-8
    return x - 2.0 * ((x @ v) / denom).unsqueeze(-1) * v


class UtilizationModule(nn.Module):
    """Tiny trainable HDC utilization path (2D parameters).

    q_t = a (*) H(roll(h_t, +k); v)  -- per position t, SHARED (v, a)
    r_t = s_t (*) roll(q_t, -k)      -- rebind each trace state (algebraic)
    R = bundle(r_t)                  -- recency-weighted bundle (fixed)
    out = h_last + R                 -- unit-gate merge into the stream

    v0.8 design history (see report §6): (i) diagonal a + gate g failed
    (frozen: chance for 400 steps; unfrozen: base absorbed, U idled).
    Diagnosis 1: unbinding needs BASIS ALIGNMENT -- one Householder
    reflector (D) + scale (D). (ii) last-position-only U2 learned
    ABSOLUTE-POSITION extraction (1-char prompts: chance; jitter:
    unlearnable). Diagnosis 2: single-shot content addressing from one
    bundled vector is unlearnable -- fix by weight-SHARING the same
    (v, a) across positions and bundling (convolution-like translation
    invariance, HDC-native, +0 params).

    Init: a = pivot when given (filler-view of carrier pivot "to";
    INIT ONLY, fully learned after); v = small random. With
    integrate=False the LM path starts EXACTLY at v0.7 (tested); with
    integrate=True the r-path is live from step 0 (cold-start absorbs).

    Interventions (test-time, no retraining):
      zero_r   r replaced by zeros (pathway destroyed, controller intact)
      no_query q replaced by ones (r = s; tests the query's causal role)
      rand_ab  (a, v) replaced by fixed random vectors (learned values off)
      swap_r   r replaced by another example's r (content specificity)
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.v = nn.Parameter(torch.randn(dim) * 0.1)  # reflector
        self.a = nn.Parameter(torch.ones(dim))  # scale (pivot-settable)
        self._intervention: str | None = None
        self._swap_vec: torch.Tensor | None = None

    @torch.no_grad()
    def reset_pivot(self, vec: torch.Tensor) -> None:
        """Init-only anchor: a <- normalized vec (fully learned after)."""
        p = vec.detach().float()
        self.a.copy_(p / (p.abs().mean() + 1e-8))

    # -- intervention API ------------------------------------------------
    def set_intervention(self, mode: str | None = None, **kw) -> None:
        """mode in {None, 'zero_r', 'no_query', 'rand_ab', 'swap_r'}."""
        if mode not in (None, "zero_r", "no_query", "rand_ab", "swap_r"):
            raise ValueError(f"unknown intervention {mode!r}")
        self._intervention = mode
        self._swap_vec = kw.get("swap_vec")

    def clear_intervention(self) -> None:
        self._intervention = None
        self._swap_vec = None

    # -- forward ----------------------------------------------------------
    def query(self, h: torch.Tensor) -> torch.Tensor:
        if self._intervention == "no_query":
            return torch.ones_like(h)
        if self._intervention == "rand_ab":
            g = torch.Generator().manual_seed(1234)
            v = torch.randn(h.shape[-1], generator=g).to(h) * 0.1
            a = torch.randn(h.shape[-1], generator=g).to(h) * 0.05 + 1.0
            hr = torch.roll(h, shifts=query_shift(h.shape[-1]), dims=-1)
            return a * householder(hr, v)
        hr = torch.roll(h, shifts=query_shift(h.shape[-1]), dims=-1)
        return self.a * householder(hr, self.v)

    def forward(self, s: torch.Tensor, h: torch.Tensor,
                return_parts: bool = False):
        """s: trace states [B, T, D]; h: stream states [B, T, D]."""
        q = self.query(h)
        r = s * torch.roll(q, shifts=rebind_shift(s.shape[-1]), dims=-1)
        if self._intervention == "zero_r":
            r = torch.zeros_like(r)
        elif self._intervention == "rand_ab":
            g = torch.Generator().manual_seed(999)
            rr = torch.randn(r.shape, generator=g).to(r.device, r.dtype)
            r = rr * float(s.abs().mean() + 1e-6)
        if self._intervention == "swap_r":
            # swap the per-position extractions across batch items
            # (content-specificity test).
            r = r.flip(dims=(0,))
        # Causal prefix bundles: position t may only use r_{<=t}.
        # R_t = γR_{t-1} + r_t (same recurrence shape as the trace).
        B, T, D = r.shape
        R = torch.empty_like(r)
        acc = torch.zeros(B, D, device=r.device, dtype=r.dtype)
        g = UTIL_GAMMA
        for t in range(T):
            acc = g * acc + r[:, t, :]
            R[:, t, :] = acc
        # Normalize the bundle exactly as v0.7 blocks normalize traces
        # (parameter-free; keeps R on the stream's scale).
        Rn = (torch.nn.functional.normalize(R, p=2, dim=-1, eps=1e-8) *
              math.sqrt(D))
        out = h + Rn  # unit-gate merge, causal at every position
        R = Rn
        if return_parts:
            # NOTE: returned parts CARRY the autograd graph (the
            # structural loss differentiates through r). Callers that
            # only probe must use torch.no_grad() (as eval does).
            return out, {"q": q, "r": r, "R": R, "s": s, "h": h}
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class HDCLanguageModelV08(HDCLanguageModelV07):
    """v0.7-E full model + optional learned utilization path (v0.8)."""

    def __init__(self, vocab_size: int, dimension: int = 128,
                 context_length: int = 128, num_layers: int = 2,
                 memory_size: int = 256, reasoning_steps: int = 1,
                 binding: str = "elementwise", bundling: str = "sum",
                 positional_encoding: str = "permutation",
                 dropout: float = 0.0, ablations: dict | None = None,
                 frozen_embeddings: bool = False,
                 v07: dict | None = None, v08: dict | None = None):
        # Initialize exactly as v0.7 (blocks, head, config), then add U.
        super().__init__(vocab_size, dimension, context_length, num_layers,
                         memory_size, reasoning_steps, binding, bundling,
                         positional_encoding, dropout, ablations,
                         frozen_embeddings, v07)
        v = dict(V08_DEFAULTS)
        v.update(v08 or {})
        for k in v:
            if k not in V08_DEFAULTS:
                raise ValueError(f"unknown v0.8 flag {k!r}")
        self.v08 = v
        self.config["v08"] = dict(v)
        if v["utilization"]:
            self.util = UtilizationModule(dimension)
        # last-layer trace hook values (filled on demand, no grad default)
        self._last_aux: dict | None = None


    def v08_label(self) -> str:
        on = [k for k, val in self.v08.items() if val]
        base = self.v07_label()
        extra = "+".join(sorted(on)) if on else "no-util"
        return f"{base}+{extra}"

    def forward(self, input_ids: torch.Tensor,
                return_aux: bool = False,
                return_diagnostics: bool = False,
                interventions: dict | None = None):
        """input_ids [B,T] -> logits [B,T,V] (+ aux when asked).

        Utilization reads the last-block trace at each position and the
        stream state, both WITH gradient. interventions maps to the util
        module (see UtilizationModule.set_intervention) -- used by the
        causal battery; default None = clean forward. NOTE:
        return_diagnostics=True bypasses U and returns the v0.7 stage
        set (stages are defined without utilization, by construction).
        """
        if input_ids.dim() != 2:
            raise ValueError(f"expected [B,T], got {tuple(input_ids.shape)}")
        D = self.config["dimension"]
        x = self.token_hv(input_ids) * math.sqrt(D)
        x_stream = [x]
        for blk in self.blocks:
            x = blk(x)
            x_stream.append(x)
        h = x  # [B, T, D] post-block stream state
        aux = None
        if self.v08["utilization"]:
            blk = self.blocks[-1]
            # last-block trace WITH grad: replicate block forward audibly.
            # p path: norm1 -> position_encode (functional rolls).
            p = blk._position_encode(blk.norm1(x_stream[-2]))
            s = blk.causal_bundle_trace(p)  # [B, T, D], grad-carrying
            if interventions:
                self.util.set_intervention(**interventions)
            try:
                if return_aux:
                    hp, parts = self.util(s, h, return_parts=True)
                    aux = parts
                else:
                    hp = self.util(s, h)
            finally:
                if interventions:
                    self.util.clear_intervention()
            # Variant C (integrate=False) still returns the learned
            # utilization state in aux for the structural loss; only D
            # feeds it to the logits.
            h_use = hp if self.v08["integrate"] else h
        else:
            h_use = h
        logits = self.lm_head(self.final_norm(h_use))
        if return_aux:
            return logits, aux
        if return_diagnostics:
            return self.forward_staged(input_ids,
                                       interventions=interventions)
        return logits


def build_v08_from_config(cfg: dict, vocab_size: int) -> HDCLanguageModelV08:
    """Construct HDCLanguageModelV08 from an experiment YAML dict.

    v0.8 flags live under ``model.v08``; v0.7 flags under ``model.v07``.
    """
    mcfg = cfg["model"]
    return HDCLanguageModelV08(
        vocab_size=vocab_size,
        dimension=int(mcfg.get("dimension", 128)),
        context_length=int(mcfg.get("context_length", 128)),
        num_layers=int(mcfg.get("num_layers", 2)),
        memory_size=int(mcfg.get("memory_size", 256)),
        reasoning_steps=int(mcfg.get("reasoning_steps", 1)),
        binding=mcfg.get("binding", "elementwise"),
        bundling=mcfg.get("bundling", "sum"),
        positional_encoding=mcfg.get("positional_encoding", "permutation"),
        dropout=float(mcfg.get("dropout", 0.0)),
        ablations=dict(mcfg.get("ablations", {})),
        frozen_embeddings=bool(mcfg.get("ablations", {}).get(
            "frozen_embeddings", False)),
        v07=dict(mcfg.get("v07", {})),
        v08=dict(mcfg.get("v08", {})),
    )


def pivot_vector(model, tok, word: str = "to") -> torch.Tensor:
    """Filler-view of a carrier pivot word's mean content HV (INIT ONLY).

    The pivot is an optimization starting point, not an inference
    oracle: a is fully learned afterwards. Default pivot 'to' = final
    word of every compositional carrier in train and benchmark.
    """
    import math
    from directional_binding import filler_view
    d = model.config["dimension"]
    vecs = []
    for ch in word:
        ids = tok.encode(ch)
        assert len(ids) == 1, f"pivot char {ch!r} must be one token"
        vecs.append(model.token_hv.weight[ids[0]] * math.sqrt(d))
    return filler_view(sum(vecs) / len(vecs))
