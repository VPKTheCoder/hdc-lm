"""HDC-LM v0.7: directional compositional language model.

Additive change set over ``model.py`` (which is NOT modified):

* **B — directional binding**: the per-position bound vector becomes an
  ordered edge code ``e_t = R(p_t) (*) F(p_{t-1})`` (see
  ``directional_binding.py``) instead of the symmetric
  ``p_t (*) step_code``. Zero new parameters (fixed permutations).
* **C — structured position**: three deterministic slot transforms
  ``S_{t mod 3}`` applied before the R/F split. Zero new parameters.
* **D — structured associative readout**: the block MLP is augmented
  with a learned resonance term ``w (*) (roll(h,+k) (*) roll(h,-k))``
  (``D`` parameters per layer, zero-init so training starts exactly at
  the baseline). No attention, no recurrence, no retrieval index.
* **E — full v0.7**: B + C + D.

All flags default off: a ``HDCLanguageModelV07`` with ``v07={}`` is
numerically identical to ``HDCLanguageModel`` (tested), and old
checkpoints load (strictly for B/C; ``strict=False`` for D/E whose
only extra key is the additive ``memory.res_w``).

Primary controlled condition: ``fixed_decay = 0.99`` (v0.4 long-memory
condition), same ``D = 128`` / 2-layer / 256-memory scale as the v0.2
baseline (147,458 params; D/E add 256 params, +0.17%).
"""

import math

import torch
import torch.nn as nn

from directional_binding import (
    edge_sequence,
    resonance_shift,
    slot_shift,
)
from model import ABLATION_DEFAULTS, HDCBlock, HDCLanguageModel

#: All v0.7 flags and their defaults (all off = byte-identical v0.2 path).
V07_DEFAULTS = {
    "directional_binding": False,   # B: ordered R/F edge codes replace step binding
    "structured_position": False,   # C: mod-3 slot transforms
    "structured_memory": False,     # D: learned resonance term in the memory MLP
}


class _ResonantMemory(nn.Sequential):
    """Block MLP + learned HDC resonance term (v0.7-D).

    Re-wraps the base ``nn.Sequential`` modules in place, so the
    state-dict keys ``memory.0..4.*`` are unchanged; the ONLY new key is
    ``memory.res_w`` (D params, zero-init => starts as the baseline).

    resonance(h) = res_w (*) (roll(h, +k) (*) roll(h, -k)):
    a multiplicative interaction of two fixed transformed views of the
    same state -- the operation a pure dense MLP cannot express without
    devoting hidden units to it. No attention, no extra nonlinearity.
    """

    def __init__(self, mlp: nn.Sequential, dim: int):
        super().__init__(*list(mlp))
        self.res_w = nn.Parameter(torch.zeros(dim))
        self._k = resonance_shift(dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        base = super().forward(h)
        r = torch.roll(h, shifts=self._k, dims=-1) * torch.roll(
            h, shifts=-self._k, dims=-1)
        return base + self.res_w * r


class HDCBlockV07(HDCBlock):
    """HDCBlock with version-gated directional binding (v0.7)."""

    def __init__(self, dimension: int, memory_size: int, dropout: float = 0.0,
                 binding: str = "elementwise", bundling: str = "sum",
                 ablations: dict | None = None, context_length: int = 128,
                 v07: dict | None = None):
        super().__init__(dimension, memory_size, dropout, binding, bundling,
                         ablations, context_length)
        v = dict(V07_DEFAULTS)
        v.update(v07 or {})
        for k in v:
            if k not in V07_DEFAULTS:
                raise ValueError(f"unknown v0.7 flag {k!r}")
        self.v07 = v
        if v["structured_memory"]:
            self.memory = _ResonantMemory(self.memory, dimension)

    @property
    def directional(self) -> bool:
        return bool(self.v07["directional_binding"])

    @property
    def slotted(self) -> bool:
        return bool(self.v07["structured_position"])

    # -- position / binding ---------------------------------------------

    def _position_encode(self, h: torch.Tensor) -> torch.Tensor:
        p = super()._position_encode(h)
        if self.slotted and not self.directional:
            # orthogonal control: slot rolls without edge binding.
            t, d = p.size(1), p.size(2)
            out = torch.empty_like(p)
            for i in range(t):
                s = slot_shift(d, i)
                out[:, i, :] = (torch.roll(p[:, i, :], shifts=s, dims=-1)
                                if s else p[:, i, :])
            return out
        return p

    def bound_sequence(self, p: torch.Tensor) -> torch.Tensor:
        """Per-position bound vectors: edges when directional, else base."""
        if not self.directional:
            return super().bound_sequence(p)
        return edge_sequence(p, use_slots=self.slotted)

    def causal_bundle_trace(self, p: torch.Tensor) -> torch.Tensor:
        """Discounted causal bundling of edge (or base) bound vectors."""
        if not self.directional:
            return super().causal_bundle_trace(p)
        if self.ablations["no_recurrence"]:
            return edge_sequence(p, use_slots=self.slotted)
        b, t, d = p.shape
        e = edge_sequence(p, use_slots=self.slotted)
        s = torch.empty_like(p)
        acc = torch.zeros(b, d, device=p.device, dtype=p.dtype)
        denom = (t - 1) if t > 1 else 1
        for i in range(t):
            g = (self.gamma_at(i / denom)
                 if self.ablations["adaptive_decay"] else self.gamma)
            acc = g * acc + e[:, i, :]
            s[:, i, :] = acc
        return s


class HDCLanguageModelV07(HDCLanguageModel):
    """Full LM with v0.7 blocks. Same I/O, stages, and loss as the base."""

    def __init__(self, vocab_size: int, dimension: int = 128,
                 context_length: int = 128, num_layers: int = 2,
                 memory_size: int = 256, reasoning_steps: int = 1,
                 binding: str = "elementwise", bundling: str = "sum",
                 positional_encoding: str = "permutation",
                 dropout: float = 0.0, ablations: dict | None = None,
                 frozen_embeddings: bool = False,
                 v07: dict | None = None):
        # Bypass HDCLanguageModel.__init__ only to swap the block class;
        # every other line mirrors it exactly.
        nn.Module.__init__(self)
        if positional_encoding != "permutation":
            raise ValueError("v0 supports only positional_encoding='permutation'")
        if reasoning_steps != 1:
            raise ValueError("v0 supports only reasoning_steps=1 (baseline; >1 reserved)")
        ab = dict(ABLATION_DEFAULTS)
        ab.update(ablations or {})
        if frozen_embeddings:
            ab["frozen_embeddings"] = True
        v = dict(V07_DEFAULTS)
        v.update(v07 or {})
        for k in v:
            if k not in V07_DEFAULTS:
                raise ValueError(f"unknown v0.7 flag {k!r}")
        self.v07 = v
        self.ablations = ab
        self.config = dict(vocab_size=vocab_size, dimension=dimension,
                           context_length=context_length, num_layers=num_layers,
                           memory_size=memory_size, reasoning_steps=reasoning_steps,
                           binding=binding, bundling=bundling,
                           positional_encoding=positional_encoding,
                           dropout=dropout, ablations=dict(ab),
                           v07=dict(v))
        self.token_hv = nn.Embedding(vocab_size, dimension)
        nn.init.normal_(self.token_hv.weight, mean=0.0,
                        std=1.0 / math.sqrt(dimension))
        if ab["frozen_embeddings"]:
            self.token_hv.weight.requires_grad_(False)
        self.blocks = nn.ModuleList([
            HDCBlockV07(dimension, memory_size, dropout, binding, bundling,
                        ablations=ab, context_length=context_length, v07=v)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(dimension)
        self.lm_head = nn.Linear(dimension, vocab_size, bias=False)

    def v07_label(self) -> str:
        """Short label of active v0.7 flags, 'base' when none are on."""
        on = [k for k, val in self.v07.items() if val]
        return "base" if not on else "+".join(sorted(on))


def build_v07_from_config(cfg: dict, vocab_size: int) -> HDCLanguageModelV07:
    """Construct HDCLanguageModelV07 from an experiment YAML dict.

    v0.7 flags live under ``model.v07``; everything else follows the v0
    schema (see ``model.build_model_from_config``).
    """
    mcfg = cfg["model"]
    return HDCLanguageModelV07(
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
    )
