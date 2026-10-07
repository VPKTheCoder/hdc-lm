"""HDC language model.

Pipeline per position t:
  token id -> trainable token hypervector H(x_t)          [Embedding]
           -> absolute position via permutation P^t        [hdc.permute_by_position]
           -> causal discounted bundling of history        [bundle + decay, no future]
           -> associative memory MLP (D -> memory -> D)    [state/recall]
           -> residual + norms, stacked num_layers times
           -> LayerNorm + linear readout to vocab logits

Causality: the context trace s_t = sum_{i<=t} gamma^(t-i) * p_i uses only
past/present positions (implemented as a reversed-discount cumsum, i.e. a
causal linear recurrence s_t = gamma*s_{t-1} + p_t). No future leakage.

Architectural decision (documented): we do NOT collapse the whole sequence
into a single vector. Each position keeps its own contextualized hypervector
s_t, so next-token prediction stays possible. The HDC character comes from
(binding content with position via permutation, bundling history via
normalized superposition, and a learned associative memory), rather than
attention. See README for the math.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from hdc import bind, permute_by_position

#: All supported ablation flags and their defaults (all off = full HDC v0).
#: v0.4 memory-horizon flags (all default off, so the default path is
#: byte-identical to v0.2/v0.3): ``constrained_decay``, ``adaptive_decay``,
#: ``context_path``. See HDCBlock for semantics.
ABLATION_DEFAULTS = {
    "no_binding": False,          # replace bind(p, step) with identity pass-through
    "no_permutation": False,      # skip P^t positional roll
    "no_recurrence": False,       # per-position s_t = bind(p_t, step), no trace
    "frozen_embeddings": False,   # freeze token hypervectors (model-level)
    "fixed_decay": None,          # None = learned gamma; else constant float
    "randomized_positions": False,  # fixed random positional codes instead of roll
    "constrained_decay": False,   # v0.4 C: learnable gamma constrained to [0.90, 0.999]
    "adaptive_decay": False,      # v0.4 D: per-position gamma_t (one slope param/layer)
    "context_path": False,        # v0.4 E: causal uniform-mean context alongside trace
}

#: v0.4 Variant C long-memory range: gamma = LO + (HI - LO) * sigmoid(logit).
LONG_DECAY_LO = 0.90
LONG_DECAY_HI = 0.999

#: Diagnostic stage keys exposed by the staged forward pass.
#: Per-layer keys use the ``block{i}.<stage>`` prefix; globals are unprefixed.
DIAGNOSTIC_STAGES = (
    "token_hv",
    "position_hv", "bound_hv", "trace", "trace_norm",
    "memory_input", "memory_output", "residual",
    "final_normed", "logits",
)

MAX_RAND_POS = 512  # length of the fixed random-code table (sliced to T)


class HDCBlock(nn.Module):
    def __init__(self, dimension: int, memory_size: int, dropout: float = 0.0,
                 binding: str = "elementwise", bundling: str = "sum",
                 ablations: dict | None = None, context_length: int = 128):
        super().__init__()
        if binding != "elementwise":
            raise ValueError(f"unsupported binding={binding!r} (only 'elementwise' in v0)")
        if bundling != "sum":
            raise ValueError(f"unsupported bundling={bundling!r} (only 'sum' in v0)")
        ab = dict(ABLATION_DEFAULTS)
        ab.update(ablations or {})
        if ab["no_permutation"] and ab["randomized_positions"]:
            raise ValueError("no_permutation + randomized_positions are mutually exclusive")
        if ab["fixed_decay"] is not None and not (0.0 < float(ab["fixed_decay"]) < 1.0):
            raise ValueError("fixed_decay must be in (0, 1)")
        if ab["fixed_decay"] is not None and (ab["constrained_decay"] or ab["adaptive_decay"]):
            raise ValueError("fixed_decay is mutually exclusive with "
                             "constrained_decay/adaptive_decay")
        self.ablations = ab
        self.dimension = dimension
        # learnable per-layer decay gamma in (0,1): s_t = gamma*s_{t-1} + p_t
        self.logit_decay = nn.Parameter(torch.zeros(()))  # gamma = sigmoid(0) = 0.5 init
        if ab["fixed_decay"] is not None:
            # constant control: keep the param for checkpoint/shape compat but
            # exclude it from optimization (runner filters it out).
            self.logit_decay.requires_grad_(False)
        if ab["adaptive_decay"]:
            # v0.4 D: one extra scalar per layer; effective decay at
            # normalized position u = t/(T-1) is
            #   gamma_t = sigmoid(logit_decay + slope * (u - 0.5)).
            # Zero-init reproduces the baseline gamma exactly.
            self.decay_slope = nn.Parameter(torch.zeros(()))
        if ab["context_path"]:
            # v0.4 E: one extra scalar per layer; mixes the non-decayed
            # causal-mean context as h = x + s_n + sigmoid(mix) * c_n.
            # Zero-init gives an initial weight of 0.5.
            self.ctx_mix = nn.Parameter(torch.zeros(()))
        # learnable step code: bind each incoming vector with a fixed-ish learned hv
        # (kept as a parameter even under no_binding so shapes/checkpoints stay
        # compatible; the op is simply replaced by the identity then).
        self.step_code = nn.Parameter(torch.randn(dimension) * 0.1)
        if ab["randomized_positions"]:
            g = torch.Generator().manual_seed(0)
            codes = torch.randn(MAX_RAND_POS, dimension, generator=g) * 0.5
            self.register_buffer("rand_pos", codes)
        self.norm1 = nn.LayerNorm(dimension)
        self.norm2 = nn.LayerNorm(dimension)
        self.memory = nn.Sequential(
            nn.Linear(dimension, memory_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(memory_size, dimension),
            nn.Dropout(dropout),
        )
        self.context_length = context_length

    @property
    def gamma(self) -> torch.Tensor:
        if self.ablations["fixed_decay"] is not None:
            return torch.tensor(float(self.ablations["fixed_decay"]),
                                device=self.logit_decay.device)
        g = torch.sigmoid(self.logit_decay)
        if self.ablations["constrained_decay"]:
            # v0.4 C: numerically stable confinement to [LO, HI].
            g = LONG_DECAY_LO + (LONG_DECAY_HI - LONG_DECAY_LO) * g
        return g

    def gamma_at(self, pos_norm: float) -> torch.Tensor:
        """Effective decay at normalized position ``pos_norm`` in [0, 1].

        Without ``adaptive_decay`` this is exactly :attr:`gamma` (scalar,
        position-independent). With ``adaptive_decay`` the slope shifts the
        logit symmetrically around the sequence midpoint, so a zero slope
        reproduces the baseline and a positive slope remembers later
        positions more strongly.
        """
        base = self.logit_decay
        if self.ablations["adaptive_decay"]:
            base = base + self.decay_slope * (pos_norm - 0.5)
        if self.ablations["fixed_decay"] is not None:
            return torch.tensor(float(self.ablations["fixed_decay"]),
                                device=self.logit_decay.device)
        g = torch.sigmoid(base)
        if self.ablations["constrained_decay"]:
            g = LONG_DECAY_LO + (LONG_DECAY_HI - LONG_DECAY_LO) * g
        return g

    @property
    def context_weight(self) -> torch.Tensor:
        """Mixing weight w = sigmoid(ctx_mix) for the v0.4 E context path."""
        return torch.sigmoid(self.ctx_mix)

    def _bind_step(self, p: torch.Tensor) -> torch.Tensor:
        if self.ablations["no_binding"]:
            return p
        return bind(p, self.step_code)

    def _position_encode(self, h: torch.Tensor) -> torch.Tensor:
        if self.ablations["randomized_positions"]:
            t = h.size(1)
            if t > MAX_RAND_POS:
                raise ValueError(f"T={t} exceeds fixed random-code table ({MAX_RAND_POS})")
            return h + self.rand_pos[:t].unsqueeze(0)
        if self.ablations["no_permutation"]:
            return h
        return permute_by_position(h)

    def causal_bundle_trace(self, p: torch.Tensor) -> torch.Tensor:
        """Discounted causal bundling. p: [B,T,D] -> s: [B,T,D], s_t from i<=t only."""
        if self.ablations["no_recurrence"]:
            # No accumulation: strictly per-position, hence trivially causal.
            return self._bind_step(p)
        b, t, d = p.shape
        if self.ablations["adaptive_decay"]:
            # v0.4 D: per-position decay; zero slope == baseline recurrence.
            s = torch.empty_like(p)
            acc = torch.zeros(b, d, device=p.device, dtype=p.dtype)
            denom = (t - 1) if t > 1 else 1
            for i in range(t):
                g = self.gamma_at(i / denom)
                acc = g * acc + self._bind_step(p[:, i, :])
                s[:, i, :] = acc
            return s
        g = self.gamma
        # Sequential recurrence is T=128-cheap and exactly causal.
        s = torch.empty_like(p)
        acc = torch.zeros(b, d, device=p.device, dtype=p.dtype)
        for i in range(t):
            acc = g * acc + self._bind_step(p[:, i, :])
            s[:, i, :] = acc
        return s

    def causal_mean_context(self, bnd: torch.Tensor) -> torch.Tensor:
        """Non-decayed causal context. bnd: [B,T,D] -> c: [B,T,D].

        c_t = mean_{i<=t} bnd_i (uniform prefix average, strictly causal).
        Unlike the discounted trace this preserves early positions without
        exponential down-weighting; it carries no learned parameters.
        """
        t = bnd.size(1)
        counts = torch.arange(1, t + 1, device=bnd.device,
                              dtype=bnd.dtype).view(1, t, 1)
        return bnd.cumsum(dim=1) / counts

    def _recurrence_from_bound(self, bnd: torch.Tensor) -> torch.Tensor:
        """Discount-bundle pre-bound vectors (honors bound_hv overrides).

        Used by ``forward_staged`` when ``bound_hv`` is intervened on.
        Respects the adaptive (per-position) decay when enabled.
        """
        if self.ablations["no_recurrence"]:
            return bnd
        s = torch.empty_like(bnd)
        acc = torch.zeros(bnd.size(0), bnd.size(2),
                          device=bnd.device, dtype=bnd.dtype)
        t = bnd.size(1)
        denom = (t - 1) if t > 1 else 1
        for i in range(t):
            g = self.gamma_at(i / denom) if self.ablations["adaptive_decay"] \
                else self.gamma
            acc = g * acc + bnd[:, i, :]
            s[:, i, :] = acc
        return s

    def _mix_context(self, x: torch.Tensor, s_n: torch.Tensor,
                     bnd: torch.Tensor) -> torch.Tensor:
        """Residual assembly: h = x + s_n (+ w * c_n under v0.4 E)."""
        if not self.ablations["context_path"]:
            return x + s_n
        c = self.causal_mean_context(bnd)
        c_n = F.normalize(c, p=2, dim=-1, eps=1e-8) * math.sqrt(self.dimension)
        return x + s_n + self.context_weight * c_n

    def bound_sequence(self, p: torch.Tensor) -> torch.Tensor:
        """Per-position bound vectors without recurrence. p: [B,T,D] -> [B,T,D]."""
        out = torch.empty_like(p)
        for i in range(p.size(1)):
            out[:, i, :] = self._bind_step(p[:, i, :])
        return out

    @staticmethod
    def _apply_override(stages: dict, overrides: dict | None, key: str,
                        value: torch.Tensor) -> torch.Tensor:
        if overrides is not None and key in overrides:
            ov = overrides[key]
            value = ov(value) if callable(ov) else ov
        return value

    def forward_staged(self, x: torch.Tensor, overrides: dict | None = None,
                       prefix: str = "block0") -> tuple[torch.Tensor, dict]:
        """Block forward that also returns diagnostic stages.

        Keys (prefixed): ``{prefix}.position_hv``, ``{prefix}.bound_hv``,
        ``{prefix}.trace``, ``{prefix}.trace_norm``, ``{prefix}.memory_input``,
        ``{prefix}.memory_output``, ``{prefix}.residual``.

        ``overrides`` maps a stage key to a replacement tensor (same shape) or
        a callable ``fn(old) -> new``. Mathematically meaningful interventions:
        replacing ``trace``/``memory_output``/``position_hv``/``bound_hv`` and
        continuing the forward pass. No parameters are added or changed.
        """
        ov = overrides or {}
        p = self._position_encode(self.norm1(x))
        p = self._apply_override({}, ov, f"{prefix}.position_hv", p)
        bnd = self.bound_sequence(p)
        bound_overridden = f"{prefix}.bound_hv" in ov
        bnd = self._apply_override({}, ov, f"{prefix}.bound_hv", bnd)
        if bound_overridden and not self.ablations["no_recurrence"]:
            # Honor a bound_hv intervention inside the recurrence: discount-bundle
            # the (possibly replaced) bound vectors instead of rebinding p.
            s = self._recurrence_from_bound(bnd)
        elif bound_overridden:
            s = bnd
        else:
            s = self.causal_bundle_trace(p)
        s = self._apply_override({}, ov, f"{prefix}.trace", s)
        stages = {
            f"{prefix}.position_hv": p.detach() if not p.requires_grad else p,
            f"{prefix}.bound_hv": bnd.detach() if not bnd.requires_grad else bnd,
        }
        # normalize bundle magnitude so depth is stable
        s_n = F.normalize(s, p=2, dim=-1, eps=1e-8) * math.sqrt(self.dimension)
        stages[f"{prefix}.trace"] = s.detach() if not s.requires_grad else s
        stages[f"{prefix}.trace_norm"] = s_n.detach() if not s_n.requires_grad else s_n
        h = self._mix_context(x, s_n, bnd)
        mem_in = self.norm2(h)
        stages[f"{prefix}.memory_input"] = mem_in.detach() if not mem_in.requires_grad else mem_in
        mem_out = self.memory(mem_in)
        mem_out = self._apply_override({}, ov, f"{prefix}.memory_output", mem_out)
        stages[f"{prefix}.memory_output"] = (
            mem_out.detach() if not mem_out.requires_grad else mem_out)
        out = h + mem_out
        stages[f"{prefix}.residual"] = out.detach() if not out.requires_grad else out
        return out, stages

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. absolute position via permutation (HDC order encoding;
        #    ablatable: identity under no_permutation, random codes control)
        p = self._position_encode(self.norm1(x))
        # 2. causal HDC context trace (bundling of bound history)
        s = self.causal_bundle_trace(p)
        # normalize bundle magnitude so depth is stable
        s = F.normalize(s, p=2, dim=-1, eps=1e-8) * math.sqrt(self.dimension)
        if self.ablations["context_path"]:
            # v0.4 E: accompany the decayed trace with a non-decayed
            # causal-mean context (one scalar mix weight per layer).
            bnd = self.bound_sequence(p)
            c = self.causal_mean_context(bnd)
            c = F.normalize(c, p=2, dim=-1, eps=1e-8) * math.sqrt(self.dimension)
            h = x + s + self.context_weight * c
        else:
            h = x + s
        # 3. associative memory recall
        h = h + self.memory(self.norm2(h))
        return h


class HDCLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, dimension: int = 1024, context_length: int = 128,
                 num_layers: int = 2, memory_size: int = 4096, reasoning_steps: int = 1,
                 binding: str = "elementwise", bundling: str = "sum",
                 positional_encoding: str = "permutation", dropout: float = 0.0,
                 ablations: dict | None = None, frozen_embeddings: bool = False):
        super().__init__()
        if positional_encoding != "permutation":
            raise ValueError("v0 supports only positional_encoding='permutation'")
        if reasoning_steps != 1:
            raise ValueError("v0 supports only reasoning_steps=1 (baseline; >1 reserved)")
        ab = dict(ABLATION_DEFAULTS)
        ab.update(ablations or {})
        if frozen_embeddings:
            ab["frozen_embeddings"] = True
        self.ablations = ab
        self.config = dict(vocab_size=vocab_size, dimension=dimension,
                           context_length=context_length, num_layers=num_layers,
                           memory_size=memory_size, reasoning_steps=reasoning_steps,
                           binding=binding, bundling=bundling,
                           positional_encoding=positional_encoding, dropout=dropout,
                           ablations=dict(ab))
        self.token_hv = nn.Embedding(vocab_size, dimension)
        nn.init.normal_(self.token_hv.weight, mean=0.0, std=1.0 / math.sqrt(dimension))
        if ab["frozen_embeddings"]:
            self.token_hv.weight.requires_grad_(False)
        self.blocks = nn.ModuleList([
            HDCBlock(dimension, memory_size, dropout, binding, bundling,
                     ablations=ab, context_length=context_length)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(dimension)
        self.lm_head = nn.Linear(dimension, vocab_size, bias=False)

    def ablation_label(self) -> str:
        """Short label of active ablations, 'full' when none are on."""
        on = [k if v is not True else k for k, v in self.ablations.items()
              if v is not False and v is not None]
        return "full" if not on else "+".join(
            f"{k}={v}" if not isinstance(v, bool) else k for k, v in
            sorted(self.ablations.items()) if v is not False and v is not None)

    def forward(self, input_ids: torch.Tensor, return_diagnostics: bool = False,
                interventions: dict | None = None) -> torch.Tensor:
        """input_ids: [B,T] -> logits: [B,T,V]. Logit t predicts token t+1.

        Diagnostic mode (``return_diagnostics=True``) also returns a dict of
        internal stages without changing numerics: ``(logits, stages)`` where
        stages contains ``token_hv`` plus per-block ``block{i}.<stage>`` keys
        (see :data:`DIAGNOSTIC_STAGES`), ``final_normed`` and ``logits``.

        ``interventions`` maps a stage key to a replacement tensor (same shape)
        or ``fn(old) -> new``; the forward pass continues from the replaced
        value. Default (``None``/``False``) is byte-identical to v0.2.
        No parameters are added; checkpoints remain loadable.
        """
        if input_ids.dim() != 2:
            raise ValueError(f"expected [B,T], got {tuple(input_ids.shape)}")
        if not return_diagnostics and not interventions:
            # Fast default path: exactly the v0.2 computation.
            x = self.token_hv(input_ids) * math.sqrt(self.config["dimension"])
            for blk in self.blocks:
                x = blk(x)
            return self.lm_head(self.final_norm(x))
        return self.forward_staged(input_ids, interventions=interventions)

    def forward_staged(self, input_ids: torch.Tensor,
                       interventions: dict | None = None) -> tuple[torch.Tensor, dict]:
        """Staged forward returning ``(logits, stages)`` with optional overrides."""
        if input_ids.dim() != 2:
            raise ValueError(f"expected [B,T], got {tuple(input_ids.shape)}")
        ov = interventions or {}
        stages: dict = {}
        x = self.token_hv(input_ids) * math.sqrt(self.config["dimension"])
        if "token_hv" in ov:
            repl = ov["token_hv"]
            x = repl(x) if callable(repl) else repl
        stages["token_hv"] = x.detach() if not x.requires_grad else x
        for i, blk in enumerate(self.blocks):
            x, bdiag = blk.forward_staged(x, overrides=ov, prefix=f"block{i}")
            stages.update(bdiag)
        final = self.final_norm(x)
        stages["final_normed"] = final.detach() if not final.requires_grad else final
        logits = self.lm_head(final)
        stages["logits"] = logits.detach() if not logits.requires_grad else logits
        return logits, stages

    @staticmethod
    def causal_loss(logits: torch.Tensor, targets: torch.Tensor,
                    ignore_index: int = -100) -> torch.Tensor:
        """Standard next-token cross entropy. logits [B,T,V], targets [B,T]."""
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               targets.reshape(-1), ignore_index=ignore_index)


def build_model_from_config(cfg: dict, vocab_size: int) -> "HDCLanguageModel":
    """Construct HDCLanguageModel from an experiment YAML dict (v0 + v0.2 keys)."""
    mcfg = cfg["model"]
    return HDCLanguageModel(
        vocab_size=vocab_size,
        dimension=int(mcfg.get("dimension", 256)),
        context_length=int(mcfg.get("context_length", 128)),
        num_layers=int(mcfg.get("num_layers", 2)),
        memory_size=int(mcfg.get("memory_size", 512)),
        reasoning_steps=int(mcfg.get("reasoning_steps", 1)),
        binding=mcfg.get("binding", "elementwise"),
        bundling=mcfg.get("bundling", "sum"),
        positional_encoding=mcfg.get("positional_encoding", "permutation"),
        dropout=float(mcfg.get("dropout", 0.0)),
        ablations=dict(mcfg.get("ablations", {})),
        frozen_embeddings=bool(mcfg.get("ablations", {}).get("frozen_embeddings", False)),
    )
