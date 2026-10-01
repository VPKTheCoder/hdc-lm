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


class HDCBlock(nn.Module):
    def __init__(self, dimension: int, memory_size: int, dropout: float = 0.0,
                 binding: str = "elementwise", bundling: str = "sum"):
        super().__init__()
        if binding != "elementwise":
            raise ValueError(f"unsupported binding={binding!r} (only 'elementwise' in v0)")
        if bundling != "sum":
            raise ValueError(f"unsupported bundling={bundling!r} (only 'sum' in v0)")
        self.dimension = dimension
        # learnable per-layer decay gamma in (0,1): s_t = gamma*s_{t-1} + p_t
        self.logit_decay = nn.Parameter(torch.zeros(()))  # gamma = sigmoid(0) = 0.5 init
        # learnable step code: bind each incoming vector with a fixed-ish learned hv
        self.step_code = nn.Parameter(torch.randn(dimension) * 0.1)
        self.norm1 = nn.LayerNorm(dimension)
        self.norm2 = nn.LayerNorm(dimension)
        self.memory = nn.Sequential(
            nn.Linear(dimension, memory_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(memory_size, dimension),
            nn.Dropout(dropout),
        )

    @property
    def gamma(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_decay)

    def causal_bundle_trace(self, p: torch.Tensor) -> torch.Tensor:
        """Discounted causal bundling. p: [B,T,D] -> s: [B,T,D], s_t from i<=t only."""
        b, t, d = p.shape
        g = self.gamma
        # Sequential recurrence is T=128-cheap and exactly causal.
        s = torch.empty_like(p)
        acc = torch.zeros(b, d, device=p.device, dtype=p.dtype)
        step = self.step_code  # [D]
        for i in range(t):
            acc = g * acc + bind(p[:, i, :], step)
            s[:, i, :] = acc
        return s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. absolute position via permutation (HDC order encoding)
        p = permute_by_position(self.norm1(x))
        # 2. causal HDC context trace (bundling of bound history)
        s = self.causal_bundle_trace(p)
        # normalize bundle magnitude so depth is stable
        s = F.normalize(s, p=2, dim=-1, eps=1e-8) * math.sqrt(self.dimension)
        h = x + s
        # 3. associative memory recall
        h = h + self.memory(self.norm2(h))
        return h


class HDCLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, dimension: int = 1024, context_length: int = 128,
                 num_layers: int = 2, memory_size: int = 4096, reasoning_steps: int = 1,
                 binding: str = "elementwise", bundling: str = "sum",
                 positional_encoding: str = "permutation", dropout: float = 0.0):
        super().__init__()
        if positional_encoding != "permutation":
            raise ValueError("v0 supports only positional_encoding='permutation'")
        if reasoning_steps != 1:
            raise ValueError("v0 supports only reasoning_steps=1 (baseline; >1 reserved)")
        self.config = dict(vocab_size=vocab_size, dimension=dimension,
                           context_length=context_length, num_layers=num_layers,
                           memory_size=memory_size, reasoning_steps=reasoning_steps,
                           binding=binding, bundling=bundling,
                           positional_encoding=positional_encoding, dropout=dropout)
        self.token_hv = nn.Embedding(vocab_size, dimension)
        nn.init.normal_(self.token_hv.weight, mean=0.0, std=1.0 / math.sqrt(dimension))
        self.blocks = nn.ModuleList([
            HDCBlock(dimension, memory_size, dropout, binding, bundling)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(dimension)
        self.lm_head = nn.Linear(dimension, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: [B,T] -> logits: [B,T,V]. Logit t predicts token t+1."""
        if input_ids.dim() != 2:
            raise ValueError(f"expected [B,T], got {tuple(input_ids.shape)}")
        x = self.token_hv(input_ids) * math.sqrt(self.config["dimension"])
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.final_norm(x))

    @staticmethod
    def causal_loss(logits: torch.Tensor, targets: torch.Tensor,
                    ignore_index: int = -100) -> torch.Tensor:
        """Standard next-token cross entropy. logits [B,T,V], targets [B,T]."""
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               targets.reshape(-1), ignore_index=ignore_index)
