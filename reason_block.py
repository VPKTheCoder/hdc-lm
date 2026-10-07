"""One-step structured reasoning readout (HDC-LM v0.6, Stage 2).

Triggered by the Stage-1 gate: CASE B (single-fact retrieval works via
exact-geometry algebraic readout, L1 0.87 / L2 0.95; assignment and
composition fail). The missing computation is a decision operation over
competing bindings -- implemented here as the SMALLEST HDC-grounded
mechanism, not a bigger MLP.

Mechanism (one explicit reasoning step, frozen base)::

    r0 = T (*) q          # rebind the query constituent into the trace
                          # (algebraic, zero parameters)
    score(E) = sum_d w_d * r0_d * k(E)_d / tau
                          # learned trilinear match: trace x query x
                          # candidate. 128 + 1 parameters total.

  T      frozen prefix trace (block1.trace at last-premise position;
          the most readable frozen state per Stage 1; boundary between
          premises and query is known at inference -- they are separate
          inputs joined only for the char model)
  q      raw content HV of the queried role (generic codebook knowledge)
  k(E)   step-keyed candidate entity HV (v0.5 readout convention)
  w,tau  the ONLY learned parameters (129; +0.088% of the 147,458 base)

Ablations (same skeleton, wiring changed):
  no_query   score(E) = sum w_d * T_d * k(E)_d / tau  (rebinding removed;
             tests whether the query constituent does causal work)
  rand_query q replaced by a fixed random HV (negative control; must be
             chance if the mechanism genuinely uses the query)

The base model is NEVER modified: this module only reads frozen vectors.
LM behavior is unchanged by construction (separate scorer, no gradients
into the base). No attention, no iteration, no recurrence, no retrieval
index -- one explicit HDC computation.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrilinearReadout(nn.Module):
    """Weighted three-way HDC match over (trace, query, candidate)."""

    def __init__(self, dim: int = 128, use_query: bool = True):
        super().__init__()
        self.dim = dim
        self.use_query = use_query
        self.w = nn.Parameter(torch.ones(dim))
        self.log_tau = nn.Parameter(torch.zeros(()))

    @property
    def tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau)

    def reasoning_state(self, trace: torch.Tensor,
                        query_hv: torch.Tensor) -> torch.Tensor:
        """r0 = T (*) q (rebinding). Algebraic; skipped when use_query=False
        (then r0 = T, and the module reduces to a weighted presence match)."""
        if self.use_query:
            return trace * query_hv
        return trace

    def forward(self, trace: torch.Tensor, query_hv: torch.Tensor,
                cand_keys: torch.Tensor) -> torch.Tensor:
        """trace [D], query_hv [D], cand_keys [C, D] -> scores [C]."""
        r0 = self.reasoning_state(trace, query_hv)
        return (self.w.unsqueeze(0) * r0.unsqueeze(0) *
                cand_keys).sum(dim=1) / self.tau

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def scores_to_pred(scores: torch.Tensor, candidates: list[str]) -> str:
    i = int(scores.argmax().item())
    return candidates[i]


def ce_loss(scores: torch.Tensor, answer_idx: int) -> torch.Tensor:
    return F.cross_entropy(scores.unsqueeze(0),
                           torch.tensor([answer_idx]))
