"""HDC-LM v0.9: learned iterative unbinding decoder.

v0.8 established that single-shot feedforward utilization cannot learn
content-addressable unbinding (position-locked circuits or nothing;
frozen-substrate steering at chance). The v0.7 frozen readout succeeds
with explicit per-position reconstruction + alignment SEARCH -- an
algorithm with no 256-param feedforward equivalent.

v0.9 hypothesis: SHARED-WEIGHT ITERATION implements the search the
single shot cannot. One learned unbinding step, applied K times with
intermediate supervision (hop-1 target after iter 1, hop-2 after iter
2), decomposes multi-hop retrieval into learnable single steps:

    q_0 = a0 (*) roll(h, +s0)            # learned query init from stream
    key_k = a (*) H(roll(q_k, +s1); v)   # shared key construction (P1: 2D)
    ret_k = T (*) roll(key_k, -s2)       # rebind trace (algebraic, 0 params)
    q_{k+1} = norm(q_k + ret_k)         # bundled accumulation (0 params)
    h_use = h + g (*) q_K                # ground into logits (P1: unit)

Capacity tiers (ADDITIONAL decoder params; ceilings from the brief;
exact counts at D=128 verified by test_tier_budgets):
  P1 <=256   {v, a} shared, a0=a tied, unit merge ........... 256
  P2 <=1024  + untied a0, learned gate g .................... 512
  P3 <=4096  + 2nd reflector v2, rank-4 proj (2*4*D) ........ 1536
  P4 <=16384 + rank-32 proj instead of rank-4 ............... 8704

All iteration shares weights (K is a runtime loop count, not params).
Causal, single-pass per position-bundle, no attention, no LSTM/GRU, no
retrieval index, no Transformer. model.py / v07_model.py untouched;
v08 NOT subclassed (its U is superseded, not stacked).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from directional_binding import filler_view  # noqa: F401 (re-export for losses)
from v07_model import HDCLanguageModelV07
from v08_model import householder

#: v0.9 flags (orthogonal to v07 flags; all default off = v0.7 behavior).
V09_DEFAULTS = {
    "iterative": False,   # add the iterative decoder (B/C/D)
    "integrate": False,   # feed q_K into the logits path (B/D; C learns only)
}

# Fixed roll schedule (distinct views; 0 parameters).
S_INIT, S_KEY, S_REBIND = 16, -16, 8  # = +D/8, -D/8, +D/16 at D=128


def _roll(x: torch.Tensor, s: int) -> torch.Tensor:
    return torch.roll(x, shifts=s, dims=-1)


class IterativeDecoder(nn.Module):
    """Shared-weight unbinding iteration (see module docstring).

    Configurable capacity (all SHARED across the K steps):
      reflectors: 1 (v) or 2 (v, v2)
      separate_init: untie a0 from a
      gate: learned g (else unit merge)
      rank_init: low-rank init projection instead of diagonal a0
      update: 'accumulate' (q <- norm(q+ret)) or 'replace' (q <- norm(ret))
    """

    def __init__(self, dim: int, reflectors: int = 1,
                 separate_init: bool = False, gate: bool = False,
                 rank_init: int = 0, update: str = "accumulate"):
        super().__init__()
        if reflectors not in (1, 2):
            raise ValueError("reflectors must be 1 or 2")
        if update not in ("accumulate", "replace"):
            raise ValueError("update must be accumulate|replace")
        self.dim = dim
        self.n_reflectors = reflectors
        self.update = update
        self.v = nn.Parameter(torch.randn(dim) * 0.1)
        if reflectors == 2:
            self.v2 = nn.Parameter(torch.randn(dim) * 0.1)
        self.a = nn.Parameter(torch.ones(dim))
        self._a0_tied = not separate_init
        if separate_init and rank_init == 0:
            self.a0 = nn.Parameter(torch.ones(dim))
        self._rank = rank_init
        if rank_init > 0:
            self.Wd = nn.Parameter(torch.randn(dim, rank_init) * 0.05)
            self.Wu = nn.Parameter(torch.randn(rank_init, dim) * 0.05)
        self._gated = gate
        if gate:
            self.g = nn.Parameter(torch.zeros(dim))
        self._intervention: str | None = None

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # -- intervention API (mirrors v0.8; §13 battery) --------------------
    def set_intervention(self, mode: str | None = None, **kw) -> None:
        if mode not in (None, "zero_q", "no_query", "rand_ab", "swap_q"):
            raise ValueError(f"unknown intervention {mode!r}")
        self._intervention = mode

    def clear_intervention(self) -> None:
        self._intervention = None

    # -- core ops ---------------------------------------------------------
    def init_query(self, h: torch.Tensor) -> torch.Tensor:
        """q_0 from the stream state (the question is in context)."""
        if self._intervention == "no_query":
            return torch.ones_like(h)
        hr = _roll(h, S_INIT)
        if self._rank > 0:
            return (hr @ self.Wd) @ self.Wu
        a0 = self.a if self._a0_tied else self.a0
        return a0 * hr

    def step(self, q: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """One shared unbinding step: q -> q' given trace bundle T."""
        key = self.a * householder(_roll(q, S_KEY), self.v)
        if self.n_reflectors == 2:
            key = householder(key, self.v2)
        ret = T * _roll(key, S_REBIND)
        if self.update == "accumulate":
            return F.normalize(q + ret, p=2, dim=-1, eps=1e-8)
        return F.normalize(ret, p=2, dim=-1, eps=1e-8)

    def forward(self, T: torch.Tensor, h: torch.Tensor, K: int,
                return_parts: bool = False):
        """T, h: [B, D] decision-position trace + stream state.

        Returns merged stream correction (and per-step states if asked).
        Parts CARRY graph (losses differentiate through iterations).
        """
        if K < 1:
            raise ValueError("K>=1 required")
        q = self.init_query(h)
        qs = [q]
        for _ in range(K):
            q = self.step(q, T)
            qs.append(q)
        if self._intervention == "zero_q":
            qs[-1] = torch.zeros_like(qs[-1])
        if self._intervention == "swap_q":
            qs[-1] = qs[-1].flip(dims=(0,))
        if self._intervention == "rand_ab":
            g = torch.Generator().manual_seed(4242)
            rk = torch.randn_like(qs[-1].detach(), generator=g)
            qs[-1] = rk * float(qs[-1].detach().abs().mean() + 1e-6)
        correction = qs[-1]
        if self._gated and self._intervention != "zero_q":
            correction = self.g * correction
        out = h + correction  # unit merge unless gated
        if return_parts:
            return out, {"q0": qs[0], "qs": qs,
                         "qK": qs[-1], "T": T, "h": h}
        return out


class AddressedDecoder(nn.Module):
    """Targeted-redesign decoder (v0.9-R): content-addressed iteration.

    Diagnosis motivating it (§22 failure class 2/4): the bundle decoder
    re-reads the SAME superposition T at every step, so iteration adds no
    new information (K-sweep flat at 0.0 for K=1..6; decoder params a/a0
    unmoved from init after 400 joint steps). The frozen readout succeeds
    by SEARCHING over positions; this decoder learns that search with
    shared weights:

        q_0 = a0 (*) roll(h, +S_INIT)          # learned query init
        w_k = softmax(cos(S_{<=t}, q_k) / tau) # learned addressing (1 param)
        read_k = w_k @ S_{<=t}                 # prefix read (algebraic, 0)
        key_k = a (*) H(roll(q_k, +S_KEY); v)  # shared key (2D params)
        ret_k = read_k (*) roll(key_k, +S_REBIND)
        q_{k+1} = norm(q_k + ret_k)

    HDC-native dot-product matching, no Transformer/LSTM/GRU, no index.
    Causal by construction (prefix-only reads). Params at D=128: 513
    (v, a, a0, g + tau), inside the P2 (<=1024) budget.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.v = nn.Parameter(torch.randn(dim) * 0.1)
        self.a = nn.Parameter(torch.ones(dim))
        self.a0 = nn.Parameter(torch.ones(dim))
        self.g = nn.Parameter(torch.zeros(dim))
        self.tau = nn.Parameter(torch.ones(1))
        self._intervention: str | None = None

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_intervention(self, mode: str | None = None, **kw) -> None:
        if mode not in (None, "zero_q", "no_query", "rand_ab", "swap_q"):
            raise ValueError(f"unknown intervention {mode!r}")
        self._intervention = mode

    def clear_intervention(self) -> None:
        self._intervention = None

    def init_query(self, h: torch.Tensor) -> torch.Tensor:
        if self._intervention == "no_query":
            return torch.ones_like(h)
        return self.a0 * _roll(h, S_INIT)

    def step(self, q: torch.Tensor, Spref: torch.Tensor) -> torch.Tensor:
        """One shared addressed step: q -> q' given prefix trace Spref."""
        temp = self.tau.clamp(min=0.05)
        qn = F.normalize(q, p=2, dim=-1, eps=1e-8)
        Sn = F.normalize(Spref, p=2, dim=-1, eps=1e-8)
        scores = (Sn @ qn.unsqueeze(-1)).squeeze(-1) / temp
        w = F.softmax(scores, dim=-1)
        read = w.unsqueeze(-2) @ Spref
        read = read.squeeze(-2)
        key = self.a * householder(_roll(q, S_KEY), self.v)
        ret = read * _roll(key, S_REBIND)
        return F.normalize(q + ret, p=2, dim=-1, eps=1e-8)

    def forward(self, Spref: torch.Tensor, h: torch.Tensor, K: int,
                return_parts: bool = False):
        """Spref: [B, P] prefix trace (causal); h: [B, D] decision state."""
        if K < 1:
            raise ValueError("K>=1 required")
        q = self.init_query(h)
        qs = [q]
        for _ in range(K):
            q = self.step(q, Spref)
            qs.append(q)
        if self._intervention == "zero_q":
            qs[-1] = torch.zeros_like(qs[-1])
        if self._intervention == "swap_q":
            qs[-1] = qs[-1].flip(dims=(0,))
        if self._intervention == "rand_ab":
            g = torch.Generator().manual_seed(4242)
            rk = torch.randn_like(qs[-1].detach(), generator=g)
            qs[-1] = rk * float(qs[-1].detach().abs().mean() + 1e-6)
        correction = qs[-1]
        if self._intervention != "zero_q":
            correction = self.g * correction
        out = h + correction
        if return_parts:
            return out, {"q0": qs[0], "qs": qs,
                         "qK": qs[-1], "T": Spref, "h": h}
        return out


class HDCLanguageModelV09(HDCLanguageModelV07):
    """v0.7 substrate + optional learned iterative decoder (v0.9)."""

    def __init__(self, vocab_size: int, dimension: int = 128,
                 context_length: int = 128, num_layers: int = 2,
                 memory_size: int = 256, reasoning_steps: int = 1,
                 binding: str = "elementwise", bundling: str = "sum",
                 positional_encoding: str = "permutation",
                 dropout: float = 0.0, ablations: dict | None = None,
                 frozen_embeddings: bool = False,
                 v07: dict | None = None, v09: dict | None = None,
                 decoder_cfg: dict | None = None):
        super().__init__(vocab_size, dimension, context_length,
                         num_layers, memory_size, reasoning_steps,
                         binding, bundling, positional_encoding,
                         dropout, ablations, frozen_embeddings, v07)
        v = dict(V09_DEFAULTS)
        v.update(v09 or {})
        for k in v:
            if k not in V09_DEFAULTS:
                raise ValueError(f"unknown v0.9 flag {k!r}")
        self.v09 = v
        self.config["v09"] = dict(v)
        dc = dict(decoder_cfg or {})
        self.config["decoder"] = dict(dc)
        if v["iterative"]:
            kind = dc.pop("kind", "bundle")
            if kind == "addressed":
                if dc:
                    raise ValueError(
                        "addressed decoder takes no tier kwargs, "
                        f"got {sorted(dc)}")
                self.dec = AddressedDecoder(dimension)
            elif kind == "bundle":
                self.dec = IterativeDecoder(dimension, **dc)
            else:
                raise ValueError(f"unknown decoder kind {kind!r}")

    def v09_label(self) -> str:
        on = [k for k, val in self.v09.items() if val]
        extra = "+".join(sorted(on)) if on else "no-iter"
        return f"{self.v07_label()}+{extra}"

    def forward(self, input_ids: torch.Tensor, K: int = 3,
                return_aux: bool = False,
                return_diagnostics: bool = False,
                interventions: dict | None = None):
        """input_ids [B,T] -> logits [B,T,V].

        The decoder runs at EVERY position (causal: T/h at position t use
        only prefix states), K shared steps each. return_diagnostics
        bypasses the decoder (v0.7 stage set, by construction).
        """
        if input_ids.dim() != 2:
            raise ValueError(f"expected [B,T], got {tuple(input_ids.shape)}")
        D = self.config["dimension"]
        x = self.token_hv(input_ids) * math.sqrt(D)
        x_stream = [x]
        for blk in self.blocks:
            x = blk(x)
            x_stream.append(x)
        h = x
        aux = None
        if self.v09["iterative"]:
            blk = self.blocks[-1]
            p = blk._position_encode(blk.norm1(x_stream[-2]))
            s = blk.causal_bundle_trace(p)  # grad-carrying trace [B,T,D]
            if interventions:
                self.dec.set_intervention(**interventions)
            try:
                B, T, _ = h.shape
                outs = torch.empty_like(h)
                parts_all = {"qK": torch.empty_like(h)}
                if return_aux:
                    parts_all["qs"] = []
                for t in range(T):
                    # decision state at t sees only prefix (causal):
                    # bundle decoders read the single state s[:, t],
                    # the addressed decoder reads the prefix s[:, :t+1].
                    dec_in = (s[:, :t + 1, :] if isinstance(
                        self.dec, AddressedDecoder) else s[:, t, :])
                    o = self.dec(dec_in, h[:, t, :], K,
                                 return_parts=return_aux)
                    if return_aux:
                        oo, pp = o
                        outs[:, t, :] = oo
                        parts_all["qK"][:, t, :] = pp["qK"]
                        parts_all["qs"].append(pp["qs"])
                    else:
                        outs[:, t, :] = o
                aux = {"qK": parts_all["qK"]}
                if return_aux:
                    aux["qs"] = parts_all["qs"]  # [T][K+1][B,D] per step
            finally:
                if interventions:
                    self.dec.clear_intervention()
            h_use = outs if self.v09["integrate"] else h
        else:
            h_use = h
        logits = self.lm_head(self.final_norm(h_use))
        if return_aux:
            return logits, aux
        if return_diagnostics:
            return self.forward_staged(input_ids,
                                       interventions=interventions)
        return logits


def build_v09_from_config(cfg: dict, vocab_size: int) -> HDCLanguageModelV09:
    """Construct from YAML (model.v09 flags + model.decoder capacity)."""
    mcfg = cfg["model"]
    return HDCLanguageModelV09(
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
        v09=dict(mcfg.get("v09", {})),
        decoder_cfg=dict(mcfg.get("decoder", {})),
    )


#: Capacity tiers: (name, ceiling, decoder_cfg).
#: R is the targeted-redesign addressed decoder (fixed 513 params, P2 scale).
TIERS = {
    "P1": (256, dict(reflectors=1, separate_init=False, gate=False,
                     rank_init=0, update="accumulate")),
    "P2": (1024, dict(reflectors=1, separate_init=True, gate=True,
                       rank_init=0, update="accumulate")),
    "P3": (4096, dict(reflectors=2, separate_init=True, gate=True,
                       rank_init=4, update="accumulate")),
    "P4": (16384, dict(reflectors=2, separate_init=True, gate=True,
                        rank_init=32, update="accumulate")),
    "R": (1024, dict(kind="addressed")),
}
