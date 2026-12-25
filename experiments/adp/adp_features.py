"""ADP feature extraction from the FROZEN v0.7-E seed-42 substrate.

Mirrors the repository's own forward pass exactly (verified against
`forward_staged` and `v07_readouts.recover_edges`):

    x   = token_hv(ids) * sqrt(D)                       # raw embedding scale
    p   = block0._position_encode(block0.norm1(x))      # roll(t) [+slot later]
    s   = block0.causal_bundle_trace(p)                 # raw pre-norm trace
    e_t = s_t - gamma * s_{t-1}   (t >= 1);   e_0 = s_0 (unary, EXCLUDED)

Validity conditions asserted at load: fixed_decay (constant gamma),
adaptive_decay off, directional_binding on, structured_position as stored.
Substrate is read-only: eval mode, no_grad, parameters frozen.

Also provides the matched-filter DIAGNOSTIC (uses the frozen codebook;
diagnostic only — never a feature of the learned arms).
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from v09_model import build_v09_from_config  # noqa: E402 (v09 flags off => v0.7-E)
from v07_readouts import recover_edges, build_geom, mapped_span  # noqa: E402
from directional_binding import role_view, filler_view  # noqa: E402

CKPT_PATH = "experiments/results_v07/v07_E_full_exp_seed42/checkpoint.pt"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FrozenSubstrate:
    """Read-only v0.7-E seed-42 model + gamma + geometry."""

    def __init__(self, repo: str | Path, ckpt_path: str | None = None):
        self.repo = Path(repo)
        self.ckpt_path = Path(ckpt_path or (self.repo / CKPT_PATH))
        self.sha256 = sha256_file(self.ckpt_path)
        ckpt = torch.load(self.ckpt_path, map_location="cpu",
                          weights_only=False)
        cfg = ckpt["config"]
        ab = cfg["model"]["ablations"]
        # validity conditions for exact differencing (DESIGN_REVIEW C2)
        assert ab["adaptive_decay"] is False, "adaptive decay invalidates differencing"
        assert ab["fixed_decay"] is not None, "learned gamma invalidates differencing"
        assert ab["no_recurrence"] is False
        assert cfg["model"]["v07"]["directional_binding"] is True
        assert ckpt.get("step", 0) > 0
        from tokenizer import CharTokenizer
        tok_path = self.repo / "data/synthetic/tokenizer.json"
        self.tok = CharTokenizer.load(tok_path)
        self.model = build_v09_from_config(cfg, self.tok.vocab_size)
        missing, unexpected = self.model.load_state_dict(
            ckpt["model_state"], strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.config = cfg
        self.gamma = float(self.model.blocks[0].gamma.item())
        with torch.no_grad():
            self.geom = build_geom(self.model, self.tok)
        self.chars = [c for c in self.tok.itos
                      if len(c) == 1 and c != "\n"]
        self.char_set = set(self.chars)

    def encode(self, text: str) -> list[int]:
        ids = self.tok.encode(text)
        assert all(i != 1 for i in ids), f"out-of-vocab char in {text!r}"
        return ids

    @torch.no_grad()
    def trace(self, texts: list[str], block: int = 0) -> tuple[torch.Tensor, list[int]]:
        """Batched raw traces [B, Tmax, D] for block `block` (0 or 1).

        Streams are right-padded; causality guarantees valid positions are
        unaffected by padding (asserted by tests/test_adp_features.py).
        """
        assert block in (0, 1)
        D = self.config["model"]["dimension"]
        id_lists = [self.encode(t) for t in texts]
        T = max(len(i) for i in id_lists)
        assert T <= self.config["model"]["context_length"]
        x = torch.zeros(len(id_lists), T, dtype=torch.long)  # <pad> = 0
        for i, ids in enumerate(id_lists):
            x[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        blk = self.model.blocks[block]
        x0 = self.model.token_hv(x) * math.sqrt(D)
        p = blk._position_encode(blk.norm1(x0))
        s = blk.causal_bundle_trace(p)
        return s, [len(i) for i in id_lists]

    @torch.no_grad()
    def edges(self, texts: list[str], block: int = 0
              ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Differenced edges + valid mask.

        Returns (E [B, Tmax, D] float32, mask [B, Tmax] bool, lengths).
        mask[t] is True iff 1 <= t <= len-1 (valid pair edge). Row 0 and the
        padding region are False. Edge row for t=0 exists but is masked.
        """
        s, lens = self.trace(texts, block)
        e = torch.empty_like(s)
        e[:, 0, :] = s[:, 0, :]
        if s.size(1) > 1:
            e[:, 1:, :] = s[:, 1:, :] - self.gamma * s[:, :-1, :]
        T = s.size(1)
        tidx = torch.arange(T)
        mask = torch.tensor([[1 <= t < L for t in range(T)] for L in lens],
                            dtype=torch.bool)
        return e, mask, lens

    @torch.no_grad()
    def matched_filter(self, text: str) -> list[dict]:
        """Per-edge frozen matched-filter diagnostic over all ordered pairs.

        For each valid t: cos(e_t, R(p'_v|t) * F(p'_u|t-1)) for every ordered
        pair (u, v) of in-vocab chars; returns rows with the true pair's rank.
        DIAGNOSTIC ONLY (uses the codebook; O(50x50) keys per position).
        """
        D = self.config["model"]["dimension"]
        ids = self.encode(text)
        T = len(ids)
        blk = self.model.blocks[0]
        x = torch.tensor([ids], dtype=torch.long)
        x0 = self.model.token_hv(x) * math.sqrt(D)
        p = blk._position_encode(blk.norm1(x0))
        s = blk.causal_bundle_trace(p)[0]
        e = recover_edges(s, self.gamma)
        amap = mapped_span(self.geom, set(self.chars), T)
        R = {ch: role_view(amap[ch]) for ch in self.chars}
        Fv = {ch: filler_view(amap[ch]) for ch in self.chars}
        # pre-normalize role/filler views; pair key normalization depends on
        # both factors, so keys are normalized per pair (cheap enough).
        keys_r = torch.stack([R[c] for c in self.chars])   # [C,T,D]
        keys_f = torch.stack([Fv[c] for c in self.chars])  # [C,T,D]
        rows = []
        for t in range(1, T):
            et = e[t]
            etn = et / (et.norm() + 1e-8)
            # all pair keys at position t: R(v)[t] * F(u)[t-1] -> [C,C,D]
            rv = keys_r[:, t, :]      # [C,D] role side (current char)
            fv = keys_f[:, t - 1, :]  # [C,D] filler side (prev char)
            K = rv.unsqueeze(0) * fv.unsqueeze(1)             # [C(u),C(v),D]
            Kn = K / (K.norm(dim=-1, keepdim=True) + 1e-8)
            cos = torch.einsum("uvd,d->uv", Kn, etn)          # [C,C]
            ci = self.chars.index(text[t - 1])
            cj = self.chars.index(text[t])
            flat = cos.reshape(-1)
            rank = int((flat > flat[ci * len(self.chars) + cj]).sum().item()) + 1
            rows.append({"t": t, "pair": text[t - 1] + text[t],
                         "rank": rank, "cos": round(float(cos[ci, cj]), 5)})
        return rows
