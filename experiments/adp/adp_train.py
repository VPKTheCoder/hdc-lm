"""ADP decoder arms and training loop (pre-registered; see PROTOCOL.md).

Arms (all trained on the SAME train edges, same val pool, same budget):
  linear_edge        W: e_t (std) -> 2 x C logits          (no position)
  linear_edge_pos    W: [e_t; onehot(t)] -> 2 x C logits
  mlp_edge_nopos     MLP: e_t -> H -> two C-way heads       (no position)
  mlp_edge_pos       MLP: [e_t; onehot(t)] -> H -> two C-way heads   (PRIMARY)
  mlp_pos_only       same as mlp_edge_pos with edge block ZEROED
                     (position/frequency shortcut meter)
  control_onehot_pair same MLP on [onehot(prev); onehot(cur); onehot(pos)]
                     -> two heads (positive control; must reach ~1.0)
  control_shuffle    mlp_edge_pos with TRAIN labels permuted (negative control;
                     val/test labels unchanged)

Convergence is INDEPENDENT of the positive control (DESIGN_REVIEW C9):
Adam lr 1e-3, batch 256, val check every 200 steps, early stop when val CE
has not improved for PATIENCE checks, hard cap MAX_STEPS. Model selection =
best val exact-pair accuracy; test evaluated once, after freezing.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAX_STEPS = 6000
BATCH = 256
LR = 1e-3
CHECK_EVERY = 200
PATIENCE = 10          # val checks without CE improvement -> stop
POS_DIM = 128          # one-hot width for absolute position t (streams <= 128)
HIDDEN = 128           # mlp_edge_pos: 256->128->128 + heads ~= 62k params


def set_threads(n: int = 1) -> None:
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


class TwoHeadDecoder(nn.Module):
    """Shared trunk -> two heads (prev-char filler head, cur-char role head)."""

    def __init__(self, in_dim: int, hidden: int, n_cls: int, linear: bool):
        super().__init__()
        self.linear = linear
        if linear:
            self.head_prev = nn.Linear(in_dim, n_cls)
            self.head_cur = nn.Linear(in_dim, n_cls)
        else:
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU())
            self.head_prev = nn.Linear(hidden, n_cls)
            self.head_cur = nn.Linear(hidden, n_cls)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.linear:
            return self.head_prev(x), self.head_cur(x)
        z = self.trunk(x)
        return self.head_prev(z), self.head_cur(z)


def build_input(edges: torch.Tensor, pos: torch.Tensor, mode: str,
                n_cls: int) -> torch.Tensor:
    """Assemble decoder input features per mode.

    edges: [N, D] standardized; pos: [N] absolute positions (long).
    """
    N = edges.size(0)
    if mode == "onehot_pair":
        raise RuntimeError("use build_onehot_input for onehot_pair")
    if mode == "edge":
        return edges
    if mode == "edge_pos":
        oh = torch.zeros(N, POS_DIM)
        oh[torch.arange(N), pos.clamp(max=POS_DIM - 1)] = 1.0
        return torch.cat([edges, oh], dim=1)
    if mode == "pos_only":
        oh = torch.zeros(N, POS_DIM)
        oh[torch.arange(N), pos.clamp(max=POS_DIM - 1)] = 1.0
        return oh
    raise ValueError(f"unknown mode {mode!r}")


def build_onehot_input(prev: torch.Tensor, cur: torch.Tensor,
                       pos: torch.Tensor, n_cls: int) -> torch.Tensor:
    N = prev.size(0)
    a = F.one_hot(prev, n_cls).float()
    b = F.one_hot(cur, n_cls).float()
    oh = torch.zeros(N, POS_DIM)
    oh[torch.arange(N), pos.clamp(max=POS_DIM - 1)] = 1.0
    return torch.cat([a, b, oh], dim=1)


ARM_SPECS = {
    # name: (mode, linear, uses_standardization)
    "linear_edge": ("edge", True, True),
    "linear_edge_pos": ("edge_pos", True, True),
    "mlp_edge_nopos": ("edge", False, True),
    "mlp_edge_pos": ("edge_pos", False, True),
    "mlp_pos_only": ("pos_only", False, False),
    "control_onehot_pair": ("onehot_pair", False, False),
    "control_shuffle": ("edge_pos", False, True),
}


def make_arm(arm: str, n_cls: int) -> TwoHeadDecoder:
    mode, linear, _ = ARM_SPECS[arm]
    in_dim = {"edge": None, "edge_pos": None, "pos_only": POS_DIM,
              "onehot_pair": 2 * n_cls + POS_DIM}[mode]
    if in_dim is None:
        raise RuntimeError("edge modes size in_dim at train time")
    return TwoHeadDecoder(in_dim, HIDDEN, n_cls, linear)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def exact_acc(logits_p: torch.Tensor, logits_c: torch.Tensor,
              y_prev: torch.Tensor, y_cur: torch.Tensor) -> float:
    ok = ((logits_p.argmax(-1) == y_prev) & (logits_c.argmax(-1) == y_cur))
    return ok.float().mean().item()


@torch.no_grad()
def eval_val(model: nn.Module, feats: dict, y_prev: torch.Tensor,
             y_cur: torch.Tensor, mode: str, n_cls: int) -> dict:
    model.eval()
    if mode == "onehot_pair":
        x = build_onehot_input(y_prev, y_cur, feats["pos"], n_cls)
    else:
        x = build_input(feats["edges"], feats["pos"], mode, n_cls)
    lp, lc = model(x)
    ce = (F.cross_entropy(lp, y_prev) + F.cross_entropy(lc, y_cur)).item()
    return {"val_ce": ce / 2.0,
            "val_acc_prev": (lp.argmax(-1) == y_prev).float().mean().item(),
            "val_acc_cur": (lc.argmax(-1) == y_cur).float().mean().item(),
            "val_acc_exact": exact_acc(lp, lc, y_prev, y_cur)}


def train_arm(arm: str, seed: int, data: dict, log_every: int = 20,
              max_steps: int | None = None) -> dict:
    """Train one arm on the prebuilt `data` dict (see run_adp.prep_features).

    Returns metrics dict with history and wall time. Raises on non-finite.
    """
    mode, linear, uses_std = ARM_SPECS[arm]
    n_cls = data["n_cls"]
    shuffle_labels = (arm == "control_shuffle")
    rng = random.Random(seed)
    torch.manual_seed(seed)

    edges_tr = data["train"]["edges"] if uses_std or mode != "onehot_pair" \
        else None
    pos_tr = data["train"]["pos"]
    y_prev_tr, y_cur_tr = data["train"]["prev"].clone(), data["train"]["cur"].clone()
    if shuffle_labels:
        # permute labels across training examples only (fixed per seed);
        # val/test keep true labels (evaluated unchanged at test time).
        perm = torch.randperm(y_prev_tr.size(0),
                              generator=torch.Generator().manual_seed(seed + 1))
        y_prev_tr, y_cur_tr = y_prev_tr[perm], y_cur_tr[perm]

    if mode == "onehot_pair":
        x_tr = build_onehot_input(y_prev_tr, y_cur_tr, pos_tr, n_cls)
        in_dim = x_tr.size(1)
    else:
        x_tr = build_input(edges_tr, pos_tr, mode, n_cls)
        in_dim = x_tr.size(1)

    model = TwoHeadDecoder(in_dim, HIDDEN, n_cls, linear)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    N = x_tr.size(0)
    steps_max = max_steps or MAX_STEPS

    val = data["val"]
    y_prev_va, y_cur_va = val["prev"], val["cur"]

    history = {"step": [], "train_ce": [], "val": []}
    best = {"val_acc_exact": -1.0, "state": None, "step": -1}
    best_ce = math.inf
    stale = 0
    t0 = time.time()
    g = torch.Generator().manual_seed(seed)
    converged = None
    for step in range(1, steps_max + 1):
        idx = torch.randint(0, N, (min(BATCH, N),), generator=g)
        xb, yp, yc = x_tr[idx], y_prev_tr[idx], y_cur_tr[idx]
        lp, lc = model(xb)
        loss = F.cross_entropy(lp, yp) + F.cross_entropy(lc, yc)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{arm} seed {seed}: non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == 1:
            history["step"].append(step)
            history["train_ce"].append(loss.item() / 2.0)
        if step % CHECK_EVERY == 0:
            vm = eval_val(model, val, y_prev_va, y_cur_va, mode, n_cls)
            history["val"].append({"step": step, **{k: round(v, 6) for k, v in vm.items()}})
            if vm["val_acc_exact"] > best["val_acc_exact"] + 1e-9:
                best = {"val_acc_exact": vm["val_acc_exact"],
                        "state": {k: v.detach().clone() for k, v in
                                  model.state_dict().items()},
                        "step": step}
            if vm["val_ce"] < best_ce - 1e-4:
                best_ce = vm["val_ce"]
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    converged = f"early-stop (no val-CE improvement for {PATIENCE} checks)"
                    break
    if converged is None:
        converged = "max-steps"
    if best["state"] is None:  # no val check ran (degenerate); use final
        best["state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        best["step"] = steps_max
    dt = time.time() - t0
    return {"arm": arm, "seed": seed, "params": n_params(model),
            "in_dim": in_dim, "hidden": HIDDEN, "linear": linear,
            "steps_run": history["step"][-1] if history["step"] else 0,
            "convergence": converged, "wall_s": round(dt, 2),
            "best_val_exact": best["val_acc_exact"], "best_step": best["step"],
            "history": history, "state": best["state"],
            "train_examples": int(N), "val_examples": int(y_prev_va.size(0))}
