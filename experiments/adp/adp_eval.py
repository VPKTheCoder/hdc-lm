"""ADP metrics, baselines, and final evaluation (pre-registered).

All metrics are computed from predictions vs. the dense pair labels:
  acc_prev / acc_cur   per-character accuracy of the two ordered heads
  acc_exact            exact ordered-pair accuracy (both heads correct)
  macro_pair           mean per-pair exact accuracy over the distinct ordered
                       pairs present in the evaluated set (equal weight)
  macro_pair_heldout   macro restricted to the compositional holdout set H
  ce                   mean of the two heads' cross-entropies
Baselines (no learning, computed from TRAIN label counts only):
  majority_char        predict the single most frequent char per head
  freq_pair            predict the single most frequent ordered pair
  pos_majority_pair    predict argmax_t P(pair | t) from train
  markov_from_truth    DIAGNOSTIC: predict c_t = argmax P(c_t|c_{t-1}=true)
                       from train bigram counts (uses the true prev char;
                       a label-entropy meter, NOT a decoder baseline).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def metrics(logits_prev: torch.Tensor, logits_cur: torch.Tensor,
            y_prev: torch.Tensor, y_cur: torch.Tensor,
            heldout_ids: set[int] | None = None,
            pair_ids: torch.Tensor | None = None) -> dict:
    lp_c = logits_prev.argmax(-1)
    lc_c = logits_cur.argmax(-1)
    ok_p = (lp_c == y_prev)
    ok_c = (lc_c == y_cur)
    ok = ok_p & ok_c
    out = {
        "n": int(y_prev.numel()),
        "acc_prev": ok_p.float().mean().item(),
        "acc_cur": ok_c.float().mean().item(),
        "acc_exact": ok.float().mean().item(),
        "ce": ((F.cross_entropy(logits_prev, y_prev)
                + F.cross_entropy(logits_cur, y_cur)) / 2.0).item(),
    }
    # macro over distinct ordered pairs present
    keys = y_prev * logits_prev.size(-1) + y_cur
    uniq = torch.unique(keys)
    per = []
    for k in uniq.tolist():
        m = keys == k
        per.append(ok[m].float().mean().item())
    out["macro_pair"] = sum(per) / len(per)
    out["n_pairs"] = int(uniq.numel())
    if heldout_ids is not None and pair_ids is not None:
        hm = torch.tensor([int(k) in heldout_ids for k in keys.tolist()],
                          dtype=torch.bool)
        n_h = int(hm.sum())
        out["n_heldout"] = n_h
        if n_h:
            per = []
            for k in torch.unique(keys[hm]).tolist():
                m = (keys == k) & hm
                per.append(ok[m].float().mean().item())
            out["macro_pair_heldout"] = sum(per) / len(per)
            out["acc_exact_heldout"] = ok[hm].float().mean().item()
            out["acc_prev_heldout"] = ok_p[hm].float().mean().item()
            out["acc_cur_heldout"] = ok_c[hm].float().mean().item()
        else:
            for k in ("macro_pair_heldout", "acc_exact_heldout",
                      "acc_prev_heldout", "acc_cur_heldout"):
                out[k] = None
    return out


class TrainBaselines:
    """No-learning baselines fit on TRAIN label counts only."""

    def __init__(self, train_prev: torch.Tensor, train_cur: torch.Tensor,
                 train_pos: torch.Tensor, n_cls: int, pos_dim: int):
        self.n_cls = n_cls
        self.prev_marg = torch.bincount(train_prev, minlength=n_cls)
        self.cur_marg = torch.bincount(train_cur, minlength=n_cls)
        self.prev_maj = int(self.prev_marg.argmax())
        # most frequent ordered pair
        keys = (train_prev * n_cls + train_cur)
        self.pair_maj = int(torch.bincount(keys, minlength=n_cls * n_cls).argmax())
        self.pair_pred_prev = self.pair_maj // n_cls
        self.pair_pred_cur = self.pair_maj % n_cls
        # per-position majority pair
        self.pos_tbl = torch.zeros((pos_dim, n_cls * n_cls), dtype=torch.long)
        for t in range(pos_dim):
            m = train_pos == t
            if int(m.sum()) >= 1:
                self.pos_tbl[t] = torch.bincount(keys[m],
                                                 minlength=n_cls * n_cls)
        # Markov P(cur | prev) from train
        self.markov = torch.zeros(n_cls, n_cls, dtype=torch.long)
        for a, b in zip(train_prev.tolist(), train_cur.tolist()):
            self.markov[a, b] += 1

    def majority_char(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        prev = torch.full((n,), int(self.prev_marg.argmax()), dtype=torch.long)
        cur = torch.full((n,), int(self.cur_marg.argmax()), dtype=torch.long)
        return prev, cur

    def freq_pair(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        prev = torch.full((n,), self.pair_pred_prev, dtype=torch.long)
        cur = torch.full((n,), self.pair_pred_cur, dtype=torch.long)
        return prev, cur

    def pos_majority_pair(self, pos: torch.Tensor
                          ) -> tuple[torch.Tensor, torch.Tensor]:
        n = pos.size(0)
        pred_prev = torch.full((n,), self.pair_pred_prev, dtype=torch.long)
        pred_cur = torch.full((n,), self.pair_pred_cur, dtype=torch.long)
        for i, t in enumerate(pos.tolist()):
            row = self.pos_tbl[min(int(t), self.pos_tbl.size(0) - 1)]
            if int(row.sum()) > 0:
                k = int(row.argmax())
                pred_prev[i] = k // self.n_cls
                pred_cur[i] = k % self.n_cls
        return pred_prev, pred_cur

    def markov_from_truth(self, y_prev_true: torch.Tensor
                          ) -> tuple[torch.Tensor, torch.Tensor]:
        """DIAGNOSTIC: uses the TRUE previous char (label-entropy meter)."""
        n = y_prev_true.size(0)
        prev = torch.full((n,), int(self.prev_marg.argmax()), dtype=torch.long)
        cur = torch.empty(n, dtype=torch.long)
        for i, a in enumerate(y_prev_true.tolist()):
            row = self.markov[a]
            cur[i] = int(row.argmax()) if int(row.sum()) > 0 else int(self.cur_marg.argmax())
        return prev, cur
