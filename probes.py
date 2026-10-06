"""Lightweight diagnostic probes (HDC-LM v0.3).

Answers: "is property P linearly / directly recoverable from representation R?"
Deliberately weak probes first:

* ``centroid_nn_accuracy`` -- nearest-centroid cosine classifier (no training
  beyond class means; cannot itself perform reasoning).
* ``ridge_probe_accuracy`` -- closed-form linear least-squares classifier
  (one matrix solve, no hidden layers, no gradient training).
* ``cosine_nn_accuracy`` -- leave-one-out nearest-neighbor by cosine.

Anything nonlinear is out of scope here and, if ever added, must be labeled
as a separate experiment. All functions take explicit train/test splits so
training-set vs held-out probe accuracy is never conflated; helpers assert
disjoint indices when index lists are supplied.

Inputs are 2-D tensors ``[N, D]`` (one vector per example, e.g. the last
prompt position of a stage) plus integer labels.
"""

import torch


def _as_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float()
    import numpy as np
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def check_disjoint(train_idx, test_idx) -> None:
    """Raise if probe train/test indices overlap (leakage guard)."""
    s = set(int(i) for i in train_idx) & set(int(i) for i in test_idx)
    if s:
        raise ValueError(f"probe train/test overlap on indices {sorted(s)[:5]}")


def centroids(X: torch.Tensor, y: torch.Tensor) -> dict[int, torch.Tensor]:
    X = _as_tensor(X)
    y = _as_tensor(y).long()
    out = {}
    for c in sorted(set(y.tolist())):
        out[c] = X[y == c].mean(dim=0)
    return out


def centroid_nn_accuracy(X_train, y_train, X_test, y_test) -> dict:
    """Nearest-centroid cosine accuracy. Returns acc + per-class detail."""
    Xtr, ytr = _as_tensor(X_train), _as_tensor(y_train).long()
    Xte, yte = _as_tensor(X_test), _as_tensor(y_test).long()
    cents = centroids(Xtr, ytr)
    classes = sorted(cents)
    C = torch.stack([cents[c] for c in classes])
    C = C / (C.norm(dim=1, keepdim=True) + 1e-8)
    Xn = Xte / (Xte.norm(dim=1, keepdim=True) + 1e-8)
    sims = Xn @ C.T
    pred = torch.tensor([classes[i] for i in sims.argmax(dim=1).tolist()])
    acc = float((pred == yte).float().mean().item()) if len(yte) else 0.0
    return {"accuracy": acc, "n_train": len(ytr), "n_test": len(yte),
            "n_classes": len(classes),
            "chance": 1.0 / max(1, len(classes))}


def ridge_probe_accuracy(X_train, y_train, X_test, y_test,
                         l2: float = 1.0) -> dict:
    """Closed-form linear probe: one-hot ridge regression via lstsq.

    Linear only (``X @ W``); labeled as LINEAR so it can never be mistaken
    for a nonlinear reasoning probe.
    """
    Xtr, ytr = _as_tensor(X_train), _as_tensor(y_train).long()
    Xte, yte = _as_tensor(X_test), _as_tensor(y_test).long()
    classes = sorted(set(ytr.tolist()) | set(yte.tolist()))
    cidx = {c: k for k, c in enumerate(classes)}
    Y = torch.zeros(len(ytr), len(classes))
    for i, c in enumerate(ytr.tolist()):
        Y[i, cidx[c]] = 1.0
    # Augment bias, solve [X|1] W = Y with l2 damping via augmented rows.
    A = torch.cat([Xtr, torch.ones(len(Xtr), 1)], dim=1)
    B = torch.cat([Y, torch.zeros(A.size(1), len(classes))], dim=0)
    Aaug = torch.cat([A, (l2 ** 0.5) * torch.eye(A.size(1))], dim=0)
    sol = torch.linalg.lstsq(Aaug, B).solution
    pred = torch.tensor([classes[i] for i in
                         (torch.cat([Xte, torch.ones(len(Xte), 1)], dim=1)
                          @ sol).argmax(dim=1).tolist()])
    acc = float((pred == yte).float().mean().item()) if len(yte) else 0.0
    return {"accuracy": acc, "probe": "linear-ridge", "l2": l2,
            "n_train": len(ytr), "n_test": len(yte),
            "n_classes": len(classes),
            "chance": 1.0 / max(1, len(classes))}


def cosine_nn_accuracy(X, y, leave_one_out: bool = True) -> dict:
    """Nearest-neighbor accuracy by cosine similarity (direct recoverability)."""
    X = _as_tensor(X)
    y = _as_tensor(y).long()
    Xn = X / (X.norm(dim=1, keepdim=True) + 1e-8)
    S = Xn @ Xn.T
    if leave_one_out:
        S.fill_diagonal_(-1e9)
    pred_idx = S.argmax(dim=1)
    pred = y[pred_idx]
    acc = float((pred == y).float().mean().item()) if len(y) else 0.0
    n_classes = len(set(y.tolist()))
    return {"accuracy": acc, "n": len(y), "n_classes": n_classes,
            "chance": 1.0 / max(1, n_classes)}


def cosine_similarity_matrix(X) -> torch.Tensor:
    """Pairwise cosine similarity matrix for controlled-pair inspection."""
    X = _as_tensor(X)
    Xn = X / (X.norm(dim=1, keepdim=True) + 1e-8)
    return Xn @ Xn.T


def pairwise_discrimination(X, labels) -> dict:
    """Same-vs-different pairwise discrimination (generalization-safe).

    P(cosine(same-label pair) > cosine(different-label pair)) over all
    pairs. Well-defined even when test labels never appear in train
    (unlike centroid classification). Chance = 0.5. Also reports mean
    within/between cosine.
    """
    import itertools
    Xm = _as_tensor(X)
    lab = list(labels)
    Xn = Xm / (Xm.norm(dim=1, keepdim=True) + 1e-8)
    S = (Xn @ Xn.T).tolist()
    same, diff = [], []
    for i, j in itertools.combinations(range(len(lab)), 2):
        (same if lab[i] == lab[j] else diff).append(S[i][j])
    if not same or not diff:
        return {"auc_pairwise": None, "mean_same": None,
                "mean_diff": None, "n_same": len(same),
                "n_diff": len(diff), "chance": 0.5}
    wins = sum(1 for a in same for b in diff if a > b)
    ties = sum(1 for a in same for b in diff if a == b)
    total = len(same) * len(diff)
    return {"auc_pairwise": round((wins + 0.5 * ties) / total, 4),
            "mean_same": round(sum(same) / len(same), 4),
            "mean_diff": round(sum(diff) / len(diff), 4),
            "n_same": len(same), "n_diff": len(diff), "chance": 0.5}
