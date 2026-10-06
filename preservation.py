"""Information-preservation comparisons for controlled pairs (HDC-LM v0.3).

For controlled pairs of examples, compares two representation sets:

* cosine similarity (within-pair vs across-pair)
* Euclidean distance (mean within vs across)
* nearest-neighbor retrieval accuracy (can item A's representation pick its
  matching partner out of the batch?)
* class separability (ratio of across-class to within-class distance)
* probe accuracy hooks (delegated to probes.py; this module only organizes
  the pair structure)

Contrast types:
  same_entity_diff_context / diff_entity_same_context /
  same_facts_diff_order / same_entities_diff_relation /
  same_local_diff_global (recurrence/global-context check)
"""

import torch

from probes import _as_tensor, centroid_nn_accuracy, cosine_nn_accuracy


def pairwise_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine similarity between aligned rows of a and b. [N]."""
    A, B = _as_tensor(a), _as_tensor(b)
    An = A / (A.norm(dim=1, keepdim=True) + 1e-8)
    Bn = B / (B.norm(dim=1, keepdim=True) + 1e-8)
    return (An * Bn).sum(dim=1)


def pairwise_euclidean(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Euclidean distance between aligned rows of a and b. [N]."""
    return (_as_tensor(a) - _as_tensor(b)).norm(dim=1)


def retrieval_accuracy(queries: torch.Tensor, keys: torch.Tensor) -> dict:
    """Each query's match is the same-index key. Cosine argmax retrieval."""
    Q, K = _as_tensor(queries), _as_tensor(keys)
    Qn = Q / (Q.norm(dim=1, keepdim=True) + 1e-8)
    Kn = K / (K.norm(dim=1, keepdim=True) + 1e-8)
    pred = (Qn @ Kn.T).argmax(dim=1)
    target = torch.arange(len(Q))
    acc = float((pred == target).float().mean().item()) if len(Q) else 0.0
    return {"accuracy": acc, "n": len(Q), "chance": 1.0 / max(1, len(Q))}


def separability(X: torch.Tensor, labels) -> dict:
    """Across-class vs within-class mean Euclidean distance ratio.

    Ratio > 1 means class centers separate beyond within-class spread.
    """
    Xm = _as_tensor(X)
    lab = list(labels)
    within, across = [], []
    for i in range(len(Xm)):
        for j in range(i + 1, len(Xm)):
            d = float((Xm[i] - Xm[j]).norm().item())
            (within if lab[i] == lab[j] else across).append(d)
    mw = sum(within) / max(1, len(within))
    ma = sum(across) / max(1, len(across))
    return {"within_mean": mw, "across_mean": ma,
            "separability_ratio": (ma / mw) if mw > 0 else 0.0,
            "n_within": len(within), "n_across": len(across)}


def preservation_report(vecs_a, vecs_b, labels_a=None,
                        labels_b=None) -> dict:
    """Full comparison bundle for one controlled pair-set at one stage."""
    rep = {
        "mean_pair_cosine": float(pairwise_cosine(vecs_a, vecs_b).mean().item()),
        "mean_pair_euclidean": float(pairwise_euclidean(vecs_a, vecs_b).mean().item()),
        "retrieval": retrieval_accuracy(vecs_a, vecs_b),
    }
    if labels_a is not None:
        import torch as _t
        X = _t.cat([_as_tensor(vecs_a), _as_tensor(vecs_b)], dim=0)
        lab = list(labels_a) + list(labels_b if labels_b is not None else labels_a)
        rep["separability"] = separability(X, lab)
        rep["cosine_nn"] = cosine_nn_accuracy(X, _t.tensor(lab))
    return rep
