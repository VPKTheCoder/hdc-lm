"""Structured reasoning evaluation for HDC-LM v0.2 (separate module; evaluate.py untouched).

Method: closed candidate scoring. Each eval item provides in-context premises,
a query, and a candidate set. The prompt ``premises + query`` is encoded once;
each candidate completion is scored by teacher-forced NLL over its tokens
(conditioned on the prompt). Prediction = lowest-NLL candidate (exact match).

Metrics (kept separate, never fused into one score):
  * LM: validation loss, perplexity
  * reasoning: exact-match accuracy overall, by task, by depth (1-4),
    seen vs unseen
"""

import json
import math
import torch

from model import HDCLanguageModel


def build_prompt(item: dict) -> str:
    return " ".join(item["premises"]) + " " + item["query"]


@torch.no_grad()
def score_candidates(model, tok, prompt: str, candidates: list[str],
                     device, context_length: int | None = None) -> dict:
    """Return {candidate: mean-NLL per completion token}. Lower is better."""
    model.eval()
    scores = {}
    for cand in candidates:
        ids = tok.encode(prompt + cand)
        n_cand = len(tok.encode(cand))
        if context_length is not None:
            ids = ids[-context_length:]
            n_cand = min(n_cand, len(ids) - 1)
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        logp = torch.log_softmax(model(x), dim=-1)
        nll = -logp[0, torch.arange(y.size(1), device=device), y[0]]
        scores[cand] = float(nll[-n_cand:].mean().item())
    return scores


@torch.no_grad()
def predict(model, tok, item: dict, device, context_length: int | None = None) -> str:
    scores = score_candidates(model, tok, build_prompt(item),
                              item["candidates"], device, context_length)
    return min(scores, key=lambda c: (scores[c], c))


def evaluate_reasoning(model, tok, items: list[dict], device,
                       context_length: int | None = None,
                       progress: bool = False) -> dict:
    """Full structured eval. Returns per-item results + aggregate metrics."""
    per_item = []
    for k, item in enumerate(items):
        if progress and k % 100 == 0:
            print(f"  eval {k}/{len(items)}", flush=True)
        pred = predict(model, tok, item, device, context_length)
        per_item.append({"id": item["id"], "task": item["task"], "depth": item["depth"],
                         "seen": item["seen"], "answer": item["answer"],
                         "predicted": pred, "correct": pred == item["answer"]})
    return {"items": per_item, "metrics": aggregate(per_item)}


def aggregate(per_item: list[dict]) -> dict:
    def acc(rows):
        return (sum(r["correct"] for r in rows) / len(rows)) if rows else None
    by_task = {t: acc([r for r in per_item if r["task"] == t])
               for t in sorted({r["task"] for r in per_item})}
    by_depth = {d: acc([r for r in per_item if r["depth"] == d])
                for d in sorted({r["depth"] for r in per_item})}
    return {"n": len(per_item),
            "accuracy": acc(per_item),
            "by_task": by_task,
            "by_depth": {str(k): v for k, v in by_depth.items()},
            "seen_accuracy": acc([r for r in per_item if r["seen"]]),
            "unseen_accuracy": acc([r for r in per_item if not r["seen"]])}


@torch.no_grad()
def lm_metrics(model, loader, device) -> dict:
    model.eval()
    tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        tot += HDCLanguageModel.causal_loss(model(x), y).item()
        n += 1
    model.train()
    loss = tot / max(1, n)
    return {"val_loss": loss, "perplexity": math.exp(min(loss, 20))}


def load_eval_items(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
