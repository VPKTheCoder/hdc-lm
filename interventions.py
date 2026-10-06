"""Counterfactual intervention tests (HDC-LM v0.3, Phase 6).

Distinguishes "information exists" from "information controls the prediction":
run normal inference, replace ONE internal stage, continue the forward pass,
and measure the output change.

Supported intervention builders (all mathematically meaningful per-stage):

* ``zero_stage(stage)`` -- zero a stage (tests dependence on that pathway).
* ``swap_stage(stage, donor)`` -- replace a stage with a donor run's stage
  (e.g. entity-swapped prompt; tests whether that stage carries the
  entity/relation/position difference).
* ``remove_recurrence(layer)`` -- replace ``block{i}.trace`` with the
  per-position ``block{i}.bound_hv`` (i.e. what the trace would be without
  history accumulation).
* ``remove_memory(layer)`` -- zero ``block{i}.memory_output`` (residual-only
  path; tests memory dependence).

``run_intervention`` records: original prediction, intervened prediction,
per-candidate NLLs before/after, logit difference at the scored position,
and target correctness before/after. Scoring reuses the closed-candidate
teacher-forced NLL method from reason_eval.py (no open-ended generation).
"""

import torch

from reason_eval import build_prompt, score_candidates


def zero_stage(stage: str) -> dict:
    return {stage: lambda old: torch.zeros_like(old)}


def swap_stage(stage: str, donor_value: torch.Tensor) -> dict:
    donor = donor_value.detach().clone()
    return {stage: lambda old: donor.to(old.device).type_as(old)}


def remove_recurrence(layer: int = 0):
    """Override factory needing the base run's bound_hv; see run_intervention."""
    return ("remove_recurrence", layer)


def remove_memory(layer: int = 0) -> dict:
    return {f"block{layer}.memory_output": lambda old: torch.zeros_like(old)}


def _candidate_nlls(model, tok, prompt, candidates, device, context_length):
    return score_candidates(model, tok, prompt, candidates, device,
                            context_length)


def _adapt(donor: torch.Tensor, t: int) -> torch.Tensor:
    """Truncate or repeat-last-pad donor [1,T,D] to length t."""
    if donor.size(1) == t:
        return donor
    if donor.size(1) > t:
        return donor[:, :t, :]
    pad = donor[:, -1:, :].expand(-1, t - donor.size(1), -1)
    return torch.cat([donor, pad], dim=1)


@torch.no_grad()
def _score_with(model, tok, full_ids: list[int], n_cand: int,
                interventions=None, donor_stages: dict | None = None,
                stage_filter: str | None = None) -> float:
    """Mean NLL over the last n_cand tokens of full_ids under interventions.

    When ``donor_stages`` + ``stage_filter`` are given, the donor stage is
    length-adapted to this exact input (per-candidate alignment), then swapped.
    """
    import torch as _t
    device = next(model.parameters()).device
    x = _t.tensor([full_ids[:-1]], dtype=_t.long, device=device)
    y = _t.tensor([full_ids[1:]], dtype=_t.long, device=device)
    iv = dict(interventions or {})
    if donor_stages is not None and stage_filter is not None:
        d = donor_stages[stage_filter].detach()
        iv[stage_filter] = _adapt(d.to(x.device), x.size(1)).type_as(
            model.token_hv.weight)
    logits, _ = model(x, return_diagnostics=True, interventions=iv or None)
    logp = _t.log_softmax(logits, dim=-1)
    nll = -logp[0, _t.arange(y.size(1), device=device), y[0]]
    return float(nll[-n_cand:].mean().item())


@torch.no_grad()
def run_intervention(model, tok, item: dict, intervention: dict,
                     device, context_length=None, donor_item: dict | None = None,
                     stage_filter: str | None = None) -> dict:
    """Run one counterfactual. Returns a record dict.

    ``intervention`` maps stage key -> tensor/callable, except the special
    ``{"_kind": ("remove_recurrence", layer)}`` form built by
    ``remove_recurrence`` which is resolved against the base run's bound_hv.
    If ``donor_item`` is given with ``stage_filter``, the intervention is
    built by running the donor prompt and swapping that stage.
    """
    model.eval()
    prompt = build_prompt(item)
    base_scores = _candidate_nlls(model, tok, prompt, item["candidates"],
                                  device, context_length)
    base_pred = min(base_scores, key=lambda c: (base_scores[c], c))

    no_rec = isinstance(intervention, tuple) and intervention[0] == "remove_recurrence"
    no_rec_layer = intervention[1] if no_rec else 0

    def full_ids(cand: str):
        ids = tok.encode(prompt + cand)
        n_cand = len(tok.encode(cand))
        if context_length is not None:
            ids = ids[-context_length:]
            n_cand = min(n_cand, len(ids) - 1)
        return ids, n_cand

    int_scores: dict = {}
    donor_cache: dict = {}
    import torch as _t2
    for cand in item["candidates"]:
        ids, n_cand = full_ids(cand)
        iv = dict(intervention) if isinstance(intervention, dict) else {}
        if no_rec:
            bx = _t2.tensor([ids[:-1]], dtype=_t2.long, device=device)
            _, bstages = model(bx, return_diagnostics=True)
            bnd = bstages[f"block{no_rec_layer}.bound_hv"].detach().clone()
            iv[f"block{no_rec_layer}.trace"] = _adapt(
                bnd.to(device), len(ids) - 1).type_as(model.token_hv.weight)
        dstages = None
        if donor_item is not None and stage_filter is not None:
            if cand not in donor_cache:
                dids_full = tok.encode(build_prompt(donor_item) + cand)
                if context_length is not None:
                    dids_full = dids_full[-context_length:]
                dx = torch.tensor([dids_full[:-1]], dtype=torch.long,
                                  device=device)
                _, dstages_full = model(dx, return_diagnostics=True)
                donor_cache[cand] = {stage_filter: dstages_full[stage_filter]}
            dstages = donor_cache[cand]
        int_scores[cand] = _score_with(model, tok, ids, n_cand,
                                       interventions=iv,
                                       donor_stages=dstages,
                                       stage_filter=stage_filter)
    int_pred = min(int_scores, key=lambda c: (int_scores[c], c))

    # Logit difference at the last prompt position for the true-answer span:
    # use mean-NLL delta on the answer as the scalar causal effect.
    nll_delta = {c: round(int_scores[c] - base_scores[c], 4)
                 for c in item["candidates"]}
    if donor_item is not None and stage_filter is not None:
        stage_keys = [stage_filter + " (donor-swap)"]
    elif no_rec:
        stage_keys = [f"block{no_rec_layer}.trace <- bound (no-recurrence)"]
    elif isinstance(intervention, dict):
        stage_keys = sorted(intervention.keys())
    else:
        stage_keys = []
    return {
        "id": item.get("id"), "stage": stage_keys,
        "original_prediction": base_pred, "changed_prediction": int_pred,
        "switched": base_pred != int_pred,
        "base_scores": {c: round(v, 4) for c, v in base_scores.items()},
        "intervened_scores": {c: round(v, 4) for c, v in int_scores.items()},
        "nll_delta": nll_delta,
        "answer": item.get("answer"),
        "correct_before": base_pred == item.get("answer"),
        "correct_after": int_pred == item.get("answer"),
    }
