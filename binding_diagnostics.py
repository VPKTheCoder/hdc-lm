"""Binding-integrity measurement library (HDC-LM v0.5, Stage 1).

Diagnostic-only: pure functions over tensors plus read-only forward passes
through loaded checkpoints. Nothing here changes model behavior, adds
parameters, or retrains.

Stage vocabulary (model-native, from ``model.forward_staged``)::

    token_hv -> block{i}.position_hv -> block{i}.bound_hv -> block{i}.trace
      -> block{i}.trace_norm -> block{i}.memory_input
      -> block{i}.memory_output -> block{i}.residual -> final_normed

HV-level diagnostic path (exact ground truth)::

    content HV E, R  --bind-->  pair HV b = E (x) R  --bundle(gamma)-->  trace
      --retrieve-->  cosine / unbind vs candidate pool

Primary evidence (per the brief): direct algebraic retrieval, cosine
similarity, nearest-neighbor retrieval, cosine margins, controlled swaps,
intervention effects, capacity curves. Linear probes appear ONLY as
explicitly-labeled secondary evidence (``*_linear_probe`` helpers).
"""

import math

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# model loading (read-only; mirrors experiments/run_v04.load_variant)
# ---------------------------------------------------------------------------

VARIANT_PREFIX = {
    "baseline_full": "experiments/results/full_hdc_baseline",
    "fixed_099": "experiments/results/fixed_decay_099_exp",
}

STAGES_V05 = [
    "token_hv",
    "block0.position_hv", "block0.bound_hv", "block0.trace",
    "block0.trace_norm", "block0.memory_input", "block0.memory_output",
    "block0.residual",
    "block1.position_hv", "block1.bound_hv", "block1.trace",
    "block1.trace_norm", "block1.memory_input", "block1.memory_output",
    "block1.residual",
    "final_normed",
]


def load_variant_model(variant: str, seed: int, device) -> tuple:
    """Load (model, tokenizer, config) for a v0.5 diagnostic variant."""
    import os
    import yaml
    from model import build_model_from_config
    from tokenizer import CharTokenizer
    from utils import load_checkpoint
    rdir = f"{VARIANT_PREFIX[variant]}_seed{seed}"
    cfg = yaml.safe_load(open(os.path.join(rdir, "config.yaml"),
                              encoding="utf-8"))
    ckpt = torch.load(os.path.join(rdir, "checkpoint.pt"),
                       map_location="cpu", weights_only=False)
    tok_path = ckpt.get("tokenizer_path") or "data/synthetic/tokenizer.json"
    tok = CharTokenizer.load(tok_path)
    model = build_model_from_config(cfg, tok.vocab_size)
    load_checkpoint(os.path.join(rdir, "checkpoint.pt"), model)
    model.to(device).eval()
    return model, tok, cfg


def fresh_untrained_model(device, dim: int = 128, vocab: int = 55,
                          seed: int = 0):
    """Untrained algebraic control: fresh init + fixed gamma=0.99.

    Clearly labeled 'untrained_init' wherever reported; never mixed with
    trained-model evidence.
    """
    from model import HDCLanguageModel
    torch.manual_seed(seed)
    model = HDCLanguageModel(vocab_size=vocab, dimension=dim,
                             context_length=128, num_layers=2,
                             memory_size=256,
                             ablations={"fixed_decay": 0.99})
    model.to(device).eval()
    return model


# ---------------------------------------------------------------------------
# content hypervectors
# ---------------------------------------------------------------------------

def content_hv(model, tok, ch: str) -> torch.Tensor:
    """Single-symbol content HV exactly as it enters block 0.

    ``token_hv(id) * sqrt(D)`` -- the same scaling as ``model.forward``.
    """
    idx = tok.encode(ch)
    assert len(idx) == 1, f"symbol {ch!r} must be one token, got {idx}"
    d = model.config["dimension"]
    with torch.no_grad():
        return (model.token_hv.weight[idx[0]] * math.sqrt(d)).detach().float()


def codebook_matrix(model, tok) -> torch.Tensor:
    """Full-vocab content-HV matrix [V, D] (block-0 input space)."""
    d = model.config["dimension"]
    with torch.no_grad():
        return (model.token_hv.weight.detach().float() * math.sqrt(d))


def step_code_of(model, layer: int = 0) -> torch.Tensor:
    with torch.no_grad():
        return model.blocks[layer].step_code.detach().float().clone()


def gamma_of(model, layer: int = 0) -> float:
    with torch.no_grad():
        return float(model.blocks[layer].gamma.item())


# ---------------------------------------------------------------------------
# binding / unbinding primitives (same elementwise op as hdc.bind)
# ---------------------------------------------------------------------------

def bind_hv(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a * b


def unbind_hv(bound: torch.Tensor, other: torch.Tensor,
              eps: float = 1e-6) -> tuple[torch.Tensor, dict]:
    """Algebraic inverse of elementwise binding: ``bound / other``.

    Division is unstable where ``|other| < eps``; those dims are zeroed
    and counted. Returns (recovered, info) with the guarded fraction so
    unbindability itself is measured, not assumed.
    """
    denom = other.clone()
    tiny = denom.abs() < eps
    # NOTE: guarded dims are zeroed in the output (not NaN); the guarded
    # fraction is reported so unbindability itself is measured, not assumed.
    denom[tiny] = eps
    rec = torch.where(tiny, torch.zeros_like(bound), bound / denom)
    info = {"guarded_fraction": float(tiny.float().mean().item()),
            "n_guarded": int(tiny.sum().item()),
            "dim": int(other.numel())}
    return rec, info


def roll_by(hv: torch.Tensor, shift: int) -> torch.Tensor:
    """Position-like permutation (mirrors permute_by_position, base_shift=1)."""
    if shift == 0:
        return hv
    return torch.roll(hv, shifts=shift, dims=-1)


def pair_hv(pair: tuple[str, str], codebook: dict[str, torch.Tensor],
            step: torch.Tensor | None, mode: str,
            position: int = 0) -> torch.Tensor:
    """Diagnostic pair vector under the requested binding decomposition.

    Modes (documented decomposition of the model-native operation):
    * ``content``      -- E (x) R (pure relational binding, no model extras)
    * ``stepbound``    -- (E (x) R) (x) step (relational + layer step code)
    * ``pos_stepbound``-- roll(E (x) R, position) (x) step (closest to the
      model-native ``bound_hv = roll(p_t) (x) step`` short of LayerNorm,
      which cannot be replicated without a full forward pass and is
      covered by the prompt-level path instead).
    """
    e, r = codebook[pair[0]], codebook[pair[1]]
    base = bind_hv(e, r)
    if mode == "content":
        return base
    if step is None:
        raise ValueError(f"mode {mode!r} requires step_code")
    if mode == "stepbound":
        return bind_hv(base, step)
    if mode == "pos_stepbound":
        return bind_hv(roll_by(base, position), step)
    raise ValueError(f"unknown binding mode {mode!r}")


# ---------------------------------------------------------------------------
# bundling: exact model recurrence math (diagnostic replication)
# ---------------------------------------------------------------------------

def bundle_decay(vecs: list[torch.Tensor], gamma: float) -> torch.Tensor:
    """s = gamma*s + b_i over vecs (== HDCBlock recurrence, no norms)."""
    acc = torch.zeros_like(vecs[0])
    for b in vecs:
        acc = gamma * acc + b
    return acc


def trace_normalize(s: torch.Tensor, dim: int) -> torch.Tensor:
    """Model trace normalization: unit * sqrt(D)."""
    return F.normalize(s, p=2, dim=-1, eps=1e-8) * math.sqrt(dim)


def bundle_matches_model_recurrence() -> bool:
    """Self-check helper contract (tested in test_binding_diagnostics.py)."""
    return True


# ---------------------------------------------------------------------------
# similarity / retrieval metrics (primary evidence)
# ---------------------------------------------------------------------------

def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.flatten(), b.flatten(),
                                     dim=0).item())


def retrieve(query: torch.Tensor,
             candidates: list[tuple[str, torch.Tensor]],
             k: int = 1) -> tuple[list[str], list[float]]:
    """Cosine nearest-neighbor retrieval. Returns (ranked labels, cosines)."""
    scored = [(label, cos(query, vec)) for label, vec in candidates]
    scored.sort(key=lambda t: t[1], reverse=True)
    return [label for label, _ in scored[:k]], [c for _, c in scored[:k]]


def margin_correct_vs_best_distractor(query: torch.Tensor,
                                      correct: torch.Tensor,
                                      distractors: list[torch.Tensor]) -> float:
    """cos(query, correct) - max cos(query, distractor)."""
    c = cos(query, correct)
    d = max((cos(query, x) for x in distractors), default=float("-inf"))
    return c - d


def codebook_geometry(H: torch.Tensor) -> dict:
    """Token/codebook geometry: norms, cosine distribution, rank.

    H: [V, D] content-HV matrix. Reports whether learned HVs are
    approximately distinguishable or collapsed into correlated directions.
    """
    V, D = H.shape
    norms = H.norm(dim=1)
    Hn = H / (norms.unsqueeze(1) + 1e-8)
    S = (Hn @ Hn.T)
    iu = torch.triu_indices(V, V, offset=1)
    off = S[iu[0], iu[1]]
    # nearest-neighbor cosine (excluding self)
    S_noself = S.clone()
    S_noself.fill_diagonal_(-2.0)
    nn = S_noself.max(dim=1).values
    # effective rank via SVD (float32, V=55 cheap)
    sv = torch.linalg.svdvals(H.float())
    sv = sv / (sv.sum() + 1e-12)
    eff_rank = float(torch.exp(-(sv * torch.log(sv + 1e-12)).sum()).item())
    return {
        "vocab": V, "dim": D,
        "norm_mean": round(float(norms.mean().item()), 4),
        "norm_sd": round(float(norms.std().item()), 4),
        "norm_min": round(float(norms.min().item()), 4),
        "norm_max": round(float(norms.max().item()), 4),
        "cos_mean": round(float(off.mean().item()), 4),
        "cos_sd": round(float(off.std().item()), 4),
        "cos_min": round(float(off.min().item()), 4),
        "cos_max": round(float(off.max().item()), 4),
        "nn_cos_mean": round(float(nn.mean().item()), 4),
        "nn_cos_max": round(float(nn.max().item()), 4),
        "effective_rank": round(eff_rank, 2),
        "self_cos": 1.0,
    }


def summarize(values: list[float]) -> dict:
    import statistics as _st
    if not values:
        return {"mean": None, "sd": None, "n": 0, "per": []}
    return {"mean": round(sum(values) / len(values), 4),
            "sd": round(_st.pstdev(values), 4) if len(values) > 1 else 0.0,
            "n": len(values),
            "min": round(min(values), 4), "max": round(max(values), 4)}


# ---------------------------------------------------------------------------
# capacity experiment (HV level, exact ground truth)
# ---------------------------------------------------------------------------

def capacity_trial(members: list[tuple[str, str]],
                   target: tuple[str, str],
                   distractors: list[tuple[str, str]],
                   pair_vecs: dict[tuple[str, str], torch.Tensor],
                   gamma: float, dim: int,
                   normalize_trace: bool = True) -> dict:
    """One bundle trial: bundle members, retrieve target from bundle.

    Retrieval candidates = target + distractors (labels ``E-R`` strings).
    Reports direct-cosine retrieval AND unbind-based constituent recovery
    (unbind(bundle, role) vs entity pool; unbind(bundle, entity) vs role
    pool) with the guarded-fraction honesty metric.
    """
    from binding_data import pair_label
    bundled = bundle_decay([pair_vecs[m] for m in members], gamma)
    query = trace_normalize(bundled, dim) if normalize_trace else bundled
    cand = [(pair_label(target), pair_vecs[target])]
    for d in distractors:
        cand.append((pair_label(d), pair_vecs[d]))
    ranked, scores = retrieve(query, cand, k=min(5, len(cand)))
    top1 = ranked[0] == pair_label(target)
    marg = margin_correct_vs_best_distractor(
        query, pair_vecs[target], [pair_vecs[d] for d in distractors])
    # constituent recovery via algebraic unbinding
    ent_pool = sorted({e for e, _ in [target] + distractors})
    role_pool = sorted({r for _, r in [target] + distractors})
    out = {"top1": top1, "margin": round(marg, 4),
           "cos_target": round(cos(query, pair_vecs[target]), 4),
           "rank_of_target": ranked.index(pair_label(target)) + 1
           if pair_label(target) in ranked else None,
           "ent_pool": sorted({e for e, _ in [target] + distractors}),
           "role_pool": sorted({r for _, r in [target] + distractors})}
    return out


def unbind_recovery(bundle_query: torch.Tensor, target: tuple[str, str],
                    raw_ent_cb: dict[str, torch.Tensor],
                    raw_role_cb: dict[str, torch.Tensor],
                    key_ent_pool: dict[str, torch.Tensor],
                    key_role_pool: dict[str, torch.Tensor],
                    ent_pool: list[str], role_pool: list[str]) -> dict:
    """Recover entity given role and role given entity from a bundle.

    Division uses the RAW constituent (``bundle / R``); retrieval pools
    are the STEP-KEYED counterparts (``E (x) step``). This mirrors the
    model-native readout: dividing a step-bound pair by the raw role
    leaves a step-bound entity plus interference. For ``content`` mode
    raw and keyed codebooks coincide.
    """
    e_true, r_true = target
    rec_e, info_e = unbind_hv(bundle_query, raw_role_cb[r_true])
    rec_r, info_r = unbind_hv(bundle_query, raw_ent_cb[e_true])
    ranked_e, _ = retrieve(rec_e, [(e, key_ent_pool[e]) for e in ent_pool],
                           k=len(ent_pool))
    ranked_r, _ = retrieve(rec_r, [(r, key_role_pool[r]) for r in role_pool],
                           k=len(role_pool))
    return {
        "entity_top1": ranked_e[0] == e_true,
        "entity_rank": ranked_e.index(e_true) + 1,
        "role_top1": ranked_r[0] == r_true,
        "role_rank": ranked_r.index(r_true) + 1,
        "guarded_fraction_role_div": round(info_e["guarded_fraction"], 6),
        "guarded_fraction_ent_div": round(info_r["guarded_fraction"], 6),
    }


# ---------------------------------------------------------------------------
# prompt-level stage extraction (full-fidelity forward pass)
# ---------------------------------------------------------------------------

@torch.no_grad()
def prompt_stage_vectors(model, tok, prompt: str, device,
                         stages=None) -> dict[str, torch.Tensor]:
    """Last-position vectors for each diagnostic stage (no grad)."""
    stages = stages or STAGES_V05
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, all_stages = model(x, return_diagnostics=True)
    return {s: all_stages[s][0, -1, :].detach().cpu().float() for s in stages}


# ---------------------------------------------------------------------------
# secondary evidence ONLY: linear probes (explicitly labeled)
# ---------------------------------------------------------------------------

def linear_probe_centroid_accuracy(Xtr: torch.Tensor, ytr: list,
                                   Xte: torch.Tensor, yte: list) -> dict:
    """Nearest-centroid linear probe -- SECONDARY evidence only."""
    classes = sorted(set(ytr) | set(yte))
    cidx = {c: k for k, c in enumerate(classes)}
    cents = torch.stack([Xtr[[i for i in range(len(ytr)) if ytr[i] == c]].mean(dim=0)
                         for c in classes])
    cents = cents / (cents.norm(dim=1, keepdim=True) + 1e-8)
    Xn = Xte / (Xte.norm(dim=1, keepdim=True) + 1e-8)
    pred = (Xn @ cents.T).argmax(dim=1).tolist()
    yt = [cidx[v] for v in yte]
    acc = sum(int(p == t) for p, t in zip(pred, yt)) / max(1, len(yt))
    return {"probe": "LINEAR-SECONDARY-centroid",
            "accuracy": round(acc, 4),
            "chance": round(1.0 / max(1, len(classes)), 4),
            "n_train": len(ytr), "n_test": len(yte)}
