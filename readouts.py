"""Zero-parameter algebraic readouts (HDC-LM v0.6, Stage 1).

FROZEN, no training, no new parameters. Every readout is a pure function of:

  trace      -- one frozen representation vector (a model stage, last position)
  query      -- QueryInfo parsed from the QUERY STRING ONLY (the task)
  candidates -- closed candidate strings (given at inference, as for the head)
  codebook   -- the model's own symbol HVs + step vectors (generic knowledge)

Readouts NEVER receive premises, answers, or metadata (enforced by tests:
this module does not import reason_data, and no function takes an item).

Readout inventory (each with a mathematical interpretation):

A. direct_pair      score(E,R) = cos(T, key(E,R)); key in
                               {raw E(x)R, step-keyed, pos0-keyed}
B. role_conditioned score(E | R) via resonance  cos(T(*)R, E_key)
                               or unbinding     cos(T(/)R, E_key)
C. entity_conditioned (symmetric, for role answers)
D. unbindkehr       explicit two-direction division readout (alias grid)
E. reconstruct      = A with keyed construction (candidate bound vector
                      rebuilt from codebook, compared to trace)
F. resonance        multiply-then-match (matched filter, no division)

Chain scoring (composition WITHOUT new parameters):
G. chain2  score(F | start) = max_M cos(T,P(start,M)) + cos(T,P(M,F))
H. chain3  score(F | start) = max over (M1,M2) of the 3-link sum

Controls (runner-side, premise-aware, clearly labeled -- NOT readouts):
  head NLL baseline, recency/first-mention/absent-entity heuristics.
"""

import re
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# query parsing (query string only -- the task definition)
# ---------------------------------------------------------------------------

class QueryInfo:
    def __init__(self, kind: str, **kw):
        self.kind = kind  # who_role | what_entity | reach | who_rel
        self.__dict__.update(kw)

    def __repr__(self):
        return f"QueryInfo({self.kind}, {self.__dict__})"


def parse_query(query: str) -> QueryInfo:
    """Parse ONLY the query string into task structure."""
    q = query.strip()
    m = re.fullmatch(r"Who is the ([A-Za-z])\?", q)
    if m:
        return QueryInfo("who_role", role=m.group(1))
    m = re.fullmatch(r"What is ([A-Za-z])\?", q)
    if m:
        return QueryInfo("what_entity", entity=m.group(1))
    m = re.fullmatch(r"([A-Za-z]) reaches in (one|two|three) hops", q)
    if m:
        depth = {"one": 1, "two": 2, "three": 3}[m.group(2)]
        return QueryInfo("reach", start=m.group(1), depth=depth)
    m = re.fullmatch(r"Who is (above|below) ([A-Za-z])\?", q)
    if m:
        return QueryInfo("who_rel", relation=m.group(1), entity=m.group(2))
    raise ValueError(f"unparseable query: {query!r}")


# ---------------------------------------------------------------------------
# candidate / codebook keys
# ---------------------------------------------------------------------------

def cand_symbol(cand: str) -> str | None:
    """' A.' -> 'A'; multi-symbol candidates -> None (no single key)."""
    letters = re.findall(r"[A-Za-z]", cand)
    if len(letters) == 1:
        return letters[0]
    return None


def char_key(codebook: dict[str, torch.Tensor], cand: str) -> torch.Tensor:
    """Key vector for a candidate string.

    Single-symbol: exact content HV. Multi-symbol (e.g. ' Aster.'): mean
    of constituent char HVs (documented construction, same for all methods).
    """
    letters = re.findall(r"[A-Za-z]", cand)
    vecs = [codebook[ch] for ch in letters]
    return torch.stack(vecs).mean(dim=0)


def pair_key(codebook: dict[str, torch.Tensor], e: str, r: str,
             step: torch.Tensor | None = None, pos: int | None = None
             ) -> torch.Tensor:
    """Candidate bound vector rebuilt from codebook (readout E / A)."""
    base = codebook[e] * codebook[r]
    if pos is not None:
        base = torch.roll(base, shifts=pos, dims=-1)
    if step is not None:
        base = base * step
    return base


def keyed(codebook: dict[str, torch.Tensor], sym: str,
           step: torch.Tensor | None) -> torch.Tensor:
    return codebook[sym] * step if step is not None else codebook[sym]


# ---------------------------------------------------------------------------
# core scoring ops
# ---------------------------------------------------------------------------

def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item())


def _div(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    denom = b.clone()
    tiny = denom.abs() < eps
    denom[tiny] = eps
    return torch.where(tiny, torch.zeros_like(a), a / denom)


# ---------------------------------------------------------------------------
# readouts: each returns {candidate: score} (higher = better)
# ---------------------------------------------------------------------------

def readout_direct(trace: torch.Tensor, qi: QueryInfo, candidates: list[str],
                   codebook: dict, step=None, pos=None) -> dict:
    """A/E: score each candidate by compatibility with a rebuilt bound vector.

    who_role:  score(E) = cos(T, pair(E, role))
    what_entity: score(R) = cos(T, pair(entity, R))
    reach:     score(F) = cos(T, pair(start, F))  [1-link probe, expected weak]
    who_rel:   score(E) = cos(T, pair(entity, E)) [entity-entity association]
    """
    out = {}
    for c in candidates:
        s = cand_symbol(c)
        if qi.kind == "who_role" and s is not None:
            out[c] = _cos(trace, pair_key(codebook, s, qi.role, step, pos))
        elif qi.kind == "what_entity":
            key_c = char_key(codebook, c)
            # role answers: match raw role HV directly (correlation baseline)
            out[c] = _cos(trace, key_c)
        elif qi.kind == "reach" and s is not None:
            out[c] = _cos(trace, pair_key(codebook, qi.start, s, step, pos))
        elif qi.kind == "who_rel" and s is not None:
            out[c] = _cos(trace, pair_key(codebook, qi.entity, s, step, pos))
        else:
            out[c] = _cos(trace, char_key(codebook, c))
    return out


def readout_resonance(trace: torch.Tensor, qi: QueryInfo,
                      candidates: list[str], codebook: dict,
                      step=None) -> dict:
    """F: matched filter -- multiply trace by the known query constituent,
    then match the target pool. No division (no blowup).

    who_role:  score(E) = cos(T(*)R_role, key(E))
    what_entity: score(R) = cos(T(*)E_entity, key(R))
    """
    out = {}
    for c in candidates:
        if qi.kind == "who_role":
            s = cand_symbol(c)
            if s is None:
                out[c] = _cos(trace, char_key(codebook, c))
            else:
                out[c] = _cos(trace * codebook[qi.role],
                              keyed(codebook, s, step))
        elif qi.kind == "what_entity":
            s = cand_symbol(c)
            if s is None:
                out[c] = _cos(trace, char_key(codebook, c))
            else:
                out[c] = _cos(trace * codebook[qi.entity],
                              keyed(codebook, s, step))
        else:
            out[c] = _cos(trace, char_key(codebook, c))
    return out


def readout_unbind(trace: torch.Tensor, qi: QueryInfo,
                   candidates: list[str], codebook: dict,
                   step=None) -> dict:
    """B/C/D: divide trace by the known query constituent (v0.5 convention:
    divide by RAW, match against STEP-KEYED pool), then match target pool."""
    out = {}
    for c in candidates:
        if qi.kind == "who_role":
            s = cand_symbol(c)
            if s is None:
                out[c] = _cos(trace, char_key(codebook, c))
            else:
                rec = _div(trace, codebook[qi.role])
                out[c] = _cos(rec, keyed(codebook, s, step))
        elif qi.kind == "what_entity":
            if cand_symbol(c) is None:
                out[c] = _cos(trace, char_key(codebook, c))
            else:
                rec = _div(trace, codebook[qi.entity])
                out[c] = _cos(rec, keyed(codebook, cand_symbol(c), step))
        else:
            out[c] = _cos(trace, char_key(codebook, c))
    return out


def readout_chain(trace: torch.Tensor, qi: QueryInfo, candidates: list[str],
                  codebook: dict, step=None,
                  mids: list[str] | None = None) -> dict:
    """G/H: compositional path scoring over intermediates.

    score(F | start) = max over intermediate path of summed link
    compatibilities, compat(U->V) = cos(T, pair(U,V)).
    Intermediates range over single-symbol candidates (closed set).
    depth=1 falls back to direct link scoring.
    """
    if qi.kind != "reach":
        return readout_direct(trace, qi, candidates, codebook, step)
    pool = mids or [s for s in (cand_symbol(c) for c in candidates)
                    if s is not None]
    out = {}
    links: dict[tuple[str, str], float] = {}
    syms = set(pool) | {qi.start}
    for u in syms:
        for v in syms:
            if u != v:
                links[(u, v)] = _cos(trace, pair_key(codebook, u, v, step))
    for c in candidates:
        f = cand_symbol(c)
        if f is None:
            out[c] = _cos(trace, char_key(codebook, c))
            continue
        if qi.depth == 1:
            out[c] = links.get((qi.start, f), float("-inf"))
        elif qi.depth == 2:
            best = float("-inf")
            for m in pool:
                if m in (qi.start, f):
                    continue
                s = links.get((qi.start, m), float("-inf")) + \
                    links.get((m, f), float("-inf"))
                best = max(best, s)
            out[c] = best
        elif qi.depth == 3:
            best = float("-inf")
            for m1 in pool:
                if m1 in (qi.start, f):
                    continue
                for m2 in pool:
                    if m2 in (qi.start, m1, f):
                        continue
                    s = links.get((qi.start, m1), float("-inf")) + \
                        links.get((m1, m2), float("-inf")) + \
                        links.get((m2, f), float("-inf"))
                    best = max(best, s)
            out[c] = best
        else:
            raise ValueError(qi.depth)
    return out


READOUTS = {
    "direct_raw": lambda t, q, c, cb, st: readout_direct(t, q, c, cb),
    "direct_step": lambda t, q, c, cb, st: readout_direct(
        t, q, c, cb, st["step1"]),
    "resonance_raw": lambda t, q, c, cb, st: readout_resonance(t, q, c, cb),
    "resonance_step": lambda t, q, c, cb, st: readout_resonance(
        t, q, c, cb, st["step1"]),
    "unbind_raw": lambda t, q, c, cb, st: readout_unbind(t, q, c, cb),
    "unbind_step": lambda t, q, c, cb, st: readout_unbind(
        t, q, c, cb, st["step1"]),
    "chain_step": lambda t, q, c, cb, st: readout_chain(t, q, c, cb,
                                                        st["step1"]),
}


def predict(scores: dict) -> str:
    return min(scores, key=lambda c: (-scores[c], c))
