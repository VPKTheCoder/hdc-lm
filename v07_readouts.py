"""Frozen directional readout battery (HDC-LM v0.7, Stage 1 analogue).

Zero parameters, no training. Every readout is a pure function of:

  traces     -- frozen per-position block0.trace vectors (prefix span)
  query      -- QueryInfo parsed from the QUERY STRING ONLY
  candidates -- closed candidate strings
  geom       -- frozen geometry (codebook HVs, norm weights, gamma, flags)

Readouts NEVER receive premises, answers, or metadata (this module does
not import v07_data/reason_data; no function takes an item).

Core operation -- edge-path scoring
-----------------------------------
The directional trace bundles ordered edge codes
``e_t = R(p'_t) (*) F(p'_{t-1})``. From frozen per-position traces the
edges are recovered EXACTLY (the recurrence is invertible)::

    e_0 = T_0,   e_t = T_t - gamma * T_{t-1}

A hypothesis string H (e.g. "A links to B.") predicts one edge per
character; each predicted edge is rebuilt from the codebook through the
frozen LayerNorm / position-roll / slot / R/F pipeline at absolute
position t, and matched against recovered edges::

    score(H) = mean_i max_{t in premise span} cos(rec_e_t, key(H_i, t))

Link score ``link(U -> V | carrier)`` = score(U + carrier + V).
Multi-hop = Viterbi max-path over link scores (closed candidate pool).
All cosine structure, no learned weights, no symbolic parsing of the
premise content (only its length in tokens, per the v0.6 prefix
convention -- token counts, never content).

Key modes (ablation of the readout itself):
  dir  R/F-separated keys (the v0.7 algebra; slots iff the model uses them)
  sym  commutative pair keys (negative control: must be ~chance on every
       model, proving the readout is not vacuous)

Query coverage: who_role / what_entity / reach (depths 1-6) / who_rel /
succ ("Who does A link to?") / pred ("Who links to B?") / NL paraphrases.
"""

import re

import torch
import torch.nn.functional as F

import readouts as RO
from directional_binding import (
    filler_view,
    role_view,
    slot_shift,
)

# ---------------------------------------------------------------------------
# query parsing (query string only)
# ---------------------------------------------------------------------------

HOPS_EXT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


class V07Query:
    def __init__(self, kind: str, **kw):
        self.kind = kind
        self.__dict__.update(kw)


def parse_v07(query: str) -> V07Query:
    """Parse v0.7 query strings (superset of readouts.parse_query)."""
    try:
        q = RO.parse_query(query)
        return V07Query(q.kind, **{k: v for k, v in q.__dict__.items()
                                   if k != "kind"})
    except ValueError:
        pass
    s = query.strip()
    m = re.fullmatch(r"Who does ([A-Za-z]) link to\?", s)
    if m:
        return V07Query("succ", entity=m.group(1))
    m = re.fullmatch(r"Who links to ([A-Za-z])\?", s)
    if m:
        return V07Query("pred", entity=m.group(1))
    m = re.fullmatch(r"([A-Za-z]) reaches in (one|two|three|four|five|six) hops", s)
    if m:
        return V07Query("reach", start=m.group(1), depth=HOPS_EXT[m.group(2)])
    m = re.fullmatch(r"Who is connected to ([A-Za-z])\?", s)
    if m:
        return V07Query("nl_succ_conn", entity=m.group(1))
    m = re.fullmatch(r"Who does ([A-Za-z]) connect to\?", s)
    if m:
        return V07Query("nl_succ2", entity=m.group(1))
    m = re.fullmatch(r"Who is linked from ([A-Za-z])\?", s)
    if m:
        return V07Query("nl_pred", entity=m.group(1))
    raise ValueError(f"unparseable v0.7 query: {query!r}")


# ---------------------------------------------------------------------------
# frozen geometry
# ---------------------------------------------------------------------------

def _is_directional(model) -> bool:
    v07 = getattr(model, "v07", None) or getattr(
        getattr(model, "config", {}), "get", lambda *a: None)("v07", None)
    if isinstance(v07, dict):
        return bool(v07.get("directional_binding", False))
    try:
        return bool(model.blocks[0].directional)
    except Exception:
        return False


def _uses_slots(model) -> bool:
    try:
        v07 = model.config.get("v07", {})
        return bool(v07.get("structured_position", False))
    except Exception:
        return False


def build_geom(model, tok) -> dict:
    """Frozen geometry needed for exact-geometry key reconstruction."""
    import math
    d = model.config["dimension"]
    cb = {}
    for ch in tok.itos:
        if len(ch) == 1 and ch != "\n":
            ids = tok.encode(ch)
            if len(ids) == 1:
                with torch.no_grad():
                    cb[ch] = (model.token_hv.weight[ids[0]]
                              * math.sqrt(d)).detach().float()
    blk = model.blocks[0]
    with torch.no_grad():
        gamma = float(blk.gamma.item())
        ln_w = blk.norm1.weight.detach().float().clone()
        ln_b = blk.norm1.bias.detach().float().clone()
    base = {ch: F.layer_norm(v, (d,), ln_w, ln_b) for ch, v in cb.items()}
    return {"codebook": cb, "base": base, "ln_w": ln_w, "ln_b": ln_b,
            "gamma": gamma, "dim": d,
            "directional": _is_directional(model),
            "slotted": _uses_slots(model)}


def _mapped(codebook: dict[str, torch.Tensor], ln_w: torch.Tensor,
            ln_b: torch.Tensor, ch: str, pos: int, slotted: bool,
            dim: int) -> torch.Tensor:
    """Forward-mapped codebook vector at absolute position pos."""
    v = F.layer_norm(codebook[ch], (dim,), ln_w, ln_b)
    v = torch.roll(v, shifts=pos, dims=-1)  # P^pos, base_shift=1
    if slotted:
        s = slot_shift(dim, pos)
        if s:
            v = torch.roll(v, shifts=s, dims=-1)
    return v


def recover_edges(traces: torch.Tensor, gamma: float) -> torch.Tensor:
    """Exact edge recovery: e_0 = T_0, e_t = T_t - gamma*T_{t-1}.

    traces: [T, D] frozen block0.trace (raw, pre-norm).
    """
    out = torch.empty_like(traces)
    out[0] = traces[0]
    if traces.size(0) > 1:
        out[1:] = traces[1:] - gamma * traces[:-1]
    return out


# ---------------------------------------------------------------------------
# hypothesis scoring
# ---------------------------------------------------------------------------

def _mapped_roll(base: torch.Tensor, pos: int, slotted: bool,
                 dim: int) -> torch.Tensor:
    """Forward-mapped base vector at absolute position pos."""
    v = torch.roll(base, shifts=pos, dims=-1)  # P^pos, base_shift=1
    if slotted:
        s = slot_shift(dim, pos)
        if s:
            v = torch.roll(v, shifts=s, dims=-1)
    return v


def mapped_span(geom: dict, chars: set[str],
                span_end: int) -> dict[str, torch.Tensor]:
    """Per-char mapped vectors for every absolute position: ch -> [S, D]."""
    out = {}
    for ch in chars:
        b = geom["base"][ch]
        out[ch] = torch.stack(
            [_mapped_roll(b, t, geom["slotted"], geom["dim"])
             for t in range(span_end)])
    return out


def hypothesis_score(hyp: str, rec_n: torch.Tensor, geom: dict,
                     key_mode: str, span_end: int,
                     amap: dict[str, torch.Tensor] | None = None) -> float:
    """Joint-offset sequence alignment score for a hypothesis string.

    score(H) = max over offsets o of mean over hyp pair-edges
    cos(rec[o+i], key(H_i | H_{i-1}, o+i)).

    Unlike per-edge max-pooling, all edges must align CONSECUTIVELY, so
    a reversed hypothesis ("B links to A") cannot match a forward fact
    pair-by-pair. rec_n: [S, D] L2-normalized recovered edges over the
    premise span. Edge 0 (unary) is excluded: it only exists at t=0.
    key_mode: 'dir' (R/F keys) or 'sym' (commutative pair products).
    """
    chars = list(hyp)
    n = len(chars)
    if span_end < 2 or n < 2 or n > span_end:
        return float("-inf")
    if any(c not in geom["base"] for c in chars):
        return float("-inf")
    if amap is None:
        amap = mapped_span(geom, set(chars), span_end)
    n_off = span_end - n + 1
    if n_off <= 0:
        return float("-inf")
    # cosmat[i, t] = cos(rec[t], key(hyp edge i at abs pos t)), t in [1, S)
    edges = []
    for i in range(1, n):
        edges.append((amap[chars[i]][1:], amap[chars[i - 1]][:-1]))
    mc = torch.stack([e[0] for e in edges])  # [L-1, S-1, D]
    mp = torch.stack([e[1] for e in edges])
    keys = role_view(mc) * filler_view(mp) if key_mode == "dir" else mc * mp
    keys = keys / (keys.norm(dim=-1, keepdim=True) + 1e-8)
    cosmat = (keys * rec_n[1:].unsqueeze(0)).sum(dim=-1)  # [L-1, S-1]
    # offset o places hyp edge i at abs pos o+i <=> col (o+i-1) of cosmat
    oo = torch.arange(n_off).unsqueeze(1) + torch.arange(1, n).unsqueeze(0)
    vals = cosmat.gather(1, (oo - 1).T)  # [L-1, n_off]
    return float(vals.mean(dim=0).max().item())


def link_score(u: str, v: str, carrier: str, rec_n: torch.Tensor,
               geom: dict, key_mode: str, span_end: int,
               amap: dict[str, torch.Tensor] | None = None) -> float:
    """Compatibility of the ordered fact u + carrier + v with the trace."""
    return hypothesis_score(u + carrier + v, rec_n, geom, key_mode,
                            span_end, amap)


# ---------------------------------------------------------------------------
# candidate scorers (each returns {candidate: score})
# ---------------------------------------------------------------------------

IS_THE = " is the "
LINKS = " links to "


# Generic vocabulary knowledge (single-char symbols; NOT item content --
# listed literally so this module never imports a data generator).
SEEN_POOL = ["A", "B", "C", "D", "E", "F", "G", "H"]
UNSEEN_POOL = ["J", "K", "L", "M", "N", "O", "P", "Q"]


def _pool_symbols(start: str, candidates: list[str],
                  wide: bool = False) -> list[str]:
    """Viterbi intermediate pool.

    Base: start + closed candidate symbols (v0.6 chain convention).
    ``wide=True``: additionally every entity symbol from the candidates'
    own alphabet (seen vs unseen detected from the closed set itself),
    so true multi-hop intermediates are always routable while spurious
    links compete fairly. Needed for L5/L11/L12; L4/L6 carry their
    middle entity in the candidate set already.
    """
    pool = [start]
    for c in candidates:
        s = RO.cand_symbol(c)
        if s is not None and s not in pool:
            pool.append(s)
    if wide:
        alpha = UNSEEN_POOL if any(s in UNSEEN_POOL for s in pool) \
            else SEEN_POOL
        for e in alpha:
            if e not in pool:
                pool.append(e)
    return pool


def _viterbi(start: str, depth: int, pool: list[str],
             link: dict[tuple[str, str], float],
             candidates: list[str]) -> dict:
    neg = float("-inf")
    dp = {s: (0.0 if s == start else neg) for s in pool}
    for _ in range(depth):
        nxt = {}
        for v in pool:
            best = neg
            for u in pool:
                if dp[u] != neg and (u, v) in link and link[(u, v)] != neg:
                    val = dp[u] + link[(u, v)]
                    if val > best:
                        best = val
            # allow staying only via explicit self-links (never present):
            nxt[v] = best
        dp = nxt
    out = {}
    for c in candidates:
        s = RO.cand_symbol(c)
        out[c] = dp.get(s, neg) if s is not None else neg
    return out


def score_candidates(traces_prefix: torch.Tensor, query: str,
                     candidates: list[str], geom: dict,
                     key_mode: str = "dir",
                     wide_pool: bool = False) -> dict:
    """Frozen directional candidate scoring. traces_prefix: [P, D]."""
    qi = parse_v07(query) if not hasattr(query, "kind") else query
    if isinstance(qi, RO.QueryInfo):
        kind = qi.kind
        get = lambda k: getattr(qi, k)
    else:
        kind = qi.kind
        get = lambda k: getattr(qi, k)
    span_end = traces_prefix.size(0)
    rec = recover_edges(traces_prefix, geom["gamma"])
    rec_n = F.normalize(rec, p=2, dim=-1, eps=1e-8)
    # characters needed by every hypothesis of this item (precompute once)
    syms = {s for c in candidates
            for s in ([RO.cand_symbol(c)] if RO.cand_symbol(c) else [])}
    carriers: list[str] = [IS_THE, LINKS]
    if kind == "who_rel":
        carriers.append(f" is {get('relation')} ")
    if kind in ("nl_succ_conn", "nl_succ2", "nl_pred"):
        carriers += [" is connected to ", " connects to ",
                     " is linked from "]
    need: set[str] = set(syms)
    if kind in ("who_role", "what_entity"):
        need.add(get("role") if kind == "who_role" else get("entity"))
    if kind in ("reach",):
        need.add(get("start"))
        if wide_pool:
            need.update(SEEN_POOL)
            need.update(UNSEEN_POOL)  # pool alphabet detected later
    if kind in ("who_rel",):
        need.add(get("entity"))
    if kind in ("succ", "nl_succ_conn", "nl_succ2", "pred", "nl_pred"):
        need.add(get("entity"))
    for car in carriers:
        need.update(car)
    need = {c for c in need if c in geom["base"]}
    amap = mapped_span(geom, need, span_end)

    def _link(u: str, v: str, carrier: str) -> float:
        return link_score(u, v, carrier, rec_n, geom, key_mode,
                          span_end, amap)

    def _literal(c: str) -> float:
        # multi-symbol candidates (e.g. ' Aster.'): score the literal
        # string -- premise-absent strings score low naturally.
        try:
            return hypothesis_score(c, rec_n, geom, key_mode, span_end,
                                    amap)
        except Exception:
            return float("-inf")

    out: dict = {}
    if kind == "who_role":
        for c in candidates:
            s = RO.cand_symbol(c)
            out[c] = (_link(s, get("role"), IS_THE)
                      if s is not None else _literal(c))
    elif kind == "what_entity":
        for c in candidates:
            s = RO.cand_symbol(c)
            out[c] = (_link(get("entity"), s, IS_THE)
                      if s is not None else _literal(c))
    elif kind == "reach":
        pool = [s for s in _pool_symbols(get("start"), candidates,
                                         wide=wide_pool)
                if s in geom["base"]]
        link = {(u, v): _link(u, v, LINKS)
                for u in pool for v in pool if u != v}
        vit = _viterbi(get("start"), get("depth"), pool, link, candidates)
        for c in candidates:
            if RO.cand_symbol(c) is None:
                vit[c] = _literal(c)
        return vit
    elif kind == "who_rel":
        carrier = f" is {get('relation')} "
        for c in candidates:
            s = RO.cand_symbol(c)
            out[c] = (_link(get("entity"), s, carrier)
                      if s is not None else _literal(c))
    elif kind in ("succ", "nl_succ_conn", "nl_succ2"):
        fixed = {"succ": LINKS, "nl_succ_conn": " is connected to ",
                 "nl_succ2": " connects to "}[kind]
        cars = [fixed] if kind == "succ" else carriers[-3:]
        for c in candidates:
            s = RO.cand_symbol(c)
            out[c] = (max(_link(get("entity"), s, car) for car in cars)
                      if s is not None else _literal(c))
    elif kind in ("pred", "nl_pred"):
        fixed = {"pred": LINKS, "nl_pred": " is linked from "}[kind]
        cars = [fixed] if kind == "pred" else carriers[-3:]
        for c in candidates:
            s = RO.cand_symbol(c)
            out[c] = (max(_link(s, get("entity"), car) for car in cars)
                      if s is not None else _literal(c))
    else:
        raise ValueError(f"unsupported query kind {kind!r}")
    return out


def predict(scores: dict) -> str:
    return min(scores, key=lambda c: (-scores[c], c))


def margin(scores: dict, answer: str) -> float:
    """answer-score minus best other score (the microscope for L10)."""
    others = [v for k, v in scores.items() if k != answer]
    if not others or answer not in scores:
        return 0.0
    return scores[answer] - max(others)
