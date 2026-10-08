"""Extended reasoning benchmark for HDC-LM v0.7 (additive; reason_data.py untouched).

Reuses v0.6 levels L1-L9 (imported from reason_data) and adds the levels
required by the v0.7 brief:

L10 direction      single-link reversal pairs. Item family A states
                   "A links to B." and asks both the successor query
                   ("Who does A link to?" -> B) and the predecessor
                   query ("Who links to B?" -> A); family B states the
                   reversed premise "B links to A." with mirrored
                   queries. A representation that only records
                   co-occurrence cannot keep the two families apart
                   (identical pair multisets); the decisive metric is
                   the MARGIN between forward and reversed hypotheses.
L11 recombination  train-on-parts, test-on-composition: premises state
                   A->B, C->D, B->E, D->F; queries ask the unstated
                   two-hop compositions A=>E and C=>F.
L12 extrapolation  chains of depth 4-6 (L4/L5 cover 2-3). Tests whether
                   the composition mechanism extends beyond the depths
                   exercised anywhere else.
NL transfer        small controlled natural-language paraphrases of the
                   single-link task (only meaningful if the symbolic
                   levels show real generalization; see §29 of the brief).

Item schema carries BOTH conventions so old and new runners work:
  reason_data-style: id, level, premises, query, candidates, answer,
                     split, metadata
  reason_eval-style: task, depth, seen  (for head-NLL scoring)

Determinism: explicit random.Random seeds only; no global state.
"""

import random

import reason_data as RD

# ---------------------------------------------------------------------------
# query templates for the new levels
# ---------------------------------------------------------------------------

HOPS_EXT = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def succ_query(a: str) -> str:
    """Successor query: who does A link to?"""
    return f"Who does {a} link to?"


def pred_query(b: str) -> str:
    """Predecessor query: who links to B?"""
    return f"Who links to {b}?"


def _pools(split: str):
    return RD._pools(split)


def _cand4(ans: str, others: list[str]) -> list[str]:
    """Closed candidate set that ALWAYS contains the answer.

    (RD._cand_entity can drop the answer via sorted(out)[:4] when more
    than 3 distractors are passed -- e.g. v0.6 L5 chains. v0.7 levels
    guarantee answer inclusion: ans + first two distinct others +
    the premise-absent ' Aster.' control.)
    """
    out = [f" {ans}."]
    for o in others:
        if o != ans and f" {o}." not in out and len(out) < 3:
            out.append(f" {o}.")
    out.append(f" {RD.EXTRA_DISTRACTOR}.")
    return sorted(out)


# ---------------------------------------------------------------------------
# L10 -- direction reversal
# ---------------------------------------------------------------------------

def gen_L10(rng: random.Random, n: int, split: str) -> list[dict]:
    """Single-link reversal pairs (succ + pred queries, both orientations).

    Each sample draws an ordered pair (A, B) and a distractor D, then
    emits 4 items: the forward premise with succ/pred queries, and the
    reversed premise with mirrored queries.
    """
    ents, _ = _pools(split)
    items = []
    for i in range(n):
        a, b, d = rng.sample(ents, 3)
        fwd = [f"{a} links to {b}."]
        rev = [f"{b} links to {a}."]
        fam = [
            (fwd, succ_query(a), b, [a, d]),
            (fwd, pred_query(b), a, [b, d]),
            (rev, succ_query(b), a, [b, d]),
            (rev, pred_query(a), b, [a, d]),
        ]
        for j, (prem, q, ans, others) in enumerate(fam):
            items.append({
                "id": f"L10-{split}-{i}-{j}", "level": "L10_direction",
                "premises": list(prem), "query": q,
                "candidates": _cand4(ans, others),
                "answer": f" {ans}.", "split": split,
                "metadata": {"entities": [a, b], "distractor": d,
                             "orientation": "fwd" if prem == fwd else "rev",
                             "query_kind": "succ" if j % 2 == 0 else "pred"},
                "task": "direction", "depth": 1,
                "seen": split == "seen",
            })
    return items


# ---------------------------------------------------------------------------
# L11 -- compositional recombination
# ---------------------------------------------------------------------------

def gen_L11(rng: random.Random, n: int, split: str) -> list[dict]:
    """Two independent links plus their successors; query unstated 2-hops."""
    ents, _ = _pools(split)
    items = []
    for i in range(n):
        a, b, c, d, e, f = rng.sample(ents, 6)
        premises = [f"{a} links to {b}.", f"{c} links to {d}.",
                    f"{b} links to {e}.", f"{d} links to {f}."]
        if rng.random() < 0.5:
            rng.shuffle(premises)
        for j, (start, ans) in enumerate(((a, e), (c, f))):
            cands = _cand4(ans, [start, b, d])
            items.append({
                "id": f"L11-{split}-{i}-{j}", "level": "L11_recombination",
                "premises": list(premises),
                "query": f"{start} reaches in two hops",
                "candidates": cands, "answer": f" {ans}.",
                "split": split,
                "metadata": {"links": [(a, b), (c, d), (b, e), (d, f)],
                             "start": start, "final": ans},
                "task": "recombination", "depth": 2,
                "seen": split == "seen",
            })
    return items


# ---------------------------------------------------------------------------
# L12 -- length extrapolation (depths 4-6)
# ---------------------------------------------------------------------------

def gen_L12(rng: random.Random, n: int, split: str,
            depths=(4, 5, 6)) -> list[dict]:
    """Hop chains deeper than L4/L5 (which cover depths 2-3)."""
    ents, _ = _pools(split)
    items = []
    for depth in depths:
        for i in range(n):
            chain = rng.sample(ents, depth + 1)
            premises = [f"{chain[j]} links to {chain[j + 1]}."
                        for j in range(depth)]
            ans = chain[depth]
            items.append({
                "id": f"L12-{split}-d{depth}-{i}",
                "level": "L12_extrapolation",
                "premises": premises,
                "query": f"{chain[0]} reaches in {HOPS_EXT[depth]} hops",
                # hardest distractors: chain start + nearest link
                "candidates": _cand4(ans, [chain[0], chain[depth - 1]]),
                "answer": f" {ans}.", "split": split,
                "metadata": {"chain": list(chain), "depth": depth,
                             "start": chain[0], "final": ans,
                             "intermediates": chain[1:-1]},
                "task": "extrapolation", "depth": depth,
                "seen": split == "seen",
            })
    return items


# ---------------------------------------------------------------------------
# NL transfer -- controlled paraphrases (small; §29)
# ---------------------------------------------------------------------------

NL_TEMPLATES = [
    "{a} is connected to {b}.",
    "{a} connects to {b}.",
    "{b} is linked from {a}.",
]
NL_QUERIES = [
    "Who is connected to {a}?",
    "Who does {a} connect to?",
    "Who is linked from {b}?",
]


def gen_NL(rng: random.Random, n: int, split: str) -> list[dict]:
    """Single-link paraphrases: same structure, varied surface forms."""
    ents, _ = _pools(split)
    items = []
    for i in range(n):
        a, b = rng.sample(ents, 2)
        others = [x for x in ents if x not in (a, b)]
        d = rng.sample(others, 2)
        t = rng.randrange(len(NL_TEMPLATES))
        prem = NL_TEMPLATES[t].format(a=a, b=b)
        # query matches the template orientation
        if t == 2:
            q, ans = NL_QUERIES[2].format(b=b), a
        elif t == 1:
            q, ans = NL_QUERIES[1].format(a=a), b
        else:
            q, ans = NL_QUERIES[0].format(a=a), b
        items.append({
            "id": f"NL-{split}-{i}", "level": "NL_transfer",
            "premises": [prem], "query": q,
            "candidates": _cand4(ans, d),
            "answer": f" {ans}.", "split": split,
            "metadata": {"entities": [a, b], "template": t},
            "task": "nl_transfer", "depth": 1,
            "seen": split == "seen",
        })
    return items


# ---------------------------------------------------------------------------
# full extended benchmark
# ---------------------------------------------------------------------------

NEW_LEVELS = ("L10_direction", "L11_recombination", "L12_extrapolation",
              "NL_transfer")


def generate_v07(seed: int = 7, n_per_cell: int = 48, n_L6_per_k: int = 24,
                 n_L12: int = 24, n_NL: int = 24,
                 include_base: bool = True) -> list[dict]:
    """v0.6 benchmark (seed 7, identical items) + new v0.7 levels."""
    rng = random.Random(seed)
    items: list[dict] = []
    if include_base:
        items += RD.generate_all(seed=seed, n_per_cell=n_per_cell,
                                 n_L6_per_k=n_L6_per_k)
        # backfill reason_eval-style keys on the v0.6 items
        _depth_of = {"L1_retrieval": 1, "L2_binding": 1, "L3_swap": 1,
                     "L4_two_hop": 2, "L5_three_hop": 3,
                     "L6_distractors": 2, "L7_contrast": 1,
                     "L8_reassign": 1, "L9_generalization": 1}
        for it in items:
            it.setdefault("task", it["level"])
            it.setdefault("depth", _depth_of.get(it["level"], 1))
            it.setdefault("seen", it.get("split") == "seen")
    for split in ("seen", "unseen"):
        items += gen_L10(rng, n_per_cell, split)
        items += gen_L11(rng, n_per_cell, split)
        items += gen_L12(rng, n_L12, split)
        items += gen_NL(rng, n_NL, split)
    return items
