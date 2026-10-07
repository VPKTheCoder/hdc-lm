"""Compositional reasoning benchmark (HDC-LM v0.6, Stage 1).

Controlled symbolic suite with explicit latent structure. Tests whether the
FROZEN HDC representation supports structure -- not memorized strings.

Levels
------
L1 retrieval      "A is the X." / "Who is the X?"            -> entity
L2 binding        "A is the X." / "What is A?"               -> role
L3 swap           2 facts, query one role (assignment test)  -> entity
L4 two-hop        A->B, B->C / "A reaches in two hops"       -> entity
L5 three-hop      A->B->C->D / "A reaches in three hops"    -> entity
L6 distractors    two-hop + k unrelated facts (k=0,2,4,8)
L7 contrast       same entities, different relation words    -> entity
L8 reassign       same role vocabulary, fresh entities       -> entity
L9 generalization disjoint entity (and role) vocabularies    -> entity

Splits: every level renders in a SEEN symbol pool (entities A-H, roles
X/U/V/W/Y/Z) and an UNSEEN pool (entities J-T subset, roles P/Q/R subset).
Unseen items use symbols the fixed_099 checkpoints never saw bound in any
diagnostic (training text exposure cannot be audited char-by-char, so the
claim is structural: the readout must work for arbitrary symbols, and
seen-vs-unseen parity is the evidence).

Item schema mirrors diagnostics_data.py so reason_eval.build_prompt /
score_candidates apply unchanged:
  {id, level, premises[list], query, candidates, answer, split, metadata}

Determinism: explicit random.Random seeds only; no global state.
Oracle hygiene: the ANSWER is an entity/role symbol; premises+query fully
determine it. Readouts receive (trace, query_info, candidates, codebook) --
never premises/answer/metadata (enforced by tests).
"""

import random

# Symbol pools -- every symbol is a single token in data/synthetic/tokenizer.json.
SEEN_ENTITIES = ["A", "B", "C", "D", "E", "F", "G", "H"]
SEEN_ROLES = ["X", "Y", "Z", "W", "V", "U"]
UNSEEN_ENTITIES = ["J", "K", "L", "M", "N", "O", "P", "Q"]
UNSEEN_ROLES = ["R", "S", "T"]

EXTRA_DISTRACTOR = "Aster"  # premise-absent candidate (v0.5 convention)

LEVELS = ("L1_retrieval", "L2_binding", "L3_swap", "L4_two_hop",
          "L5_three_hop", "L6_distractors", "L7_contrast", "L8_reassign",
          "L9_generalization")

HOPS = {1: "one", 2: "two", 3: "three"}


def _pools(split: str):
    if split == "seen":
        return SEEN_ENTITIES, SEEN_ROLES
    if split == "unseen":
        return UNSEEN_ENTITIES, UNSEEN_ROLES
    raise ValueError(f"unknown split {split!r}")


def _cand_entity(ans_ent: str, others: list[str], k: int = 4) -> list[str]:
    out = {f" {ans_ent}."}
    for o in others:
        if len(out) >= k:
            break
        out.add(f" {o}.")
    out.add(f" {EXTRA_DISTRACTOR}.")
    return sorted(out)[:k]


def gen_L1(rng: random.Random, n: int, split: str) -> list[dict]:
    """Single fact retrieval: entity by role."""
    ents, roles = _pools(split)
    items = []
    for i in range(n):
        e = rng.choice(ents)
        r = rng.choice(roles)
        others = [x for x in ents if x != e]
        d = rng.sample(others, 2)
        items.append({
            "id": f"L1-{split}-{i}", "level": "L1_retrieval",
            "premises": [f"{e} is the {r}."], "query": f"Who is the {r}?",
            "candidates": _cand_entity(e, d), "answer": f" {e}.",
            "split": split,
            "metadata": {"entity": e, "role": r, "query_role": r},
        })
    return items


def gen_L2(rng: random.Random, n: int, split: str) -> list[dict]:
    """Single fact binding: role by entity."""
    ents, roles = _pools(split)
    items = []
    for i in range(n):
        e = rng.choice(ents)
        r = rng.choice(roles)
        others = [x for x in roles if x != r]
        d = rng.sample(others, 2)
        cands = sorted({f" {r}."} | {f" {x}." for x in d} |
                       {f" {EXTRA_DISTRACTOR}."})[:4]
        items.append({
            "id": f"L2-{split}-{i}", "level": "L2_binding",
            "premises": [f"{e} is the {r}."], "query": f"What is {e}?",
            "candidates": cands, "answer": f" {r}.",
            "split": split,
            "metadata": {"entity": e, "role": r, "query_entity": e},
        })
    return items


def gen_L3(rng: random.Random, n: int, split: str) -> list[dict]:
    """Relation swap: two facts, queried role determines the answer."""
    ents, roles = _pools(split)
    items = []
    for i in range(n):
        e1, e2 = rng.sample(ents, 2)
        r1, r2 = rng.sample(roles, 2)
        if rng.random() < 0.5:
            premises = [f"{e1} is the {r1}.", f"{e2} is the {r2}."]
            ans = e1
        else:  # swapped assignment, same symbols
            premises = [f"{e1} is the {r2}.", f"{e2} is the {r1}."]
            ans = e2
        items.append({
            "id": f"L3-{split}-{i}", "level": "L3_swap",
            "premises": premises, "query": f"Who is the {r1}?",
            "candidates": _cand_entity(ans, [e1, e2]), "answer": f" {ans}.",
            "split": split,
            "metadata": {"entities": [e1, e2], "roles": [r1, r2],
                         "query_role": r1},
        })
    return items


def _chain_query(start: str, depth: int) -> str:
    return f"{start} reaches in {HOPS[depth]} hops"


def gen_chain(rng: random.Random, n: int, split: str, depth: int,
              level: str) -> list[dict]:
    """Hop chains of fixed depth over the split vocabulary."""
    ents, _ = _pools(split)
    items = []
    for i in range(n):
        chain = rng.sample(ents, depth + 1)
        premises = [f"{chain[j]} links to {chain[j + 1]}."
                    for j in range(depth)]
        ans = chain[depth]
        cands = _cand_entity(ans, [c for c in chain[:-1]])
        items.append({
            "id": f"{level}-{split}-{i}", "level": level,
            "premises": premises, "query": _chain_query(chain[0], depth),
            "candidates": cands, "answer": f" {ans}.",
            "split": split,
            "metadata": {"chain": list(chain), "depth": depth,
                         "start": chain[0], "final": ans,
                         "intermediates": chain[1:-1]},
        })
    return items


def gen_L6(rng: random.Random, n_per_k: int, split: str,
           ks=(0, 2, 4, 8)) -> list[dict]:
    """Two-hop chain plus k unrelated distractor facts."""
    ents, roles = _pools(split)
    items = []
    for k in ks:
        for i in range(n_per_k):
            chain = rng.sample(ents, 3)
            premises = [f"{chain[0]} links to {chain[1]}.",
                        f"{chain[1]} links to {chain[2]}."]
            used = set(chain)
            added = 0
            while added < k:
                # distractor entities must avoid the chain (stay unrelated);
                # reuse across distractors is allowed (pools are small).
                e = rng.choice([x for x in ents if x not in chain])
                r = rng.choice(roles)
                premises.append(f"{e} is the {r}.")
                used.add(e)
                added += 1
            # shuffle distractor positions deterministically (chain order kept
            # among themselves only if k == 0; else interleave)
            if k > 0:
                tail = premises[2:]
                rng.shuffle(tail)
                # keep first chain fact first half the time (recency control)
                premises = premises[:2] + tail
            ans = chain[2]
            items.append({
                "id": f"L6-{split}-k{k}-{i}", "level": "L6_distractors",
                "premises": premises, "query": _chain_query(chain[0], 2),
                "candidates": _cand_entity(ans, chain[:2]),
                "answer": f" {ans}.", "split": split,
                "metadata": {"chain": list(chain), "depth": 2,
                             "n_distractors": k, "start": chain[0],
                             "final": ans},
            })
    return items


def gen_L7(rng: random.Random, n: int, split: str) -> list[dict]:
    """Contrasting relation words, same entities (above/below: same length)."""
    ents, _ = _pools(split)
    items = []
    for i in range(n):
        a, b, c = rng.sample(ents, 3)
        if rng.random() < 0.5:
            premises = [f"{a} is above {b}.", f"{a} is below {c}."]
            query, ans = f"Who is below {a}?", c
        else:
            premises = [f"{a} is below {b}.", f"{a} is above {c}."]
            query, ans = f"Who is above {a}?", c
        items.append({
            "id": f"L7-{split}-{i}", "level": "L7_contrast",
            "premises": premises, "query": query,
            "candidates": _cand_entity(ans, [a, b]), "answer": f" {ans}.",
            "split": split,
            "metadata": {"entities": [a, b, c]},
        })
    return items


def gen_L8(rng: random.Random, n: int) -> list[dict]:
    """Variable reassignment: seen roles, unseen entities (mixed split)."""
    items = []
    for i in range(n):
        e1, e2 = rng.sample(UNSEEN_ENTITIES, 2)
        r1, r2 = rng.sample(SEEN_ROLES, 2)
        premises = [f"{e1} is the {r1}.", f"{e2} is the {r2}."]
        if rng.random() < 0.5:  # swap half the items
            premises = [f"{e1} is the {r2}.", f"{e2} is the {r1}."]
            ans = e2
        else:
            ans = e1
        items.append({
            "id": f"L8-mixed-{i}", "level": "L8_reassign",
            "premises": premises, "query": f"Who is the {r1}?",
            "candidates": _cand_entity(ans, [e1, e2]), "answer": f" {ans}.",
            "split": "mixed",
            "metadata": {"entities": [e1, e2], "roles": [r1, r2],
                         "query_role": r1},
        })
    return items


def gen_L9(rng: random.Random, n: int) -> list[dict]:
    """Symbol generalization: fully unseen entities AND unseen roles."""
    items = []
    for i in range(n):
        e1, e2 = rng.sample(UNSEEN_ENTITIES, 2)
        r1, r2 = rng.sample(UNSEEN_ROLES, 2)
        premises = [f"{e1} is the {r1}.", f"{e2} is the {r2}."]
        if rng.random() < 0.5:
            premises = [f"{e1} is the {r2}.", f"{e2} is the {r1}."]
            ans = e2
        else:
            ans = e1
        items.append({
            "id": f"L9-unseen-{i}", "level": "L9_generalization",
            "premises": premises, "query": f"Who is the {r1}?",
            "candidates": _cand_entity(ans, [e1, e2]), "answer": f" {ans}.",
            "split": "unseen",
            "metadata": {"entities": [e1, e2], "roles": [r1, r2],
                         "query_role": r1},
        })
    return items


def generate_all(seed: int = 7, n_per_cell: int = 48,
                 n_L6_per_k: int = 24) -> list[dict]:
    """Full benchmark. Returns items across levels x splits."""
    rng = random.Random(seed)
    items: list[dict] = []
    for split in ("seen", "unseen"):
        items += gen_L1(rng, n_per_cell, split)
        items += gen_L2(rng, n_per_cell, split)
        items += gen_L3(rng, n_per_cell, split)
        items += gen_chain(rng, n_per_cell, split, 2, "L4_two_hop")
        items += gen_chain(rng, n_per_cell, split, 3, "L5_three_hop")
        items += gen_L6(rng, n_L6_per_k, split)
        items += gen_L7(rng, n_per_cell, split)
    items += gen_L8(rng, n_per_cell)
    items += gen_L9(rng, n_per_cell)
    return items
