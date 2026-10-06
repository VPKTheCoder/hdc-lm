"""Intelligence-diagnostics data suite (HDC-LM v0.3).

Separate from the v0.2 training/evaluation benchmark (synthetic_data.py).
Every item carries latent metadata for evaluation ONLY -- never fed to the
model. The model sees only ``premises + query`` and scores ``candidates``.

Suites (A-G in the v0.3 spec):
  A token_identity      -- same context, different entity (seen + held-out)
  B binding             -- ENTITY + ROLE recovery (entity / role / joint)
  C order               -- minimal pairs differing only in order
  D recency             -- most-recent / oldest / distance-k / repeated entity
  E relation            -- same entities, different relation (above/below/...)
  F compositional       -- two facts combined; intermediate must be recoverable
  G multihop            -- chain depths 1-4 with per-hop intermediate metadata

Item schema:
  {id, suite, premises[list[str]], query, candidates, answer, metadata{...}}
Metadata always includes ``entities``, ``seen`` (all entities familiar),
and suite-specific fields (relations, facts, intermediates, depth, ...).

Determinism: every generator takes ``rng: random.Random``; ``generate_all``
builds its own ``random.Random(seed)``. No global random state is used.
"""

import json
import random
from pathlib import Path

from synthetic_data import ENTITIES, NOVEL_ENTITIES

RELATIONS = ["above", "below", "left of", "right of"]
ROLES = ["guard", "painter", "carver", "weaver"]
HOPS = {1: "one", 2: "two", 3: "three", 4: "four"}


def _cands(answer: str, pool: list[str], k: int = 4) -> list[str]:
    out = {answer}
    for p in pool:
        if len(out) >= k:
            break
        out.add(p)
    return sorted(out)


CARRIERS = ["{e} is here.", "{e} arrived.", "We saw {e}."]


def gen_token_identity(rng: random.Random, n: int) -> list[dict]:
    """A. Same carrier CONTEXT FAMILY, different entity; carriers vary so the
    same entity recurs in different surface contexts (half seen, half novel).
    Query is fixed so probes cannot read the answer from query wording."""
    items = []
    familiar = ENTITIES[:16]
    for i in range(n):
        novel = (i % 2 == 1)
        pool = NOVEL_ENTITIES if novel else familiar
        ent = rng.choice(pool)
        others = [e for e in pool if e != ent]
        distract = rng.choice(others)
        carrier = rng.choice(CARRIERS)
        premises = [carrier.format(e=ent)]
        query = "Who is here?"
        ans = f" {ent}."
        items.append({
            "id": f"tokid-{i}", "suite": "token_identity",
            "premises": premises, "query": query,
            "candidates": _cands(ans, [f" {distract}.", " Aster.", " Brin."],
                                 k=4),
            "answer": ans,
            "metadata": {"entities": [ent], "target": ent,
                         "carrier": carrier,
                         "seen": not novel, "novel_entity": novel},
        })
    return items


def gen_binding(rng: random.Random, n: int) -> list[dict]:
    """B. ENTITY + ROLE pairs. Query one role; probe entity/role/joint."""
    items = []
    ents = ENTITIES[:12]
    for i in range(n):
        novel = (i % 2 == 1)
        pool = list(NOVEL_ENTITIES) + ents[:4] if novel else ents
        e1, e2 = rng.sample(pool, 2)
        r1, r2 = rng.sample(ROLES, 2)
        premises = [f"{e1} is the {r1}.", f"{e2} is the {r2}."]
        query = f"Who is the {r1}?"
        ans = f" {e1}."
        items.append({
            "id": f"bind-{i}", "suite": "binding",
            "premises": premises, "query": query,
            "candidates": _cands(ans, [f" {e2}.", " Aster.", " Brin."], k=4),
            "answer": ans,
            "metadata": {"entities": [e1, e2], "roles": [r1, r2],
                         "target_entity": e1, "target_role": r1,
                         "seen": not novel, "novel_entity": novel},
        })
    return items


def gen_order(rng: random.Random, n: int) -> list[dict]:
    """C. Explicit consecutive minimal pairs differing ONLY in order.

    Pair variant: ``X follows Y.`` vs ``Y follows X.`` (same query).
    Triple variant: ``A then B then C.`` vs ``A then C then B.`` (same query).
    Items of a pair share ``pair_id`` and are consecutive.
    """
    items = []
    ents = ENTITIES[:12]
    pid = 0
    i = 0
    while len(items) < n:
        if (pid % 2) == 0:
            a, b = rng.sample(ents, 2)
            for flip, (x, y) in enumerate([(a, b), (b, a)]):
                premises = [f"{x} follows {y}."]
                query = "Who follows whom?"
                ans = f" {x}."
                items.append({
                    "id": f"order-{i}", "suite": "order",
                    "premises": premises, "query": query,
                    "candidates": _cands(ans, [f" {y}.", " Aster.", " Brin."],
                                         k=4),
                    "answer": ans,
                    "metadata": {"entities": [a, b], "order": [x, y],
                                 "variant": "pair", "seen": True,
                                 "pair_id": f"pair-{pid}", "flip": flip},
                })
                i += 1
        else:
            a, b, c = rng.sample(ents, 3)
            for flip, seq in enumerate([(a, b, c), (a, c, b)]):
                premises = [f"{seq[0]} then {seq[1]} then {seq[2]}."]
                query = "Who is second?"
                ans = f" {seq[1]}."
                others = [f" {e}." for e in (a, b, c) if e != seq[1]]
                items.append({
                    "id": f"order-{i}", "suite": "order",
                    "premises": premises, "query": query,
                    "candidates": _cands(ans, others + [" Aster."], k=4),
                    "answer": ans,
                    "metadata": {"entities": [a, b, c], "order": list(seq),
                                 "variant": "triple", "seen": True,
                                 "pair_id": f"triple-{pid}", "flip": flip},
                })
                i += 1
        pid += 1
    return items[:n]


def gen_recency(rng: random.Random, n: int) -> list[dict]:
    """D. Answer depends on recency / distance / repetition."""
    items = []
    ents = ENTITIES[:16]
    kinds = ["last", "first", "second", "repeated"]
    for i in range(n):
        kind = kinds[i % len(kinds)]
        seq = rng.sample(ents, 4)
        filler = ["came", "waited", "rested", "walked"][i % 4]
        if kind == "repeated":
            # X ... Y ... X : query last-mention vs first-mention disambiguation
            x, y = rng.sample(ents, 2)
            seq = [x, y, x]
            premises = [f"{e} {filler}." for e in seq]
            query = "Who came last?"
            ans = f" {x}."
            meta = {"entities": [x, y], "order": seq, "kind": kind,
                    "distance": 0, "seen": True}
        else:
            premises = [f"{e} {filler}." for e in seq]
            if kind == "last":
                query, ans, dist = "Who came last?", f" {seq[-1]}.", 0
            elif kind == "first":
                query, ans, dist = "Who came first?", f" {seq[0]}.", len(seq) - 1
            else:
                query, ans, dist = "Who came second?", f" {seq[1]}.", len(seq) - 2
            meta = {"entities": list(seq), "order": list(seq), "kind": kind,
                    "distance": dist, "seen": True}
        cands = _cands(ans, [f" {e}." for e in seq if f" {e}." != ans], k=4)
        items.append({"id": f"rec-{i}", "suite": "recency",
                      "premises": premises, "query": query,
                      "candidates": cands, "answer": ans, "metadata": meta})
    return items


def gen_relation(rng: random.Random, n: int) -> list[dict]:
    """E. Explicit consecutive minimal pairs: same entities, different
    relation (``A is above B.`` vs ``A is below B.``). Shared ``pair_id``;
    fixed query so probes cannot read the answer from query wording."""
    items = []
    ents = ENTITIES[:12]
    i, pid = 0, 0
    while len(items) < n:
        a, b = rng.sample(ents, 2)
        r1 = RELATIONS[pid % len(RELATIONS)]
        r2 = RELATIONS[(pid + 1) % len(RELATIONS)]
        for flip, r in enumerate([r1, r2]):
            premises = [f"{a} is {r} {b}."]
            query = f"Where is {a}?"
            ans = f" {r} {b}."
            distract = [f" {rr} {b}." for rr in RELATIONS if rr != r]
            items.append({
                "id": f"rel-{i}", "suite": "relation",
                "premises": premises, "query": query,
                "candidates": _cands(ans, distract, k=4),
                "answer": ans,
                "metadata": {"entities": [a, b], "relation": r,
                             "seen": True, "pair_id": f"relpair-{pid}",
                             "flip": flip},
            })
            i += 1
        pid += 1
    return items[:n]


def gen_compositional(rng: random.Random, n: int) -> list[dict]:
    """F. Two facts must combine; intermediates must stay recoverable."""
    items = []
    ents = ENTITIES[:16]
    for i in range(n):
        novel = (i % 2 == 1)
        pool = list(NOVEL_ENTITIES) + ents[:4] if novel else ents
        a, b, c = rng.sample(pool, 3)
        premises = [f"{a} links to {b}.", f"{b} links to {c}."]
        query = f"{a} reaches in two hops"
        ans = f" {c}."
        items.append({
            "id": f"comp-{i}", "suite": "compositional",
            "premises": premises, "query": query,
            "candidates": _cands(ans, [f" {a}.", f" {b}.", " Aster."], k=4),
            "answer": ans,
            "metadata": {"entities": [a, b, c],
                         "facts": [f"{a} links to {b}.", f"{b} links to {c}."],
                         "intermediates": [b], "final": c, "depth": 2,
                         "seen": not novel, "novel_entity": novel},
        })
    return items


def gen_multihop(rng: random.Random, per_depth: int) -> list[dict]:
    """G. Chains of depth 1-4 with per-hop intermediate metadata."""
    items = []
    ents = ENTITIES[:20]
    for depth in (1, 2, 3, 4):
        for j in range(per_depth):
            novel = (j % 2 == 1)
            pool = list(NOVEL_ENTITIES) + ents[:6] if novel else ents
            chain = rng.sample(pool, depth + 1)
            premises = [f"{chain[i]} links to {chain[i + 1]}."
                        for i in range(depth)]
            query = f"{chain[0]} reaches in {HOPS[depth]} hops"
            ans = f" {chain[depth]}."
            distract = [f" {e}." for e in chain[:-1]] + [" Aster.", " Brin."]
            items.append({
                "id": f"hop{depth}-{j}", "suite": "multihop",
                "premises": premises, "query": query,
                "candidates": _cands(ans, distract, k=5),
                "answer": ans,
                "metadata": {"entities": list(chain), "facts": list(premises),
                             "intermediates": list(chain[1:-1]),
                             "hop1": chain[1] if depth >= 1 else None,
                             "final": chain[depth], "depth": depth,
                             "seen": not novel, "novel_entity": novel},
            })
    return items


SUITE_GENERATORS = ("token_identity", "binding", "order", "recency",
                    "relation", "compositional", "multihop")


def generate_all(seed: int = 42, sizes: dict | None = None) -> list[dict]:
    """Generate the full diagnostic suite. Returns a list of items."""
    sizes = sizes or {}
    rng = random.Random(seed)
    items: list[dict] = []
    items += gen_token_identity(rng, sizes.get("token_identity", 40))
    items += gen_binding(rng, sizes.get("binding", 40))
    items += gen_order(rng, sizes.get("order", 40))
    items += gen_recency(rng, sizes.get("recency", 48))
    items += gen_relation(rng, sizes.get("relation", 32))
    items += gen_compositional(rng, sizes.get("compositional", 32))
    items += gen_multihop(rng, sizes.get("multihop_per_depth", 12))
    return items


def save_suite(items: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(items, indent=1), encoding="utf-8")


def load_suite(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results/diagnostics/diagnostic_suite.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    items = generate_all(args.seed)
    save_suite(items, args.out)
    print(f"wrote {len(items)} diagnostic items to {args.out}")
