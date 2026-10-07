"""Controlled binding-interference diagnostic dataset (HDC-LM v0.5, Stage 1).

Diagnostic-only: no model code is touched. Every item has known latent
ground truth (entity/role pairs and their assignment), so retrieval of a
bound constituent from a bundle is exactly measurable.

Design
------
* Abstract symbolic entities/roles are SINGLE characters present in the
  synthetic char tokenizer (vocab 55), so each symbol is exactly one
  token hypervector -- no pooling, no multi-token confound.
* ``bind(E, R)`` in the diagnostic suite means elementwise multiplication
  of the two content hypervectors -- the same primitive the model uses
  for its own step binding (``hdc.bind``). This is a measurement
  construction, NOT a claim that the model binds roles to fillers
  (it does not: ``bound_hv = roll(norm1(x_t)) * step_code`` combines
  content + position + a fixed layer code; see the v0.5 report).
* Bundle sizes span the plausible capacity range for D=128:
  [1, 2, 4, 8, 16, 32].
* Temporal gaps mirror the v0.4 distance sweep in characters:
  repeats of a 13-char filler -> [0, 13, 26, 52, 78].
* All sampling uses an explicit ``random.Random`` seed. No global state.

Item schemas
------------
* ``Pair``: (entity, role) tuple, e.g. ("A", "X").
* ``bundle_trial``: {"id", "target": Pair, "members": [Pair...],
  "distractors": [Pair...], "distractor_kind": str, "seed": int}
* ``swap_pair``: {"id", "config_a": [Pair, Pair], "config_b": [Pair, Pair]}
  where config_b is the cross-binding of config_a
  (A-X,B-Y vs A-Y,B-X).
* ``prompt_item``: {"id", "premises", "query", "candidates", "answer",
  "metadata"} mirroring the diagnostics_data.py schema so the existing
  ``reason_eval.build_prompt`` / ``score_candidates`` machinery applies.
"""

import itertools
import random

# Single-char symbols, all present (non-UNK) in data/synthetic/tokenizer.json.
ENTITIES = ["A", "B", "C", "D", "E", "F", "G", "H"]
ROLES = ["X", "Y", "Z", "W", "V", "U"]

#: Bundle sizes for the capacity curve (must stay sorted ascending).
BUNDLE_SIZES = [1, 2, 4, 8, 16, 32]

#: Filler sentence used for temporal-gap control (13 chars, neutral words
#: disjoint from the diagnostic symbols; same string as v0.4 run_v04.FILLER).
FILLER = "Dome waited. "
GAP_CHARS = [0, 13, 26, 52, 78]

#: Distractor conditions for the interference experiment (§14 of the brief).
DISTRACTOR_KINDS = ("random", "entity_conflict", "relation_conflict", "cross")


def all_pairs(entities=None, roles=None) -> list[tuple[str, str]]:
    """Full entity x role product space (the retrieval candidate pool)."""
    entities = entities or ENTITIES
    roles = roles or ROLES
    return [(e, r) for e in entities for r in roles]


def pair_label(pair: tuple[str, str]) -> str:
    return f"{pair[0]}-{pair[1]}"


def cross_binding(config: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Swap the role assignment: [A-X, B-Y] -> [A-Y, B-X]."""
    (e1, r1), (e2, r2) = config[0], config[1]
    return [(e1, r2), (e2, r1)]


def gen_swap_configs(rng: random.Random, n: int,
                     entities=None, roles=None) -> list[dict]:
    """Paired two-pair configs differing ONLY in role assignment.

    Returns dicts {"id", "config_a", "config_b"} with config_b the
    cross-binding of config_a. Entities/roles are all distinct so the
    swap is a pure relational reassignment.
    """
    entities = entities or ENTITIES
    roles = roles or ROLES
    out = []
    for i in range(n):
        e1, e2 = rng.sample(entities, 2)
        r1, r2 = rng.sample(roles, 2)
        config_a = [(e1, r1), (e2, r2)]
        out.append({"id": f"swap-{i}", "config_a": config_a,
                    "config_b": cross_binding(config_a)})
    return out


def _distractors_for(target: tuple[str, str], members: list[tuple[str, str]],
                     kind: str, rng: random.Random,
                     pool: list[tuple[str, str]], k: int) -> list[tuple[str, str]]:
    """Build distractor pairs of a given interference kind for ``target``."""
    e, r = target
    member_set = set(members) | {target}
    if kind == "random":
        cands = [p for p in pool if p not in member_set]
    elif kind == "entity_conflict":
        # Same entity, different role: A-Y distracts A-X.
        cands = [p for p in pool if p[0] == e and p[1] != r and p not in member_set]
        rest = [p for p in pool if p not in member_set and p not in cands]
        cands = cands + rest
    elif kind == "relation_conflict":
        # Same role, different entity: B-X distracts A-X.
        cands = [p for p in pool if p[1] == r and p[0] != e and p not in member_set]
        rest = [p for p in pool if p not in member_set and p not in cands]
        cands = cands + rest
    elif kind == "cross":
        # The cross-bound partner: for target A-X in {A-X, B-Y}, use A-Y, B-X.
        cands = [p for p in pool
                 if (p[0] == e or p[1] == r) and p != target and p not in member_set]
        rest = [p for p in pool if p not in member_set and p not in cands]
        cands = cands + rest
    else:
        raise ValueError(f"unknown distractor kind {kind!r}")
    return cands[:k]


def gen_bundle_trials(rng: random.Random, n_per_size: int,
                      bundle_sizes=None, distractor_kinds=None,
                      entities=None, roles=None,
                      n_distractors: int = 8) -> list[dict]:
    """Bundling-capacity trials with known ground truth.

    Each trial: pick ``size`` member pairs (target = members[0]), then
    attach ``n_distractors`` distractor pairs of the requested kind.
    Retrieval = identify ``target`` (or each member) from the bundle
    against target + distractors.
    """
    bundle_sizes = bundle_sizes or BUNDLE_SIZES
    distractor_kinds = distractor_kinds or DISTRACTOR_KINDS
    pool = all_pairs(entities, roles)
    trials = []
    tid = 0
    for size in bundle_sizes:
        for kind in distractor_kinds:
            for _ in range(n_per_size):
                members = rng.sample(pool, size)
                target = members[0]
                distract = _distractors_for(target, members, kind, rng,
                                            pool, n_distractors)
                trials.append({
                    "id": f"bundle-s{size}-{kind}-{tid}",
                    "bundle_size": size,
                    "distractor_kind": kind,
                    "target": target,
                    "members": members,
                    "distractors": distract,
                    "seed": tid,
                })
                tid += 1
    return trials


def pair_sentence(pair: tuple[str, str]) -> str:
    """Surface form of one entity-role fact (char-tokenizer safe)."""
    e, r = pair
    return f"{e} is the {r}."


def bundle_prompt(members: list[tuple[str, str]], query_role: str | None = None) -> dict:
    """Prompt-level rendering of a bundle: premises + role query.

    Query asks for the entity bound to ``query_role`` (defaults to the
    target = members[0]'s role). Candidates are the member entities so
    the answer is determined by the relational assignment.
    """
    premises = [pair_sentence(p) for p in members]
    q_role = query_role or members[0][1]
    query = f"Who is the {q_role}?"
    member_ents = sorted({e for e, _ in members})
    answer = f" {members[0][0]}."
    candidates = sorted({f" {e}." for e in member_ents} | {" Aster."})
    return {
        "id": "bundle-prompt",
        "premises": premises,
        "query": query,
        "candidates": candidates,
        "answer": answer,
        "metadata": {"members": [list(p) for p in members],
                     "query_role": q_role},
    }


def swap_prompt_items(swap: dict) -> tuple[dict, dict]:
    """Render a swap config pair as two prompt items sharing query/candidates.

    Both items query the same role; the correct entity differs ONLY by
    the relational assignment -- the critical cross-binding test.
    """
    cfg_a, cfg_b = swap["config_a"], swap["config_b"]
    q_role = cfg_a[0][1]
    ents = sorted({e for e, _ in cfg_a})
    candidates = sorted({f" {e}." for e in ents} | {" Aster."})

    def render(cfg, tag):
        # Answer: entity paired with q_role in THIS config.
        ans_ent = next(e for e, r in cfg if r == q_role)
        return {
            "id": f"{swap['id']}-{tag}",
            "premises": [pair_sentence(p) for p in cfg],
            "query": f"Who is the {q_role}?",
            "candidates": candidates,
            "answer": f" {ans_ent}.",
            "metadata": {"config": [list(p) for p in cfg],
                         "query_role": q_role,
                         "swap_id": swap["id"], "side": tag},
        }

    return render(cfg_a, "a"), render(cfg_b, "b")


def gap_prompt(flipped: bool, gap_repeats: int, seed: int = 11) -> tuple[dict, dict]:
    """Order/relation-style flip pair with a filler gap (distance control).

    Uses fixed symbols (A/B/X/Y) so length is identical across gaps; only
    the relational assignment flips. Mirrors run_v04.gap_items but with
    entity-role facts instead of order facts.
    """
    filler = FILLER * gap_repeats
    query = f"{filler}Who is the X?" if filler else "Who is the X?"
    base = {"query": query,
            "candidates": [" A.", " B.", " Aster.", " Brin."]}
    item_a = dict(base, id=f"gap-{gap_repeats}-a",
                  premises=["A is the X.", "B is the Y."],
                  answer=" A.",
                  metadata={"gap_chars": len(filler), "flip": 0})
    item_b = dict(base, id=f"gap-{gap_repeats}-b",
                  premises=["A is the Y.", "B is the X."],
                  answer=" B.",
                  metadata={"gap_chars": len(filler), "flip": 1})
    _ = (flipped, seed)  # signature parity with v0.4 helper; deterministic by construction
    return item_a, item_b


def deterministic_rng(seed: int) -> random.Random:
    return random.Random(seed)
