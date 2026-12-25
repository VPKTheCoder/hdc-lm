"""Structural diet for HDC-LM v0.9 (additive; v08 machinery reused).

Micro-item kinds (all with FRESH names per draw -- memorization-proof;
distinct initials per item -- heuristic-proof, v0.8 lesson):
  ext   "X links to Y."                        -> Y[0]  (present filler)
  ret   "X links to Y. ... X links to"         -> Y[0]  (in-context retrieval)
  inv   "X links to Y. Y is linked from"       -> X[0]  (predecessor retrieval)
  isthe "Xj is the Rq. Who is the Rq?"         -> Xj[0] (role->entity)
  comp  "X links to Y. Z links to X. Z links to" -> Y[0] (2-hop; hop1=X[0])
  comp3 "W links to X. X links to Y. Z links to W. Z links to" -> Y[0]
        (3-hop; hop1=W[0], hop2=X[0])

Position jitter (0-2 prepended disconnected fresh sentences) + mixed
name lengths (2-4 chars) + mixed carriers force invariance. 1-char
names are EXCLUDED from training (benchmark symbol space).

Each item carries per-hop labels for intermediate supervision:
  labels = [hop1_char, hop2_char, ...] (final answer last).
"""

import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_v08 import fresh_names  # noqa: E402 (validated v0.8 machinery)
import v08_data as VD  # noqa: E402


def fresh_roles(rng: random.Random, n: int) -> list[str]:
    """Fresh lowercase role words (never benchmark roles)."""
    import string
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(string.ascii_lowercase)
                        for _ in range(3)))
    return list(out)


def _distinct(rng: random.Random, n: int, kind: str = "name") -> list[str]:
    """n fresh strings with pairwise-distinct initials."""
    got, seen = [], set()
    while len(got) < n:
        w = (fresh_names(rng, 1)[0] if kind == "name"
             else fresh_roles(rng, 1)[0])
        if w[0] not in seen and w not in got:
            seen.add(w[0])
            got.append(w)
    return got


def gen_items(rng: random.Random, n: int) -> list[dict]:
    """Mixed-kind micro-items (see module docstring)."""
    pairs = []
    for i in range(n):
        t = rng.choice(["links", "connected"])
        mode = i % 6
        # core names first so jitter can avoid their initials.
        if mode in (0, 1, 2):
            core = _distinct(rng, 2)
        elif mode == 3:
            ent = _distinct(rng, 1)[0]
            rol = fresh_roles(rng, 1)[0]
            while rol[0] == ent[0]:
                rol = fresh_roles(rng, 1)[0]
            core = [ent, rol]
        elif mode == 4:
            core = _distinct(rng, 3)
        else:
            core = _distinct(rng, 4)
        used = {w[0] for w in core}
        pre, extra = "", []
        for _ in range(rng.randint(0, 2)):
            u = _distinct(rng, 2)
            if u[0][0] in used or u[1][0] in used:
                continue  # keep every initial in the prompt unique
            used.update((u[0][0], u[1][0]))
            extra += u
            pre += VD.render_sentence(u[0], u[1], t) + " "
        if mode == 0:
            x, y = core[0], core[1]
            pairs.append({"kind": "ext", "prompt": pre +
                          VD.render_sentence(x, y, t),
                          "answer": y[0], "labels": [y[0]]})
        elif mode == 1:
            x, y = core[0], core[1]
            pairs.append({"kind": "ret", "head": x, "tail": y,
                          "prompt": pre + VD.render_sentence(x, y, t) +
                          f" {x} links to",
                          "answer": y[0], "labels": [y[0]]})
        elif mode == 2:
            x, y = core[0], core[1]
            pairs.append({"kind": "inv", "head": x, "tail": y,
                          "prompt": pre + VD.render_sentence(x, y, t) +
                          f" {y} is linked from",
                          "answer": x[0], "labels": [x[0]]})
        elif mode == 3:
            ent, rol = core[0], core[1]
            pairs.append({"kind": "isthe",
                          "prompt": pre + f"{ent} is the {rol}. " +
                          f"Who is the {rol}?",
                          "answer": ent[0], "labels": [ent[0]]})
        elif mode == 4:
            x, y, z = core[0], core[1], core[2]
            ctx = VD.render_sentence(x, y, t) + " " + \
                VD.render_sentence(z, x, t)
            pairs.append({"kind": "comp", "head": z, "tail": y,
                          "prompt": pre + ctx + f" {z} links to",
                          "answer": y[0], "labels": [x[0], y[0]]})
        else:
            w, x, y, z = core[0], core[1], core[2], core[3]
            ctx = (VD.render_sentence(w, x, t) + " " +
                   VD.render_sentence(x, y, t) + " " +
                   VD.render_sentence(z, w, t))
            pairs.append({"kind": "comp3", "head": z, "tail": y,
                          "prompt": pre + ctx + f" {z} links to",
                          "answer": y[0], "labels": [w[0], x[0], y[0]]})
    return pairs


def batch_chars(pairs: list[dict]) -> list[str]:
    """In-batch candidate first-chars (negatives pool)."""
    out = []
    for p in pairs:
        for ch in [p["answer"]] + p.get("labels", []):
            if ch not in out:
                out.append(ch)
        for w in p.get("extra", []):
            if isinstance(w, str) and w[0] not in out:
                out.append(w[0])
    return sorted(out)


def audit(items: list[dict]) -> dict:
    """Leakage audit: no 1-char entities, no benchmark-style sentences."""
    findings = []
    import re
    for p in items:
        if re.search(r"\b[A-Z] links to [A-Z]\.", p["prompt"]):
            findings.append(f"single-char link: {p['prompt'][:60]}")
        if re.search(r"\b[A-Z] is the [A-Za-z]+\.", p["prompt"]):
            findings.append(f"single-char is-the: {p['prompt'][:60]}")
    return {"clean": not findings, "findings": findings[:5],
            "n": len(items)}
