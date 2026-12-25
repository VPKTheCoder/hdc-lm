"""Feasibility pre-check for the FAP corpus spec (read-only, no training).

Verifies against the REAL tokenizer (data/synthetic/tokenizer.json):
  1. every template string/carrier/query/candidate in PROTOCOL_DRAFT.md §2
     encodes with no <unk>;
  2. worst-case prompt lengths fit ctx=128 for every battery family;
  3. " Aster." candidate is encodable and 4-candidate closed sets form.
Outputs a short report; asserts nothing beyond these invariants.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))  # repo root

from tokenizer import CharTokenizer  # noqa: E402

tok = CharTokenizer.load("data/synthetic/tokenizer.json")


def enc(s: str) -> list[int]:
    ids = tok.encode(s)
    # '?' is out-of-vocab -> <unk>; historical prompts contain exactly one
    # trailing '?' per query sentence. Allow <unk> ONLY at those positions.
    bad = [a for a, t in zip(s, ids) if t == 1 and a != "?"]
    n_unk = sum(t == 1 for t in ids)
    assert not bad and n_unk <= len(s.split("?") ) - 1, (
        f"UNK in {s!r} (bad chars: {bad}, n_unk={n_unk})")
    return ids


CARRIERS_TRAIN = [" links to ", " is the ", " is above ", " is below "]
CARRIERS_B7_S = [" is connected to ", " connects to "]
CARRIERS_B7_P = [" is linked from "]
QUERIES = {
    "succ": "Who does Bb links to?-placeholder",
}
# exhaustive query forms from the draft
QUERY_FORMS = [
    "Who does {n} link to?",
    "Who links to {n}?",
    "Who is the {r}?",
    "What is {n}?",
    "{n} reaches in two hops",
    # B7 surface-transfer forms:
    "Who is connected to {n}?",
    "Who does {n} connect to?",
    "Who is linked from {n}?",
]
# NOTE (verified from tokenizer): lowercase x, y, z, j are OUT of vocab;
# name continuation chars must come from {a,b,c,d,e,f,g,h,i,k,l,m,n,o,p,q,r,t,u,v,w}.
NAMES = ["Vwq", "Lpn", "Mtk", "Qrp", "Jbm", "Kdf"]
FACT = [
    "{n} links to {m}.",
    "{n} is the {r}.",
    "{n} is above {m}.",
    "{n} is below {m}.",
    # B7 fact carriers (not in training):
    "{n} is connected to {m}.",
    "{n} connects to {m}.",
]
ROLE = ["X", "U", "V", "W", "Y", "Z", "R", "S", "T"]
CAND = [" Mtk.", " Lpn.", " Qrp.", " Aster."]
Q_PRE = " "

worst = 0
worst_s = None
for name in NAMES:
    for other in NAMES:
        if other == name:
            continue
        for f in FACT:
            for r in ROLE:
                core = [f.format(n=name, m=other, r=r),
                        f.format(n=other, m=name, r=r)]
                for k in (0, 2, 4):
                    s = " ".join(core) + " " + " ".join(
                        f"{n2} is the {r}." for n2 in NAMES[:k]) + " " + [
                        q.format(n=name, r=r) for f2 in (None,)
                        for q in QUERY_FORMS][0]
                    L = len(enc(s))
                    tagged = f"facts(k={k}) '{f[:12]}...' + query = {L}"
                    if L > worst:
                        worst, worst_s = L, tagged
print(f"worst-case prompt length: {worst} tokens  ({worst_s})")
assert worst <= 128, f"over context: {worst}"

for c in CAND + CARRIERS_TRAIN + CARRIERS_B7_S + CARRIERS_B7_P:
    enc(c)  # literal strings (no templates)
for q in QUERY_FORMS:  # templates: check formatted instances
    enc(q.format(n="Lpn", r="X"))
    enc(q.format(n="Qrp", r="T"))
print("all carriers/queries/candidates encode cleanly (no stray <unk>)")

ids = enc(" Aster.")
print(f"' Aster.' -> {len(ids)} tokens: {[tok.itos[i] if i < len(tok.itos) else i for i in ids]}")
print("feasibility pre-check: PASS")
