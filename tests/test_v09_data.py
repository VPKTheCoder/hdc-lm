"""Tests for v0.9 diet: hop labels, collision rules, leakage audit."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import v09_data as VD


def test_kinds_and_labels():
    rng = random.Random(0)
    items = VD.gen_items(rng, 24)
    kinds = {p["kind"] for p in items}
    assert kinds == {"ext", "ret", "inv", "isthe", "comp", "comp3"}
    for p in items:
        assert p["answer"] and len(p["answer"]) == 1
        assert p["labels"] and p["labels"][-1] == p["answer"]
        if p["kind"] == "comp":
            assert len(p["labels"]) == 2
        if p["kind"] == "comp3":
            assert len(p["labels"]) == 3


def test_deterministic():
    a = VD.gen_items(random.Random(5), 12)
    b = VD.gen_items(random.Random(5), 12)
    assert [p["prompt"] for p in a] == [p["prompt"] for p in b]


def test_distinct_initials_within_item():
    # every capitalized name-like token in the prompt must have a unique
    # initial (otherwise first-char heuristics score without mechanism).
    import re
    rng = random.Random(11)
    for _ in range(3):
        for p in VD.gen_items(rng, 18):
            toks = re.findall(r"[A-Z][a-z]*", p["prompt"])
            names = {t for t in toks if len(t) > 1}  # dedupe repeats
            inits = [t[0] for t in names]
            assert len(set(inits)) == len(inits), (p["kind"], toks)


def test_no_single_char_entities_in_prompts():
    import re
    rng = random.Random(12)
    for p in VD.gen_items(rng, 30):
        assert not re.search(r"\b[A-Z] links to [A-Z]\.", p["prompt"]), p
        assert not re.search(r"\b[A-Z] is the [A-Za-z]+\.", p["prompt"]), p


def test_recency_heuristic_fails_multihop():
    import re
    rng = random.Random(13)
    items = VD.gen_items(rng, 60)
    for kind in ("ret", "inv", "comp", "comp3", "isthe"):
        sub = [p for p in items if p["kind"] == kind]
        hit = sum(1 for p in sub
                  if re.findall(r"[A-Z]", p["prompt"])[-1] == p["answer"])
        assert hit / len(sub) < 0.5, (kind, hit, len(sub))


def test_audit_clean():
    rng = random.Random(14)
    rep = VD.audit(VD.gen_items(rng, 60))
    assert rep["clean"], rep["findings"]


def test_batch_chars():
    items = [{"answer": "Q", "labels": ["Q"], "extra": []},
             {"answer": "Z", "labels": ["X", "Z"], "extra": []}]
    assert VD.batch_chars(items) == ["Q", "X", "Z"]
