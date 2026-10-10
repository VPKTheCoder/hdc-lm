"""Tests for v0.8 structural supervision data (leakage-first).

Covers: pair extraction, disjoint entity splits, audit cleanliness,
no single-char benchmark sentences in supervision, determinism, and
template rendering.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import v08_data as VD


def test_extract_pairs_nonempty():
    pairs = VD.extract_pairs()
    assert len(pairs) > 200
    for p in pairs[:10]:
        assert len(p["head"]) > 1 and len(p["tail"]) > 1
        assert p["template"] in ("links", "connected")


def test_split_disjoint_and_covering():
    pairs = VD.extract_pairs()
    s = VD.split_entities(pairs, seed=1234)
    assert set(s["train_entities"]) & set(s["val_entities"]) == set()
    assert len(s["train_pairs"]) > 100 and len(s["val_pairs"]) > 20
    # every kept pair is intra-split
    tr = set(s["train_entities"])
    for p in s["train_pairs"]:
        assert p["head"] in tr and p["tail"] in tr


def test_split_deterministic():
    pairs = VD.extract_pairs()
    a = VD.split_entities(pairs, seed=1234)
    b = VD.split_entities(pairs, seed=1234)
    assert a["train_entities"] == b["train_entities"]
    c = VD.split_entities(pairs, seed=999)
    assert c["train_entities"] != a["train_entities"]


def test_audit_clean_and_no_benchmark_symbols():
    s = VD.build_struct_sets()
    assert s["audit"]["clean"], s["audit"]["findings"]
    singles = set("ABCDEFGHJKLMNOPQ")
    for ent in s["train_entities"] + s["val_entities"]:
        assert ent not in singles


def test_no_single_char_sentences_in_train():
    import re
    lines = open("data/synthetic/train.txt",
                 encoding="utf-8").read().split("\n")
    for ln in lines:
        s = ln.strip()
        assert not re.fullmatch(r"[A-Z] links to [A-Z]\.", s), s
        assert not re.fullmatch(r"[A-Z] is the [A-Z]\.", s), s


def test_render_sentence():
    assert VD.render_sentence("Falk", "Dalen", "links") == \
        "Falk links to Dalen."
    assert VD.render_sentence("Brin", "Rosa", "connected") == \
        "Brin is connected to Rosa."
