import hashlib
import json
import os
import subprocess
import sys

import pytest

import synthetic_data
from synthetic_data import (check_leakage, gen_compositional, gen_multihop,
                            gen_relational, gen_sequence, generate_all,
                            NOVEL_ENTITIES)

SMALL = {"relational_train": 60, "compositional_train": 60, "sequence_train": 40,
         "multihop_chains": 40, "relational_eval": 12, "compositional_eval": 12,
         "sequence_eval": 8, "multihop_eval_each": 4, "novel_eval": 6}


def _hash(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def test_reproducible_same_seed(tmp_path):
    generate_all(tmp_path / "a", seed=11, sizes=dict(SMALL))
    generate_all(tmp_path / "b", seed=11, sizes=dict(SMALL))
    for f in ("eval.json", "train.txt", "manifest.json"):
        assert _hash(tmp_path / "a" / f) == _hash(tmp_path / "b" / f)
    # different seed -> different data
    generate_all(tmp_path / "c", seed=12, sizes=dict(SMALL))
    assert _hash(tmp_path / "a" / "eval.json") != _hash(tmp_path / "c" / "eval.json")


def test_reproducible_across_hash_seeds(tmp_path):
    """Regression: set-iteration order must not leak into generated data."""
    code = ("import synthetic_data;"
            "synthetic_data.generate_all(r'{o}', seed=11, sizes={s})")
    env = dict(os.environ)
    for hs, d in (("0", "h0"), ("1", "h1")):
        env["PYTHONHASHSEED"] = hs
        r = subprocess.run([sys.executable, "-c", code.format(
            o=str(tmp_path / d), s=SMALL)], capture_output=True, text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env, timeout=120)
        assert r.returncode == 0, r.stderr
    assert _hash(tmp_path / "h0" / "eval.json") == _hash(tmp_path / "h1" / "eval.json")
    assert _hash(tmp_path / "h0" / "train.txt") == _hash(tmp_path / "h1" / "train.txt")


def test_split_integrity(tmp_path):
    m = generate_all(tmp_path, seed=11, sizes=dict(SMALL))
    train = (tmp_path / "train.txt").read_text(encoding="utf-8").splitlines()
    val = (tmp_path / "val.txt").read_text(encoding="utf-8").splitlines()
    assert len(train) == m["splits"]["all"]["train"]
    assert len(val) == m["splits"]["all"]["val"]
    assert not set(train) & set(val), "train/val paragraph overlap"
    assert all(len(line) > 0 for line in train)


def test_no_leakage_check():
    train = "Aster is connected to Brin.\nBrin is connected to Corda.\n"
    unseen = [{"id": "u", "premises": ["Xan is connected to Yara."], "seen": False}]
    assert check_leakage(train, unseen)["leaked"] == 0
    seen_item = {"id": "s", "premises": ["Aster is connected to Brin."], "seen": False}
    with pytest.raises(ValueError):
        check_leakage(train, [seen_item])


def test_generated_passes_leakage(tmp_path):
    generate_all(tmp_path, seed=11, sizes=dict(SMALL))
    train = (tmp_path / "train.txt").read_text(encoding="utf-8")
    items = json.loads((tmp_path / "eval.json").read_text(encoding="utf-8"))
    check_leakage(train, [it for it in items if not it["seen"]])


def test_relational_format():
    import random
    train, eval_items = gen_relational(random.Random(3), 50, 10)
    for line in train:
        assert line.endswith(".") and " is connected to " in line
    for it in eval_items:
        assert it["answer"] in it["candidates"]
        assert it["query"] in it["premises"][0]


def test_compositional_split_correctness():
    import random
    train, eval_items = gen_compositional(random.Random(5), 80, 10)
    combos = {" ".join(t[:-1].split()[-2:]) for t in train}  # "adj noun" pairs present
    for it in eval_items:
        a, n = it["answer"].strip()[:-1].split(" ")
        if it["seen"]:
            assert f"{a} {n}" in combos


def test_reasoning_depth_coverage():
    import random
    _, eval_items = gen_multihop(random.Random(9), 60, 6)
    depths = {it["depth"] for it in eval_items}
    assert depths == {1, 2, 3, 4}
    for it in eval_items:
        assert it["answer"] in it["candidates"]
        assert len(it["premises"]) == it["depth"]


def test_sequence_order_pairs():
    import random
    train, eval_items = gen_sequence(random.Random(4), 60, 8)
    rev = [t for t in train if t.count(" follows ") == 2]
    assert rev, "expected some reversed-order paragraphs"
    for it in eval_items:
        assert it["query"].startswith("Who follows")


def test_novel_entities_unseen_in_train(tmp_path):
    generate_all(tmp_path, seed=11, sizes=dict(SMALL))
    train = (tmp_path / "train.txt").read_text(encoding="utf-8")
    for e in NOVEL_ENTITIES:
        assert e not in train, f"novel entity {e} leaked into train"
