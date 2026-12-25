"""Tests for ADP dataset construction (experiments/adp/adp_data.py).

Covers: stream generation properties (in-vocab letters, length cap, distinct
initials, corpus-unseen, cross-pool name registry), valid-position labels,
internal-bigram extraction, held-out selection rules ((U, l)-only, balance,
alternative-slot guard), pool filtering (no H pairs in train/val), forced
test quota, leakage audit cleanliness, and determinism of the full build.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "adp"))

import random  # noqa: E402
import string  # noqa: E402

import adp_data  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def _mini_env():
    """Small deterministic env: fake corpus, in-vocab pools, fresh registry."""
    vocab_lower = "abcdefghijklmnopqrstuv"
    upper = string.ascii_uppercase
    corpus_words = {"is", "to", "the", "Hob", "Ulf", "Xan"}
    return vocab_lower, upper, corpus_words


def test_stream_properties():
    vocab_lower, upper, corpus = _mini_env()
    rng = random.Random(123)
    for _ in range(60):
        taken = set()
        reg: set[str] = set()
        text = adp_data.make_stream(rng, vocab_lower, upper, taken, corpus,
                                    registry=reg)
        assert len(text) <= adp_data.MAX_LEN
        # all chars in-vocab (uppercase all in vocab; lowercase restricted)
        for ch in text:
            assert ch.isalpha() or ch in " ."
            if ch.islower():
                assert ch in vocab_lower
        # names: distinct initials within the stream
        names = [w for w in text.replace(".", " ").split()
                 if w[0].isupper()]
        assert len({n[0] for n in names}) == len(names)
        assert len(set(names)) == len(names)
        # roles: exactly 3 lowercase chars
        roles = [w for w in text.replace(".", " ").split()
                 if w[0].islower() and len(w) == 3 and w not in ("the",)]
        for r in roles:
            assert all(c in vocab_lower for c in r)
        # names and roles are corpus-unseen by construction; template words
        # ("is/to/the/links/connected") are not generated words
        template = {"is", "to", "the", "links", "connected"}
        for w in set(text.replace(".", " ").split()):
            if w in template:
                continue
            if w[0].isupper():
                assert w not in corpus
            else:
                assert len(w) == 3 and all(c in vocab_lower for c in w)
                assert w not in corpus


def test_stream_pairs_positions():
    text = "Ab links to Cd."
    pairs = adp_data.stream_pairs(text)
    assert len(pairs) == len(text) - 1
    for t, u, v in pairs:
        assert text[t - 1] == u and text[t] == v
        assert 1 <= t <= len(text) - 1


def test_internal_bigrams_word_internal_only():
    text = "Abcd links to Efg. Xyz is the pqr."
    bgs = adp_data.internal_bigrams(text)
    # name-internal: Ab, bc, cd, Ef, fg; role-internal: Xy, yz, pq, qr
    assert ("A", "b") in bgs and ("b", "c") in bgs and ("c", "d") in bgs
    assert ("p", "q") in bgs and ("q", "r") in bgs
    # boundary/punctuation pairs must NOT appear
    assert ("d", " ") not in bgs and (" ", "E") not in bgs
    assert ("g", " ") not in bgs and ("s", " ") not in bgs
    assert ("z", " ") not in bgs
    # "to" appears across a boundary in "links to Cd" -> bigram (t,o) is
    # INSIDE the word "to"? No: "to" is a word; but it is not part of a
    # name/role. Our extractor treats any letter run as a word; "to" is a
    # letter run here. It must be excluded by construction in real streams
    # (generated text has no bare "to" words other than templates) - the
    # extractor itself is generic, so just document: template words appear
    # as letter runs. For the ADP H-selection this is handled by the
    # (uppercase, lowercase) candidate restriction.
    assert ("t", "o") in bgs  # template word "to" is a letter run


def test_pick_heldout_rules():
    vocab_lower, upper, corpus = _mini_env()
    rng = random.Random(77)
    texts = []
    for _ in range(400):
        taken = set()
        texts.append(adp_data.make_stream(rng, vocab_lower, upper, taken,
                                          corpus))
    sel = adp_data.pick_heldout(texts, n_keep=40, min_count=3, min_alt=3)
    held = [tuple(p) for p in sel["heldout"]]
    assert len(held) == 40
    # (uppercase, lowercase) only
    for u, v in held:
        assert u.isupper() and u in upper
        assert v in vocab_lower
    # balance caps
    from collections import Counter
    cf, cs = Counter(u for u, v in held), Counter(v for u, v in held)
    assert max(cf.values()) <= adp_data.MAX_PER_FIRST
    assert max(cs.values()) <= adp_data.MAX_PER_SECOND
    # deterministic
    sel2 = adp_data.pick_heldout(texts, n_keep=40, min_count=3, min_alt=3)
    assert sel2["heldout"] == sel["heldout"]


def test_heldout_never_at_word_boundary():
    """Airtight type-level argument, checked mechanically: adjacent letters
    always belong to one maximal letter run (a name or role), so any edge
    with two letter chars is word-internal. Uppercase chars occur ONLY as
    name initials, are always followed by another letter (names >= 2 chars),
    and never appear on boundary edges. Therefore a (uppercase, lowercase)
    TYPE can never label a boundary edge, and the internal-bigram filter
    excludes every occurrence of that type from train/val."""
    vocab_lower, upper, corpus = _mini_env()
    rng = random.Random(31)
    for _ in range(30):
        taken = set()
        text = adp_data.make_stream(rng, vocab_lower, upper, taken, corpus)
        for t, u, v in adp_data.stream_pairs(text):
            if u.isupper():
                assert v.isalpha(), (text, t)   # name has >= 2 chars
                assert v.islower()
            if not u.isalpha() or not v.isalpha():
                # boundary edge: the FIRST char is never uppercase
                # (a (U, l) TYPE needs a non-separator in the first slot)
                assert not u.isupper()
            if v.isupper():
                assert not u.isalpha()          # uppercase only at word starts


def test_make_pool_filtering_and_forced_quota():
    vocab_lower, upper, corpus = _mini_env()
    rng = random.Random(999)
    texts = []
    for _ in range(400):
        taken = set()
        texts.append(adp_data.make_stream(rng, vocab_lower, upper, taken,
                                          corpus))
    sel = adp_data.pick_heldout(texts, n_keep=10, min_count=3, min_alt=3)
    heldout = {tuple(p) for p in sel["heldout"]}
    # train-style pool: no heldout pairs
    reg: set[str] = set()
    tr = adp_data.make_pool(random.Random(5), 20, vocab_lower, upper, corpus,
                            heldout, require_heldout=False, registry=reg)
    for it in tr:
        bgs = adp_data.internal_bigrams(it["text"])
        assert not (bgs & heldout)
    # test-style pool: forced quota guarantees every heldout pair
    cycle = [p for p in sorted(heldout) for _ in range(2)]
    te = adp_data.make_pool(random.Random(6), len(cycle), vocab_lower, upper,
                            corpus, heldout, require_heldout=True,
                            registry=reg, forced_cycle=cycle)
    got = set()
    for it in te:
        got |= adp_data.internal_bigrams(it["text"]) & heldout
    assert heldout <= got
    # forced stream really contains its pair
    it0 = te[0]
    assert cycle[0] in adp_data.internal_bigrams(it0["text"])


def test_name_registry_cross_pool_uniqueness():
    vocab_lower, upper, corpus = _mini_env()
    reg: set[str] = set()
    for seed in (1, 2, 3):
        pool = adp_data.make_pool(random.Random(seed), 15, vocab_lower, upper,
                                  corpus, None, registry=reg)
        words = {w for it in pool for w in it["names"]}
        assert len(words & reg) == len(words)  # every name was registered
        # redraw with the same registry: no repeats
    pool2 = adp_data.make_pool(random.Random(1), 15, vocab_lower, upper,
                               corpus, None, registry=reg)
    assert not ({w for it in pool2 for w in it["names"]} &
                {w for it in pool for w in it["names"]})


def test_build_dataset_micro_and_determinism(tmp_path):
    m1 = adp_data.build_dataset(REPO, tmp_path / "ds1", gen_seed=77,
                                pilot_n=200, n_train=12, n_val=4,
                                test_per_pair=1, heldout_min_count=2)
    m2 = adp_data.build_dataset(REPO, tmp_path / "ds2", gen_seed=77,
                                pilot_n=200, n_train=12, n_val=4,
                                test_per_pair=1, heldout_min_count=2)
    a = m1["audit"]
    # audit clean
    for k in ("text_overlap_train_val", "text_overlap_train_test",
              "text_overlap_val_test", "name_overlap_train_val",
              "name_overlap_train_test", "name_overlap_val_test"):
        assert a[k] == 0, k
    assert a["heldout_pairs_in_train"] == []
    assert a["heldout_pairs_in_val"] == []
    assert a["heldout_pairs_missing_from_test"] == []
    # determinism
    assert m1["heldout"] == m2["heldout"]
    t1 = [s["text"] for s in m1["streams"]["train"]]
    t2 = [s["text"] for s in m2["streams"]["train"]]
    assert t1 == t2
    # every heldout pair present in test the promised number of times
    pc = adp_data.pair_counts([s["text"] for s in m1["streams"]["test"]])
    for p in m1["heldout"]:
        assert pc.get(tuple(p), 0) >= m1["test_per_pair"]
