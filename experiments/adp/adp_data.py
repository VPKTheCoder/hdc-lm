"""ADP dataset construction (Aligned-Input Decodability Probe, HDC-LM).

Generates standalone relational streams with the repository's established
micro-item machinery (v08_data.render_sentence + fresh-name conventions from
train_v08/v09_data) and dense per-position labels: the ordered character pair
(c_{t-1} filler, c_t role) that produced each trace edge.

Design decisions inherited from experiments/adp/DESIGN_REVIEW.md (C6, C7):
* Streams: [0-2 jitter sentences] + [1-3 core sentences], kinds drawn from
  {links, connected, isthe}; no query suffixes (ADP is not retrieval).
* Names 2-4 chars, role words 3 lowercase chars, all letters restricted to the
  tokenizer's in-vocab single-char set (v09_data's fresh_roles can emit
  out-of-vocab j/x/y/z -> <unk>; ADP excludes that hazard by construction).
* Distinct initials within a stream (v0.8 lesson: defeats first-char
  heuristics); names never occur in the v0.2-v0.9 training corpus.
* Length cap 128 chars (model context_length).
* Compositional split: a held-out set H of 40 ordered pairs. Candidates are
  name-START bigrams (uppercase filler, lowercase role) ONLY, because such a
  bigram can never occur across a word boundary in this corpus (uppercase
  letters occur only as name initials, and names end lowercase) - so H is a
  type-level holdout with no boundary-occurrence loophole. Train/val streams
  are H-filtered; the test pool contains a FORCED QUOTA of every held-out pair.
* Determinism: every pool uses an explicit random.Random(seed); no global RNG.
* Name registry: all names/roles are unique across pilot/train/val/test and
  disjoint from the substrate corpus.

This module is additive: it imports repo modules read-only and writes nothing
by itself (the CLI entry is the bottom __main__).
"""

from __future__ import annotations

import json
import os
import random
import re
import string
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from v08_data import render_sentence  # established sentence renderer  # noqa: E402

MAX_LEN = 128          # context_length of the substrate (asserted in features)
MAX_JITTER = 2         # v09 convention: 0-2 prepended disconnected sentences
HELDOUT_N = 40         # ordered pairs withheld from compositional training
HELDOUT_MIN_COUNT = 20   # min pilot occurrences for a holdout candidate
HELDOUT_MIN_ALT = 5      # min non-heldout train occurrences of each char/slot
MAX_PER_FIRST = 3        # balance: max heldout pairs sharing one first char
MAX_PER_SECOND = 4       # balance: max heldout pairs sharing one second char
TEST_PER_PAIR = 12     # forced test streams per held-out pair (see build_dataset)

TRAIN_NAME_POOL_MSG = ("name collision with substrate corpus; rejected")


def _vocab_chars(tok) -> tuple[list[str], set[str]]:
    """Single-char in-vocab tokens (exclude specials and newline)."""
    singles = [c for c in tok.itos if len(c) == 1 and c != "\n"]
    return singles, set(singles)


def _lower_in_vocab(tok) -> str:
    return "".join(sorted(c for c in _vocab_chars(tok)[1]
                          if c in string.ascii_lowercase))


def _fresh_word(rng: random.Random, first_pool: str, rest_pool: str,
                length_range: tuple[int, int], taken: set[str],
                corpus_words: set[str], kind: str,
                registry: set[str] | None = None) -> str:
    """Fresh word with distinct initial, in-vocab letters, corpus-unseen.

    `taken` = per-stream constraint (distinct initials / words within stream);
    `registry` = global cross-pool uniqueness constraint (optional).
    Corpus-unseen = never appears as a standalone word in the substrate
    corpus (matches the repo's fresh-name semantics; substring hits inside
    longer words do not count as occurrence).
    """
    lo, hi = length_range
    for _ in range(10000):
        w = rng.choice(first_pool) + "".join(
            rng.choice(rest_pool) for _ in range(rng.randint(lo, hi) - 1))
        if w[0] in {x[0] for x in taken} or w in taken:
            continue
        if registry is not None and w in registry:
            continue
        if w in corpus_words:
            continue  # corpus word: skip and redraw (freshness by construction)
        taken.add(w)
        if registry is not None:
            registry.add(w)
        return w
    raise RuntimeError("could not draw a fresh word after 10000 tries")


def _forced_name(rng: random.Random, u: str, v: str, vocab_lower: str,
                 upper: str, taken: set[str], corpus_words: set[str],
                 registry: set[str]) -> str:
    """Fresh NAME guaranteed to contain the internal bigram (u, v).

    (u, v) held-out candidates are always (uppercase, lowercase): the name is
    u + v + 0-2 random lowercase fillers. If the whole construction collides
    (initial taken, registry, or corpus word hit) re-roll fillers; after
    10000 attempts, give up (the caller retries the whole stream).
    """
    assert u in upper and v in vocab_lower, (u, v)
    for _ in range(10000):
        w = u + v + "".join(rng.choice(vocab_lower)
                            for _ in range(rng.randint(0, 2)))
        if w[0] in {x[0] for x in taken} or w in taken \
                or w in registry or w in corpus_words:
            continue
        taken.add(w)
        registry.add(w)
        return w
    raise RuntimeError("could not build a forced fresh name after 10000 tries")

def make_stream(rng: random.Random, vocab_lower: str, upper: str,
                taken: set[str], corpus_words: set[str],
                n_core: int | None = None, registry: set[str] | None = None,
                forced: tuple[str, str] | None = None) -> str:
    """One standalone relational stream (see module docstring).

    `forced` = held-out bigram; the FIRST name of the stream is constructed to
    contain it (so the stream provably contains that held-out pair).
    """
    reg = registry if registry is not None else set()
    pending = [forced] if forced is not None else []

    def name() -> str:
        if pending:
            u, v = pending.pop()
            return _forced_name(rng, u, v, vocab_lower, upper, taken,
                                corpus_words, reg)
        return _fresh_word(rng, upper, vocab_lower, (2, 4), taken,
                           corpus_words, "name", reg)

    def role() -> str:
        return _fresh_word(rng, vocab_lower, vocab_lower, (3, 3), taken,
                           corpus_words, "role", reg)

    n_core = n_core or rng.randint(1, 3)
    # construction: 0-2 jitter sentences first, then core sentences (v09 diet).
    parts = []
    for _ in range(rng.randint(0, MAX_JITTER)):
        a, b = name(), name()
        parts.append(render_sentence(a, b, rng.choice(["links", "connected"])))
    for _ in range(n_core):
        kind = rng.choice(["links", "connected", "isthe"])
        if kind == "isthe":
            parts.append(f"{name()} is the {role()}.")
        else:
            parts.append(render_sentence(name(), name(), kind))
    text = " ".join(parts)
    if len(text) > MAX_LEN:
        # discard this attempt entirely: fresh per-stream constraint set,
        # global registry and `forced` carried over unchanged
        return make_stream(rng, vocab_lower, upper, set(), corpus_words, 1,
                           registry, forced)
    return text


def stream_pairs(text: str) -> list[tuple[int, str, str]]:
    """Valid (t, prev_char, cur_char) labels for t in [1, len(text)-1]."""
    return [(t, text[t - 1], text[t]) for t in range(1, len(text))]


def internal_bigrams(text: str, words: list[str] | None = None) -> set[tuple[str, str]]:
    """Ordered bigrams strictly inside words (names/roles) of the stream.

    `words` may be passed explicitly; by default words are maximal runs of
    letters (upper- or lowercase), which are exactly the names/roles here.
    """
    out = set()
    word = []
    for ch in text:
        if ch.isalpha():
            word.append(ch)
        else:
            for i in range(len(word) - 1):
                out.add((word[i], word[i + 1]))
            word = []
    for i in range(len(word) - 1):
        out.add((word[i], word[i + 1]))
    return out


def pick_heldout(pilot_texts: list[str], n_keep: int = HELDOUT_N,
                 min_count: int = HELDOUT_MIN_COUNT,
                 min_alt: int = HELDOUT_MIN_ALT) -> dict:
    """Select the compositional holdout set H deterministically.

    Candidates: name-START bigrams (uppercase first char, lowercase second
    char) with pilot occurrence count >= min_count. Rationale: uppercase
    letters occur ONLY as name initials in this corpus, so a (U, l) bigram
    can never appear across a word boundary - holding out such a TYPE is
    airtight (train/val streams filtered on internal bigrams exclude every
    occurrence of the type). Lowercase-lowercase bigrams are NOT eligible:
    they also occur at word boundaries (e.g. "abc def" -> (c, d)), so an
    internal-only filter would not exclude the type from train.

    Ranking: frequency desc, then pair tuple asc (deterministic tie-break);
    the first n_keep candidates passing the guards are chosen (top-frequency
    band => well-represented in the test pool).

    Guards:
    * balance - at most MAX_PER_FIRST held-out pairs share a first char and
      at most MAX_PER_SECOND share a second char (so H spreads across the
      pair space instead of clustering on a few initials);
    * alternatives - for each chosen pair (u, v), the two chars must appear
      in >= min_alt OTHER internal bigram TYPES that are NOT themselves held
      out (so per-char factors stay trained on both slots).
    """
    counts: dict[tuple[str, str], int] = {}
    for text in pilot_texts:
        for bg in internal_bigrams(text):
            counts[bg] = counts.get(bg, 0) + 1
    cands = sorted(((c, bg) for bg, c in counts.items()
                    if c >= min_count and bg[0].isupper() and bg[1].islower()),
                   key=lambda x: (-x[0], x[1]))
    chosen: list[tuple[str, str]] = []
    chosen_set: set[tuple[str, str]] = set()
    n_first: dict[str, int] = {}
    n_second: dict[str, int] = {}

    def alt_ok(bg: tuple[str, str]) -> bool:
        u, v = bg
        alt_u = sum(1 for (a, b) in counts if a == u and (a, b) != bg
                    and (a, b) not in chosen_set)
        alt_v = sum(1 for (a, b) in counts if b == v and (a, b) != bg
                    and (a, b) not in chosen_set)
        return alt_u >= min_alt and alt_v >= min_alt

    for c, bg in cands:
        if len(chosen) >= n_keep:
            break
        if n_first.get(bg[0], 0) >= MAX_PER_FIRST:
            continue
        if n_second.get(bg[1], 0) >= MAX_PER_SECOND:
            continue
        if not alt_ok(bg):
            continue
        chosen.append(bg)
        chosen_set.add(bg)
        n_first[bg[0]] = n_first.get(bg[0], 0) + 1
        n_second[bg[1]] = n_second.get(bg[1], 0) + 1
    if len(chosen) < n_keep:
        raise RuntimeError(
            f"only {len(chosen)}/{n_keep} holdout candidates met the guard; "
            "raise the pilot size")
    return {"heldout": sorted(chosen), "counts": {str(k): v for k, v in
            sorted(counts.items())}, "candidates": len(cands)}


def make_pool(rng: random.Random, n: int, vocab_lower: str, upper: str,
              corpus_words: set[str], heldout: set[tuple[str, str]] | None,
              require_heldout: bool = False, registry: set[str] | None = None,
              forced_cycle: list[tuple[str, str]] | None = None,
              max_tries_factor: int = 60) -> list[dict]:
    """Generate n streams; optionally H-filtered, H-covering, or forced-quota.

    require_heldout=False + heldout given  -> reject streams containing H pairs
    require_heldout=True                   -> keep streams containing >=1 H pair
    forced_cycle                           -> stream i gets forced
                                              forced_cycle[i % len(cycle)]
                                              (used for the test quota)
    """
    heldout = heldout or set()
    forced_cycle = forced_cycle or []
    out: list[dict] = []
    tries = 0
    max_tries = max(n * max_tries_factor, 1000)
    covered = set()
    fi = 0
    while len(out) < n:
        tries += 1
        if tries > max_tries:
            missing = heldout - covered if require_heldout else set()
            raise RuntimeError(
                f"pool generation exhausted after {tries} tries "
                f"(have {len(out)}/{n}; uncovered heldout pairs: "
                f"{sorted(missing)[:10]})")
        forced = forced_cycle[fi % len(forced_cycle)] if forced_cycle else None
        taken: set[str] = set()
        try:
            text = make_stream(rng, vocab_lower, upper, taken, corpus_words,
                               registry=registry, forced=forced)
        except RuntimeError:
            continue  # unlucky draw (e.g. forced-name exhaustion); retry
        fi += 1  # forced slot consumed by an emitted stream
        bgs = internal_bigrams(text)
        if forced is not None:
            assert forced in bgs, f"forced pair {forced} missing from stream"
        if heldout and not require_heldout and (bgs & heldout):
            continue
        if require_heldout and not (bgs & heldout):
            continue
        covered |= bgs & heldout
        out.append({"text": text, "names": sorted(taken)})
    if require_heldout and heldout - covered:
        raise RuntimeError(
            f"heldout pairs not covered by pool: {sorted(heldout - covered)}")
    return out


def name_overlap(a: list[dict], b: list[dict]) -> set[str]:
    sa = {n for it in a for n in it["names"]}
    sb = {n for it in b for n in it["names"]}
    return sa & sb


def pair_counts(texts: list[str]) -> dict[tuple[str, str], int]:
    out: dict[tuple[str, str], int] = {}
    for text in texts:
        for _, u, v in stream_pairs(text):
            out[(u, v)] = out.get((u, v), 0) + 1
    return out


def build_dataset(repo: str | Path, out_dir: str | Path,
                  gen_seed: int = 90210, pilot_n: int = 6000,
                  n_train: int = 480, n_val: int = 120,
                  test_per_pair: int = TEST_PER_PAIR,
                  heldout_min_count: int = HELDOUT_MIN_COUNT) -> dict:
    """Full deterministic dataset build. Returns the manifest dict.

    Test pool = forced quota: TEST_PER_PAIR streams per held-out pair
    (each test stream's first name is constructed to contain one held-out
    bigram, assigned round-robin), so every held-out pair is well-represented
    without any test-guided search over natural streams.
    """
    import tokenizer as tokmod
    tok = tokmod.CharTokenizer.load(Path(repo) / "data/synthetic/tokenizer.json")
    vocab_lower = _lower_in_vocab(tok)
    upper = string.ascii_uppercase  # all 26 uppercase are in vocab (verified)
    corpus = (Path(repo) / "data/synthetic/train.txt").read_text(
        encoding="utf-8") + (Path(repo) / "data/synthetic/val.txt").read_text(
            encoding="utf-8")
    corpus_words = set(re.findall(r"[A-Za-z]+", corpus))

    master = random.Random(gen_seed)  # derives all pool seeds deterministically
    seeds = {"pilot": master.randrange(10**6), "train": master.randrange(10**6),
             "val": master.randrange(10**6), "test": master.randrange(10**6),
             "heldout_pick": master.randrange(10**6)}

    registry: set[str] = set()  # global name/role uniqueness across all pools
    pilot = make_pool(random.Random(seeds["pilot"]), pilot_n, vocab_lower,
                      upper, corpus_words, None, registry=registry)
    hsel = pick_heldout([p["text"] for p in pilot],
                        min_count=heldout_min_count)
    heldout = {tuple(p) for p in hsel["heldout"]}

    train = make_pool(random.Random(seeds["train"]), n_train, vocab_lower,
                      upper, corpus_words, heldout, require_heldout=False,
                      registry=registry)
    val = make_pool(random.Random(seeds["val"]), n_val, vocab_lower, upper,
                    corpus_words, heldout, require_heldout=False,
                    registry=registry)
    test_cycle = [tuple(p) for p in hsel["heldout"]
                  for _ in range(test_per_pair)]
    test = make_pool(random.Random(seeds["test"]), len(test_cycle),
                     vocab_lower, upper, corpus_words, heldout,
                     require_heldout=True, registry=registry,
                     forced_cycle=test_cycle)

    # leakage audits (reported separately per the brief)
    def heldout_counts(texts: list[str]) -> dict[tuple[str, str], int]:
        pc = pair_counts(texts)
        return {p: pc.get(p, 0) for p in sorted(heldout)}

    h_test_counts = heldout_counts([p["text"] for p in test])
    audit = {
        "text_overlap_train_val": len({p["text"] for p in train} &
                                      {p["text"] for p in val}),
        "text_overlap_train_test": len({p["text"] for p in train} &
                                       {p["text"] for p in test}),
        "text_overlap_val_test": len({p["text"] for p in val} &
                                     {p["text"] for p in test}),
        "name_overlap_train_val": len(name_overlap(train, val)),
        "name_overlap_train_test": len(name_overlap(train, test)),
        "name_overlap_val_test": len(name_overlap(val, test)),
        "heldout_pairs_in_train": sorted({p for p in
            pair_counts([p["text"] for p in train]) if p in heldout}),
        "heldout_pairs_in_val": sorted({p for p in
            pair_counts([p["text"] for p in val]) if p in heldout}),
        "heldout_pairs_missing_from_test": sorted(
            p for p, c in h_test_counts.items() if c == 0),
        "heldout_test_counts": {f"{u}|{v}": c for (u, v), c in h_test_counts.items()},
        "train_pair_kinds": len(pair_counts([p["text"] for p in train])),
        "test_pair_kinds": len(pair_counts([p["text"] for p in test])),
    }
    must_be_empty = ["text_overlap_train_val", "text_overlap_train_test",
                     "text_overlap_val_test", "name_overlap_train_val",
                     "name_overlap_train_test", "name_overlap_val_test",
                     "heldout_pairs_in_train", "heldout_pairs_in_val",
                     "heldout_pairs_missing_from_test"]
    bad = [k for k in must_be_empty if audit[k]]
    if bad:
        raise RuntimeError(f"leakage audit failed: { {k: audit[k] for k in bad} }")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "gen_seed": gen_seed, "seeds": seeds,
        "pilot_n": pilot_n, "n_train": n_train, "n_val": n_val,
        "test_per_pair": test_per_pair,
        "n_test": len(test), "max_len": MAX_LEN,
        "heldout": hsel["heldout"], "heldout_n": len(hsel["heldout"]),
        "heldout_candidates": hsel["candidates"],
        "heldout_pilot_counts": {f"{u}|{v}": hsel["counts"][str((u, v))]
                                 for (u, v) in sorted(heldout)},
        "audit": audit,
        "char_vocab": sorted(_vocab_chars(tok)[1]),
        "vocab_lower": vocab_lower,
        "streams": {"train": train, "val": val, "test": test,
                    "pilot": pilot},
    }
    with open(out_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    return manifest


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=90210)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "data")
    m = build_dataset(args.repo, out, gen_seed=args.seed)
    print(json.dumps({k: v for k, v in m.items() if k != "streams"},
                     indent=1))
    print("train/val/test streams:", len(m["streams"]["train"]),
          len(m["streams"]["val"]), len(m["streams"]["test"]))
