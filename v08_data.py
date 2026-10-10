"""Structural supervision data for HDC-LM v0.8 (additive).

The structural auxiliary loss teaches the utilization module to EXTRACT
present relational structure (not to predict the future): from the state
at the end of a complete train-corpus sentence "X links to Y." /
"X is connected to Y.", the rebound utilization vector r must point at
the filler Y's subspace (contrastive over candidate fillers).

Leakage design (§10):
- Supervision uses ONLY multi-char train-corpus entities (e.g. Falk,
  Dalen). The benchmark uses single-char symbols (A, B, ...). Verified:
  zero single-char "A links to B." / "A is the X." sentences exist in
  train.txt, so no benchmark answer can appear in a structural label.
- Entities are split DISJOINTLY into struct-train / struct-val. Model
  selection (lambda) uses struct-val only, blind to the benchmark.
- Templates differ from the benchmark's core levels ("is connected to"
  never appears in L1-L12 premises; "links to" appears with disjoint
  entity strings -- the same position v0.6/v0.7 took, validated by
  seen/unseen parity).
- Controls: shuffled targets (random Y), no-query, frozen-base.

Determinism: explicit seeds only.
"""

import random
import re

LINK_PAT = re.compile(r"([A-Z][a-z]+) links to ([A-Z][a-z]+)\.")
CONN_PAT = re.compile(r"([A-Z][a-z]+) is connected to ([A-Z][a-z]+)\.")

TEMPLATES = ("links", "connected")


def extract_pairs(train_path: str = "data/synthetic/train.txt"
                  ) -> list[dict]:
    """Ordered (head, tail, template) pairs from train-corpus sentences."""
    pairs = []
    with open(train_path, encoding="utf-8") as f:
        for ln, line in enumerate(f.read().split("\n")):
            for m in LINK_PAT.finditer(line):
                pairs.append({"head": m.group(1), "tail": m.group(2),
                              "template": "links", "line": ln})
            for m in CONN_PAT.finditer(line):
                pairs.append({"head": m.group(1), "tail": m.group(2),
                              "template": "connected", "line": ln})
    # de-duplicate identical triples, keep first occurrence
    seen, out = set(), []
    for p in pairs:
        key = (p["head"], p["tail"], p["template"])
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def split_entities(pairs: list[dict], seed: int = 1234,
                   train_frac: float = 0.7) -> dict:
    """Disjoint entity split; a pair belongs to a split only if BOTH
    entities are in that split's entity set (cross-split pairs are
    dropped from supervision but remain in LM data)."""
    ents = sorted({p["head"] for p in pairs} | {p["tail"] for p in pairs})
    rng = random.Random(seed)
    rng.shuffle(ents)
    n_tr = max(1, int(len(ents) * train_frac))
    tr, va = set(ents[:n_tr]), set(ents[n_tr:])
    return {
        "train_entities": sorted(tr),
        "val_entities": sorted(va),
        "train_pairs": [p for p in pairs
                        if p["head"] in tr and p["tail"] in tr],
        "val_pairs": [p for p in pairs
                      if p["head"] in va and p["tail"] in va],
    }


def audit(split: dict, benchmark_single_chars: set[str] | None = None
           ) -> dict:
    """Leakage audit. Returns findings (empty = clean)."""
    findings = []
    tr, va = set(split["train_entities"]), set(split["val_entities"])
    if tr & va:
        findings.append(f"entity overlap train/val: {tr & va}")
    singles = benchmark_single_chars or set("ABCDEFGHJKLMNOPQ")
    hit = (tr | va) & singles
    # multi-char entities can never equal single chars; check anyway
    if hit:
        findings.append(f"benchmark-symbol collision: {hit}")
    for p in split["train_pairs"] + split["val_pairs"]:
        if len(p["head"]) < 2 or len(p["tail"]) < 2:
            findings.append(f"non-multi-char pair: {p}")
    return {"clean": not findings, "findings": findings,
            "n_train_pairs": len(split["train_pairs"]),
            "n_val_pairs": len(split["val_pairs"]),
            "n_train_entities": len(tr), "n_val_entities": len(va)}


def render_sentence(head: str, tail: str, template: str) -> str:
    if template == "links":
        return f"{head} links to {tail}."
    return f"{head} is connected to {tail}."


def build_struct_sets(train_path: str = "data/synthetic/train.txt",
                      seed: int = 1234) -> dict:
    """Full pipeline: extract + split + audit (raises if unclean)."""
    pairs = extract_pairs(train_path)
    split = split_entities(pairs, seed)
    rep = audit(split)
    if not rep["clean"]:
        raise RuntimeError(f"structural leakage audit failed: {rep}")
    split["audit"] = rep
    return split
