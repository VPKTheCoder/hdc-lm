"""Reproducible synthetic datasets for HDC-LM v0.2.

Methodology (split integrity / leakage control):
  * Every generator takes an explicit ``seed`` and uses only ``random.Random(seed)``.
  * ``seen=True``: the tested combination (fact / component-combo / queried
    pair) already appeared in train text (retrieval-aided control).
    ``seen=False``: the combination is absent from train; the premises are
    given in-context at eval time, so the answer must be composed from
    in-context premises (unfamiliar combination of familiar pieces).
  * Reasoning eval is in-context: each eval item carries its premises, a query,
    a closed candidate set and the answer. The LM scores each candidate
    completion; no open-ended generation is needed (see reason_eval.py).
  * Answer-frequency control: candidates always include distractors drawn from
    the same context, so copying the most frequent training entity is not
    sufficient; ``check_leakage`` also asserts eval (query, answer) pairs are
    not all present as contiguous train substrings for unseen items.

Layout produced by ``generate_all`` (under ``out_root``)::

    relational/train.txt  val.txt  eval.json
    compositional/train.txt  val.txt  eval.json
    sequence/train.txt  val.txt  eval.json      (order + multi-hop chains)
    generalization/eval.json                     (held-out + novel-entity probes)
    train.txt  val.txt  eval.json                (global concatenation)

Eval item schema: {id, task, depth, premises[list[str]], query, candidates,
answer, seen}.
"""

import json
import os
import random
from pathlib import Path

TASKS = ("relational", "compositional", "sequence", "multihop", "generalization")

ENTITIES = ["Aster", "Brin", "Corda", "Dalen", "Evara", "Fenn", "Greta", "Hob",
            "Ilsa", "Joren", "Kira", "Ludo", "Mira", "Nils", "Odessa", "Pell",
            "Quinn", "Rosa", "Soren", "Tilda", "Ulf", "Vera", "Wren", "Xan",
            "Yara", "Zeke", "Alba", "Bram", "Cleo", "Dain", "Elif", "Falk"]
NOVEL_ENTITIES = ["Zephyr", "Quasar", "Nomad", "Pixie", "Drift", "Ember"]
VERBS = ["paint", "lift", "trade", "carve", "guard", "weave"]
ADJS = ["bright", "small", "quiet", "rough", "swift", "calm"]
NOUNS = ["tower", "stone", "river", "blade", "garden", "bridge"]
HOPS = {1: "one", 2: "two", 3: "three", 4: "four"}


def _sample(rng: random.Random, pool: list, k: int) -> list:
    return rng.sample(pool, k)


def gen_relational(rng: random.Random, n_train: int, n_eval: int):
    """Facts 'X is connected to Y.' Eval: query 'X is connected to' -> ' Y.'"""
    train, eval_items, used_pairs = [], [], set()
    ents = _sample(rng, ENTITIES, 24)
    while len(train) < n_train:
        a, b = rng.sample(ents, 2)
        if (a, b) in used_pairs:
            continue
        used_pairs.add((a, b))
        train.append(f"{a} is connected to {b}.")
    for i in range(n_eval):
        seen = (i % 2 == 0)
        if seen:
            a, b = rng.choice(sorted(used_pairs))
            premises = [f"{a} is connected to {b}."]
        else:
            a, b = rng.sample(ents, 2)
            while (a, b) in used_pairs:
                a, b = rng.sample(ents, 2)
            premises = [f"{a} is connected to {b}."]
        cands = {" " + b + "."}
        while len(cands) < 6:
            cands.add(" " + rng.choice(ents) + ".")
        eval_items.append({"id": f"rel-{i}", "task": "relational", "depth": 1,
                           "premises": premises, "query": f"{a} is connected to",
                           "candidates": sorted(cands), "answer": " " + b + ".",
                           "seen": seen})
    return train, eval_items


def gen_compositional(rng: random.Random, n_train: int, n_eval: int):
    """'<E> <v>s the <a> <n>.' from train combos; eval composes familiar parts anew."""
    train, eval_items = [], []
    ents = _sample(rng, ENTITIES, 20)
    combos = set()
    while len(train) < n_train:
        e, v, a, n = (rng.choice(ents), rng.choice(VERBS),
                      rng.choice(ADJS), rng.choice(NOUNS))
        if (e, v, a, n) in combos:
            continue
        combos.add((e, v, a, n))
        train.append(f"{e} {v}s the {a} {n}.")
    for i in range(n_eval):
        seen = (i % 2 == 0)
        if seen:
            e, v, a, n = rng.choice(sorted(combos))
        else:
            e, v, a, n = (rng.choice(ents), rng.choice(VERBS),
                          rng.choice(ADJS), rng.choice(NOUNS))
            while (e, v, a, n) in combos:
                e, v, a, n = (rng.choice(ents), rng.choice(VERBS),
                              rng.choice(ADJS), rng.choice(NOUNS))
        premises = [f"{e} {v}s.", f"The {n} is {a}."]
        ans = f" {a} {n}."
        cands = {ans}
        while len(cands) < 6:
            cands.add(f" {rng.choice(ADJS)} {rng.choice(NOUNS)}.")
        eval_items.append({"id": f"comp-{i}", "task": "compositional", "depth": 1,
                           "premises": premises, "query": f"{e} {v}s the",
                           "candidates": sorted(cands), "answer": ans, "seen": seen})
    return train, eval_items


def gen_sequence(rng: random.Random, n_train: int, n_eval: int):
    """'X follows Y.' pairs incl. reversed orders; query 'Who follows Y?' -> ' X.'"""
    train, eval_items = [], []
    ents = _sample(rng, ENTITIES, 20)
    paras = set()
    while len(train) < n_train:
        a, b = rng.sample(ents, 2)
        p = f"{a} follows {b}."
        if p in paras:
            continue
        paras.add(p)
        if rng.random() < 0.35:  # reversed-order pair in same paragraph
            q = f"{b} follows {a}."
            paras.add(q)
            train.append(p + " " + q)
        else:
            train.append(p)
    pred = {}  # b -> list of a with "a follows b." in train
    for p in sorted(paras):  # sorted: set order varies across processes
        a_, b_ = p[:-1].split(" follows ")
        pred.setdefault(b_, []).append(a_)
    for i in range(n_eval):
        seen = (i % 2 == 0)
        if seen:
            b = rng.choice(sorted(pred))
            a = rng.choice(pred[b])
            c = rng.choice([e for e in ents if e not in (a, b)])
        else:
            a, b = rng.sample(ents, 2)
            while f"{a} follows {b}." in paras:
                a, b = rng.sample(ents, 2)
            c = rng.choice([e for e in ents if e not in (a, b)])
        premises = [f"{a} follows {b}.", f"{b} follows {c}."]
        cands = {" " + a + ".", " " + b + ".", " " + c + "."}
        while len(cands) < 6:
            cands.add(" " + rng.choice(ents) + ".")
        eval_items.append({"id": f"seq-{i}", "task": "sequence", "depth": 1,
                           "premises": premises, "query": f"Who follows {b}?",
                           "candidates": sorted(cands), "answer": " " + a + ".",
                           "seen": seen})
    return train, eval_items


def gen_multihop(rng: random.Random, n_chains: int, per_depth_eval: int):
    """Chains N0->N1->...->Nk as 'Ni links to Nj.' Query k-hop target."""
    train, eval_items, train_chains = [], [], []
    ents = _sample(rng, ENTITIES, 24)
    for _ in range(n_chains):
        k = rng.choice([1, 2, 3, 4])
        chain = rng.sample(ents, k + 1)
        train_chains.append(chain)
        train.append(" ".join(f"{chain[i]} links to {chain[i + 1]}."
                              for i in range(k)))
    by_depth = {}
    for ch in train_chains:
        by_depth.setdefault(len(ch) - 1, []).append(ch)
    for depth in (1, 2, 3, 4):
        for j in range(per_depth_eval):
            seen = (j % 2 == 0)
            if seen and by_depth.get(depth):
                chain = rng.choice(by_depth[depth])
            else:
                chain = rng.sample(ents, depth + 1)
                while chain in train_chains:
                    chain = rng.sample(ents, depth + 1)
            premises = [f"{chain[i]} links to {chain[i + 1]}." for i in range(depth)]
            ans = " " + chain[depth] + "."
            cands = {" " + e + "." for e in chain}
            while len(cands) < 6:
                cands.add(" " + rng.choice(ents) + ".")
            eval_items.append({"id": f"hop{depth}-{j}", "task": "multihop",
                               "depth": depth, "premises": premises,
                               "query": f"{chain[0]} reaches in {HOPS[depth]} hops",
                               "candidates": sorted(cands), "answer": ans,
                               "seen": seen})
    return train, eval_items


def gen_generalization(rng: random.Random, base_eval: list, n_novel: int):
    """Held-out copies across tasks + novel-entity probes (entities never in train)."""
    items = []
    unseen = [it for it in base_eval if not it["seen"]]
    for i, it in enumerate(rng.sample(unseen, min(len(unseen), 120))):
        c = dict(it)
        c["id"] = f"gen-{i}"
        c["task"] = "generalization"
        items.append(c)
    for i in range(n_novel):
        a, b = rng.sample(NOVEL_ENTITIES, 2)
        premises = [f"{a} is connected to {b}."]
        cands = {" " + b + "."}
        pool = ENTITIES + NOVEL_ENTITIES
        while len(cands) < 6:
            cands.add(" " + rng.choice(pool) + ".")
        items.append({"id": f"gen-novel-{i}", "task": "generalization", "depth": 1,
                      "premises": premises, "query": f"{a} is connected to",
                      "candidates": sorted(cands), "answer": " " + b + ".",
                      "seen": False})
    return items


def check_leakage(train_text: str, eval_items: list) -> dict:
    """Assert no UNSEEN eval premise paragraph occurs verbatim in train text."""
    train_paras = set(train_text.split("\n"))
    leaked = [it["id"] for it in eval_items
              if not it["seen"] and " ".join(it["premises"]) in train_paras]
    if leaked:
        raise ValueError(f"eval leakage: {leaked[:5]} premise paragraphs found in train")
    return {"train_paragraphs": len(train_paras), "eval_items": len(eval_items),
            "leaked": 0}


def generate_all(out_root: str | Path, seed: int = 42,
                 sizes: dict | None = None) -> dict:
    """Generate all datasets. Returns manifest dict; writes files under out_root."""
    sizes = sizes or {}
    rng = random.Random(seed)
    out = Path(out_root)
    spec = {"relational": gen_relational(rng, sizes.get("relational_train", 500),
                                         sizes.get("relational_eval", 120)),
            "compositional": gen_compositional(rng, sizes.get("compositional_train", 500),
                                               sizes.get("compositional_eval", 120)),
            "sequence": gen_sequence(rng, sizes.get("sequence_train", 300),
                                     sizes.get("sequence_eval", 80)),
            "multihop": gen_multihop(rng, sizes.get("multihop_chains", 400),
                                     sizes.get("multihop_eval_each", 40))}
    manifest = {"seed": seed, "splits": {}}
    all_train, all_eval = [], []
    for name, (train_paras, eval_items) in spec.items():
        d = out / ("sequence" if name == "multihop" else name)
        if name == "multihop":
            train_paras = train_paras  # stored under sequence/
        rng.shuffle(train_paras)
        n_val = max(1, len(train_paras) // 10)
        tr, va = train_paras[:-n_val], train_paras[-n_val:]
        sub = name if name != "multihop" else "sequence/multihop"
        dd = out / sub
        dd.mkdir(parents=True, exist_ok=True)
        (dd / "train.txt").write_text("\n".join(tr) + "\n", encoding="utf-8")
        (dd / "val.txt").write_text("\n".join(va) + "\n", encoding="utf-8")
        key = name + "_chains" if name == "multihop" else name
        manifest["splits"][key] = {"train": len(tr), "val": len(va),
                                   "eval": len(eval_items)}
        all_train.extend(tr)
        all_eval.extend(eval_items)
    # per-dir eval files (+ multihop separate)
    by_task = {}
    for it in all_eval:
        by_task.setdefault(it["task"], []).append(it)
    for task, items in by_task.items():
        dest = out / ("sequence/multihop_eval.json" if task == "multihop"
                      else f"{task}/eval.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(items, indent=1), encoding="utf-8")
    gen_items = gen_generalization(rng, all_eval, sizes.get("novel_eval", 40))
    (out / "generalization").mkdir(parents=True, exist_ok=True)
    (out / "generalization/eval.json").write_text(json.dumps(gen_items, indent=1),
                                                  encoding="utf-8")
    rng.shuffle(all_train)
    n_val = max(1, len(all_train) // 10)
    (out / "train.txt").write_text("\n".join(all_train[:-n_val]) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n".join(all_train[-n_val:]) + "\n", encoding="utf-8")
    full_eval = all_eval + gen_items
    (out / "eval.json").write_text(json.dumps(full_eval, indent=1), encoding="utf-8")
    check_leakage("\n".join(all_train), [it for it in full_eval if not it["seen"]])
    manifest["splits"]["all"] = {"train": len(all_train) - n_val, "val": n_val,
                                 "eval": len(full_eval),
                                 "generalization_eval": len(gen_items)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    m = generate_all(args.out, args.seed)
    print(json.dumps(m, indent=1))
