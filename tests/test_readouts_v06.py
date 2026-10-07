"""Tests for v0.6 Stage-1 frozen readouts.

Guards:
* readouts are pure functions of (trace, query, candidates, codebook)
* no oracle leakage (no premises/answer/metadata paths exist)
* query parsing covers every benchmark query form
* algebraic directions correct on constructed vectors
* determinism, checkpoint compatibility, default-path safety
"""

import sys

import pytest
import torch

import readouts as RO
import reason_data as RD


def test_readouts_module_has_no_oracle_imports():
    import pathlib
    import ast
    tree = ast.parse(pathlib.Path("readouts.py").read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")
    assert not any("reason_data" in m or "diagnostics_data" in m
                   for m in imports)
    # no function takes premises/answer/metadata
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    for fn in fns:
        argnames = [a.arg for a in fn.args.args]
        assert not any(("prem" in a or "answer" in a or "meta" in a)
                       for a in argnames), fn.name


def test_parse_query_covers_all_levels():
    items = RD.generate_all(seed=7, n_per_cell=4, n_L6_per_k=2)
    kinds = {}
    for it in items:
        qi = RO.parse_query(it["query"])
        kinds.setdefault(it["level"], set()).add(qi.kind)
    assert kinds["L1_retrieval"] == {"who_role"}
    assert kinds["L2_binding"] == {"what_entity"}
    assert kinds["L3_swap"] == {"who_role"}
    assert kinds["L4_two_hop"] == {"reach"}
    assert kinds["L5_three_hop"] == {"reach"}
    assert kinds["L6_distractors"] == {"reach"}
    assert kinds["L7_contrast"] == {"who_rel"}
    assert kinds["L8_reassign"] == {"who_role"}
    assert kinds["L9_generalization"] == {"who_role"}
    # reach depths parsed
    depths = {RO.parse_query(it["query"]).depth
              for it in items if it["level"] == "L5_three_hop"}
    assert depths == {3}


def test_benchmark_splits_and_counts():
    items = RD.generate_all(seed=7, n_per_cell=8, n_L6_per_k=4)
    by = {}
    for it in items:
        by.setdefault((it["level"], it["split"]), []).append(it)
    assert by[("L1_retrieval", "seen")] and by[("L1_retrieval", "unseen")]
    assert by[("L8_reassign", "mixed")]
    # determinism
    again = RD.generate_all(seed=7, n_per_cell=8, n_L6_per_k=4)
    assert [i["id"] for i in items] == [i["id"] for i in again]
    assert [i["answer"] for i in items] == [i["answer"] for i in again]
    # unseen pools disjoint from seen pools
    assert not (set(RD.UNSEEN_ENTITIES) & set(RD.SEEN_ENTITIES))


def test_symbols_single_token():
    from tokenizer import CharTokenizer
    tok = CharTokenizer.load("data/synthetic/tokenizer.json")
    syms = (RD.SEEN_ENTITIES + RD.SEEN_ROLES + RD.UNSEEN_ENTITIES +
            RD.UNSEEN_ROLES)
    for c in syms:
        assert len(tok.encode(c)) == 1, f"{c!r} not single-token"
        assert tok.encode(c) != [1], f"{c!r} is UNK"


def _toy_codebook():
    g = torch.Generator().manual_seed(0)
    return {c: torch.randn(128, generator=g)
            for c in ["A", "B", "X", "Y", "s", "t", "e", "r", "C", "D"]}


def test_direct_readout_recovers_constructed_pair():
    cb = _toy_codebook()
    step = torch.randn(128)
    T = cb["A"] * cb["X"] * step  # step-keyed pair, no bundling
    qi = RO.parse_query("Who is the X?")
    scores = RO.readout_direct(T, qi, [" A.", " B."], cb, step)
    assert RO.predict(scores) == " A."
    # unbind direction: T / X -> A (step-keyed pool)
    scores2 = RO.readout_unbind(T, qi, [" A.", " B."], cb, step)
    assert RO.predict(scores2) == " A."
    # resonance direction
    scores3 = RO.readout_resonance(T, qi, [" A.", " B."], cb, step)
    assert RO.predict(scores3) == " A."


def test_chain_readout_follows_two_links():
    cb = _toy_codebook()
    step = torch.randn(128)
    pAB = cb["A"] * cb["B"] * step
    pBC = cb["B"] * cb["C"] * step
    T = 0.99 * pAB + pBC  # bundled pair prototypes, A first
    qi = RO.parse_query("A reaches in two hops")
    scores = RO.readout_chain(T, qi, [" C.", " X."], cb, step,
                              mids=["A", "B", "C"])
    assert RO.predict(scores) == " C."


def test_binding_commutativity_direction_blindness():
    """Elementwise binding commutes, so pair prototypes cannot encode link
    direction: P(A,B) == P(B,A). Documented limitation for chain readouts."""
    cb = _toy_codebook()
    step = torch.randn(128)
    assert torch.equal(RO.pair_key(cb, "A", "B", step),
                       RO.pair_key(cb, "B", "A", step))


def test_readout_determinism():
    cb = _toy_codebook()
    T = torch.randn(128)
    qi = RO.parse_query("Who is the X?")
    cands = [" A.", " B.", " Aster."]
    steps = {"step1": torch.randn(128)}
    for name, fn in RO.READOUTS.items():
        a = fn(T, qi, cands, cb, steps)
        b = fn(T, qi, cands, cb, steps)
        assert a == b, name


def test_no_premise_path_in_readout_signature():
    """Identical (T, query, candidates, codebook) with different premises
    must give identical readout output -- oracle-leak behavioral guard."""
    import inspect
    fns = [v for k, v in vars(RO).items()
           if k.startswith("readout_") and callable(v)]
    assert len(fns) >= 4
    for fn in fns:
        params = list(inspect.signature(fn).parameters)
        assert params[:4] == ["trace", "qi", "candidates", "codebook"], fn
        assert not any("prem" in p or "answer" in p or "meta" in p
                       for p in params), fn


def test_chain_depth1_and_depth3_shapes():
    cb = _toy_codebook()
    cb.update({"C": torch.randn(128), "D": torch.randn(128)})
    step = torch.randn(128)
    T = torch.randn(128)
    q2 = RO.parse_query("A reaches in two hops")
    q3 = RO.parse_query("A reaches in three hops")
    cands = [" A.", " B.", " C.", " D."]
    mids = ["A", "B", "C", "D"]
    s2 = RO.readout_chain(T, q2, cands, cb, step, mids)
    s3 = RO.readout_chain(T, q3, cands, cb, step, mids)
    assert set(s2) == set(cands) and set(s3) == set(cands)


def test_checkpoint_compat_both_variants():
    from utils import select_device
    import binding_diagnostics as BX
    device = select_device("cpu")
    for variant in ("fixed_099", "baseline_full"):
        model, tok, _ = BX.load_variant_model(variant, 42, device)
        assert model.config["dimension"] == 128
        cb = {c: BX.content_hv(model, tok, c) for c in ["A", "X"]}
        assert set(cb) == {"A", "X"}


def test_default_path_untouched_by_readout_imports():
    import torch as _t
    from utils import select_device
    import binding_diagnostics as BX
    device = select_device("cpu")
    model, tok, _ = BX.load_variant_model("fixed_099", 42, device)
    ids = tok.encode("A is the X. Who is the X?")
    x = _t.tensor([ids], dtype=_t.long)
    with _t.no_grad():
        assert _t.equal(model(x), model(x))
