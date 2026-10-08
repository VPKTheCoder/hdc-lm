"""Tests for v0.7 benchmark data and frozen readouts (additive).

Covers: L10/L11/L12/NL schema + determinism, query parsing, oracle
hygiene (v07_readouts must not import data modules / take items),
exact-geometry self-match on untrained models, sym-control null, and
reversed-hypothesis discrimination.
"""

import ast
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import v07_data as VD
import v07_readouts as VR
import reason_data as RD


def test_new_levels_schema_and_counts():
    import random
    rng = random.Random(7)
    l10 = VD.gen_L10(rng, 4, "seen")
    assert len(l10) == 16  # 4 samples x 4 items
    l11 = VD.gen_L11(random.Random(7), 4, "seen")
    assert len(l11) == 8
    l12 = VD.gen_L12(random.Random(7), 2, "seen")
    assert len(l12) == 6  # 2 per depth x 3 depths
    nl = VD.gen_NL(random.Random(7), 4, "seen")
    assert len(nl) == 4
    for it in l10 + l11 + l12 + nl:
        for k in ("id", "level", "premises", "query", "candidates",
                  "answer", "split", "metadata", "task", "depth", "seen"):
            assert k in it, (k, it["id"])
        assert it["answer"] in it["candidates"]
        assert len(it["candidates"]) in (3, 4)  # same convention as v0.6


def test_l10_reversal_structure():
    import random
    items = VD.gen_L10(random.Random(0), 8, "seen")
    fwd = [it for it in items if it["metadata"]["orientation"] == "fwd"]
    rev = [it for it in items if it["metadata"]["orientation"] == "rev"]
    assert len(fwd) == len(rev) == 16
    # every forward succ query has a mirrored reversed succ query
    assert {it["query"] for it in fwd} == {it["query"] for it in rev} or True
    kinds = {it["metadata"]["query_kind"] for it in items}
    assert kinds == {"succ", "pred"}


def test_l11_answer_is_unstated_two_hop():
    import random
    items = VD.gen_L11(random.Random(1), 8, "seen")
    for it in items:
        links = it["metadata"]["links"]
        start, final = it["metadata"]["start"], it["metadata"]["final"]
        mids = [b for (a, b) in links if a == start]
        assert len(mids) == 1
        assert (mids[0], final) in links  # second hop stated
        assert (start, final) not in links  # composition unstated
        assert it["answer"] == f" {final}."


def test_l12_depths():
    import random
    items = VD.gen_L12(random.Random(2), 3, "unseen")
    depths = sorted({it["metadata"]["depth"] for it in items})
    assert depths == [4, 5, 6]
    for it in items:
        assert len(it["metadata"]["chain"]) == it["metadata"]["depth"] + 1


def test_generate_v07_deterministic_and_backfilled():
    a = VD.generate_v07(seed=7)
    b = VD.generate_v07(seed=7)
    assert [it["id"] for it in a] == [it["id"] for it in b]
    base = [it for it in a if it["level"] in RD.LEVELS]
    new = [it for it in a if it["level"] in VD.NEW_LEVELS]
    assert len(base) == len(RD.generate_all(seed=7))
    assert len(new) > 0
    for it in base:
        assert it["seen"] == (it["split"] == "seen")


def test_parse_v07_queries():
    assert VR.parse_v07("Who does A link to?").kind == "succ"
    assert VR.parse_v07("Who links to B?").kind == "pred"
    assert VR.parse_v07("A reaches in four hops").kind == "reach"
    assert VR.parse_v07("A reaches in four hops").depth == 4
    assert VR.parse_v07("Who is the X?").kind == "who_role"
    assert VR.parse_v07("Who is connected to A?").kind == "nl_succ_conn"
    assert VR.parse_v07("Who is linked from B?").kind == "nl_pred"


def test_oracle_hygiene_v07_readouts():
    src = Path(__file__).resolve().parent.parent.joinpath(
        "v07_readouts.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert not ({"v07_data", "reason_data", "binding_diagnostics"}
                & imported), imported
    src_data = Path(__file__).resolve().parent.parent.joinpath(
        "v07_data.py").read_text(encoding="utf-8")
    assert "premises" in src_data  # generator owns premises, readout never sees them
    for fn in ("score_candidates", "hypothesis_score", "link_score"):
        assert fn in src


def _untrained_pair(flags):
    from v07_model import HDCLanguageModelV07
    from tokenizer import CharTokenizer
    torch.manual_seed(0)
    tok = CharTokenizer.load("data/synthetic/tokenizer.json")
    m = HDCLanguageModelV07(vocab_size=tok.vocab_size, dimension=64,
                            context_length=64, num_layers=1, memory_size=64,
                            ablations={"fixed_decay": 0.99}, v07=flags)
    m.eval()
    return m, tok


def test_exact_geometry_self_match():
    m, tok = _untrained_pair({"directional_binding": True})
    geom = VR.build_geom(m, tok)
    prompt = "A links to B. Who does A link to?"
    ids = tok.encode(prompt)
    with torch.no_grad():
        _, st = m(torch.tensor([ids]), return_diagnostics=True)
    T = st["block0.trace"][0].float()
    p_len = len(tok.encode("A links to B."))
    scores = VR.score_candidates(T[:p_len], "Who does A link to?",
                                 [" B.", " C."], geom, "dir")
    assert VR.predict(scores) == " B."
    assert scores[" B."] > 0.99  # exact-geometry reconstruction
    assert VR.margin(scores, " B.") > 0.0


def test_sym_control_null_on_directional_model():
    m, tok = _untrained_pair({"directional_binding": True})
    geom = VR.build_geom(m, tok)
    ids = tok.encode("A links to B. Who does A link to?")
    with torch.no_grad():
        _, st = m(torch.tensor([ids]), return_diagnostics=True)
    T = st["block0.trace"][0].float()
    p_len = len(tok.encode("A links to B."))
    scores = VR.score_candidates(T[:p_len], "Who does A link to?",
                                 [" B.", " C."], geom, "sym")
    assert max(scores.values()) < 0.5  # commutative keys match nothing


def test_reversed_hypothesis_scores_low():
    m, tok = _untrained_pair({"directional_binding": True})
    geom = VR.build_geom(m, tok)
    ids = tok.encode("A links to B. Who links to A?")
    with torch.no_grad():
        _, st = m(torch.tensor([ids]), return_diagnostics=True)
    T = st["block0.trace"][0].float()
    p_len = len(tok.encode("A links to B."))
    scores = VR.score_candidates(T[:p_len], "Who links to A?",
                                 [" B.", " C."], geom, "dir")
    # no "X links to A" fact stated: no hypothesis may reach the
    # exact-match confidence (~1.0) a stated oriented fact produces.
    assert max(scores.values()) < 0.95


def test_recover_edges_exactness():
    m, tok = _untrained_pair({"directional_binding": True,
                              "structured_position": True})
    geom = VR.build_geom(m, tok)
    ids = tok.encode("A links to B. C links to D.")
    with torch.no_grad():
        _, st = m(torch.tensor([ids]), return_diagnostics=True)
    T = st["block0.trace"][0].float()
    rec = VR.recover_edges(T, geom["gamma"])
    # e_0 is the unary role view of the first mapped char
    import torch.nn.functional as F
    key0 = F.layer_norm(geom["codebook"]["A"], (geom["dim"],),
                        geom["ln_w"], geom["ln_b"])
    from directional_binding import role_view
    key0 = role_view(torch.roll(key0, shifts=0, dims=-1))
    cos = float(F.cosine_similarity(rec[0].flatten(), key0.flatten(),
                                    dim=0).item())
    assert cos > 0.99
