"""Tests for the v0.3 intelligence-diagnostics instrumentation.

Covers: diagnostic hooks, logit preservation, determinism, stage
extraction, intervention correctness, no parameter/gradient changes,
checkpoint compatibility, probe train/eval separation, causality in
staged mode, and diagnostics-data determinism.
"""

import math

import pytest
import torch

from model import DIAGNOSTIC_STAGES, HDCLanguageModel
from utils import count_parameters


def tiny(vocab=24, dim=32, ctx=16, layers=1):
    torch.manual_seed(0)
    return HDCLanguageModel(vocab_size=vocab, dimension=dim,
                            context_length=ctx, num_layers=layers,
                            memory_size=64)


def test_diagnostic_stage_keys_and_shapes():
    m = tiny(layers=2)
    m.eval()
    x = torch.randint(0, 24, (2, 16))
    with torch.no_grad():
        logits, stages = m(x, return_diagnostics=True)
    assert logits.shape == (2, 16, 24)
    assert stages["logits"].shape == (2, 16, 24)
    for key in ("token_hv", "final_normed",
                "block0.position_hv", "block0.bound_hv", "block0.trace",
                "block0.trace_norm", "block0.memory_input",
                "block0.memory_output", "block0.residual",
                "block1.trace", "block1.residual"):
        assert key in stages, f"missing stage {key}"
        assert stages[key].shape == (2, 16, 32), (key, stages[key].shape)
    assert set(DIAGNOSTIC_STAGES) >= {"token_hv", "trace", "memory_output",
                                     "residual", "logits"}


def test_diagnostics_preserve_logits_exactly():
    m = tiny(layers=2)
    m.eval()
    x = torch.randint(0, 24, (2, 16))
    with torch.no_grad():
        ref = m(x)
        got, _ = m(x, return_diagnostics=True)
        got2, _ = m(x, return_diagnostics=True, interventions={})
    assert torch.equal(ref, got)
    assert torch.equal(ref, got2)


def test_diagnostics_deterministic():
    m = tiny()
    m.eval()
    x = torch.randint(0, 24, (1, 16))
    with torch.no_grad():
        _, s1 = m(x, return_diagnostics=True)
        _, s2 = m(x, return_diagnostics=True)
    for k in s1:
        assert torch.equal(s1[k], s2[k]), f"nondeterministic stage {k}"


def test_token_hv_extraction_correct():
    m = tiny()
    m.eval()
    x = torch.randint(0, 24, (1, 16))
    with torch.no_grad():
        _, stages = m(x, return_diagnostics=True)
    expected = m.token_hv(x) * math.sqrt(32)
    assert torch.equal(stages["token_hv"], expected.detach())


def test_noop_intervention_preserves_logits():
    m = tiny()
    m.eval()
    x = torch.randint(0, 24, (1, 16))
    with torch.no_grad():
        ref = m(x)
        iv = {"block0.trace": lambda old: old.clone()}
        got, _ = m(x, return_diagnostics=True, interventions=iv)
    assert torch.equal(ref, got)


def test_zero_memory_intervention_changes_output():
    m = tiny()
    m.eval()
    x = torch.randint(0, 24, (1, 16))
    with torch.no_grad():
        ref = m(x)
        got, _ = m(x, return_diagnostics=True,
                    interventions={"block0.memory_output":
                                   lambda old: torch.zeros_like(old)})
    assert not torch.equal(ref, got)


def test_bound_override_flows_into_trace():
    m = tiny()
    m.eval()
    x = torch.randint(0, 24, (1, 16))
    with torch.no_grad():
        _, base = m(x, return_diagnostics=True)
        zero = {"block0.bound_hv": lambda old: torch.zeros_like(old)}
        _, iv = m(x, return_diagnostics=True, interventions=zero)
    # zeroing bound vectors must change the trace (recurrence honors it)
    assert not torch.equal(base["block0.trace"], iv["block0.trace"])


def test_no_new_parameters_or_grads():
    m = tiny(layers=2)
    total, trainable = count_parameters(m)
    assert total == trainable > 0
    x = torch.randint(0, 24, (1, 16))
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    opt.zero_grad()
    loss = HDCLanguageModel.causal_loss(m(x), x)
    loss.backward()
    grads = [p for p in m.parameters() if p.grad is not None]
    assert len(grads) == len(list(m.parameters()))
    # staged forward adds no parameters: state dict keys unchanged shape
    keys = sorted(m.state_dict().keys())
    assert not any("diagnostic" in k for k in keys)
    assert not any("rand_pos" in k for k in keys)


def test_staged_mode_causal():
    m = tiny()
    m.eval()
    x = torch.randint(0, 24, (1, 16))
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % 24
    with torch.no_grad():
        _, s1 = m(x, return_diagnostics=True)
        _, s2 = m(x2, return_diagnostics=True)
    assert torch.equal(s1["logits"][:, :-1, :], s2["logits"][:, :-1, :])


def test_checkpoint_compatibility_v02():
    import os
    ckpt_path = os.path.join("experiments", "results",
                             "full_hdc_baseline_seed42", "checkpoint.pt")
    if not os.path.exists(ckpt_path):
        pytest.skip("v0.2 full checkpoint not present")
    import yaml
    from model import build_model_from_config
    from tokenizer import CharTokenizer
    from utils import load_checkpoint
    cfg = yaml.safe_load(open(os.path.join(
        "experiments", "results", "full_hdc_baseline_seed42",
        "config.yaml"), encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tok = CharTokenizer.load(ckpt.get("tokenizer_path"))
    m = build_model_from_config(cfg, tok.vocab_size)
    load_checkpoint(ckpt_path, m)  # must load without missing/unexpected keys
    m.eval()
    x = torch.tensor([tok.encode("Aster is connected to Brin.")])
    with torch.no_grad():
        a = m(x)
        b, _ = m(x, return_diagnostics=True)
    assert torch.equal(a, b)


def test_probe_separation_guard():
    from probes import check_disjoint
    check_disjoint([0, 2], [1, 3])
    with pytest.raises(ValueError):
        check_disjoint([0, 1], [1, 2])


def test_stratified_split_covers_classes():
    import sys
    sys.path.insert(0, ".")
    from run_diagnostics import split_stratified
    labels = ["a", "b", "c", "a", "b", "c", "a", "b"]
    tr, te = split_stratified(labels)
    assert set(labels[i] for i in tr) == {"a", "b", "c"}
    assert set(labels[i] for i in te) == {"a", "b", "c"}
    assert not set(tr) & set(te)


def test_probe_accuracy_bounds():
    import torch as _t
    from probes import (centroid_nn_accuracy, ridge_probe_accuracy,
                        cosine_nn_accuracy, pairwise_discrimination)
    torch.manual_seed(0)
    X = torch.randn(30, 16)
    y = torch.randint(0, 3, (30,))
    for r in (centroid_nn_accuracy(X[:20], y[:20], X[20:], y[20:]),
              ridge_probe_accuracy(X[:20], y[:20], X[20:], y[20:]),
              cosine_nn_accuracy(X, y)):
        assert 0.0 <= r["accuracy"] <= 1.0
    d = pairwise_discrimination(X, y.tolist())
    assert d["auc_pairwise"] is None or 0.0 <= d["auc_pairwise"] <= 1.0


def test_intervention_record_schema():
    from tokenizer import CharTokenizer
    import interventions as IV
    torch.manual_seed(0)
    tok = CharTokenizer.train("Aster is here. Brin is here. Who is here? Dome.")
    m = HDCLanguageModel(vocab_size=tok.vocab_size, dimension=16,
                         context_length=32, num_layers=1, memory_size=32)
    item = {"id": "t", "premises": ["Aster is here."], "query": "Who is here?",
            "candidates": [" Aster.", " Brin."], "answer": " Aster."}
    rec = IV.run_intervention(m, tok, item,
                              IV.zero_stage("block0.memory_output"),
                              torch.device("cpu"))
    for k in ("original_prediction", "changed_prediction", "switched",
              "base_scores", "intervened_scores", "nll_delta",
              "correct_before", "correct_after", "stage", "answer"):
        assert k in rec, f"missing {k}"
    assert isinstance(rec["switched"], bool)


def test_diagnostics_data_deterministic_and_schemas():
    import diagnostics_data as DD
    a = DD.generate_all(7)
    b = DD.generate_all(7)
    assert a == b
    assert DD.generate_all(7) != DD.generate_all(8)
    suites = {it["suite"] for it in a}
    assert suites == {"token_identity", "binding", "order", "recency",
                      "relation", "compositional", "multihop"}
    for it in a:
        assert it["answer"] in it["candidates"]
        assert isinstance(it["premises"], list) and it["premises"]
        assert "metadata" in it and "entities" in it["metadata"]
    # minimal pairs share pair_id and are consecutive
    by_id = {}
    for it in a:
        pid = it["metadata"].get("pair_id")
        if pid:
            by_id.setdefault(pid, []).append(it["id"])
    assert any(len(v) == 2 for v in by_id.values())


def test_preservation_metrics_bounds():
    import torch as _t
    from preservation import (pairwise_cosine, pairwise_euclidean,
                              retrieval_accuracy, separability)
    torch.manual_seed(0)
    A, B = torch.randn(8, 16), torch.randn(8, 16)
    assert ((pairwise_cosine(A, B) <= 1.0).all())
    assert ((pairwise_euclidean(A, B) >= 0.0).all())
    r = retrieval_accuracy(A, A)
    assert r["accuracy"] == 1.0
    s = separability(_t.cat([A, B]), [0] * 8 + [1] * 8)
    assert s["separability_ratio"] >= 0.0
