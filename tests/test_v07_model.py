"""Tests for the v0.7 directional model (additive; model.py untouched).

Covers: flag validation, byte-identical default path, directional edge
geometry inside the block, structured-memory zero-init equivalence,
gamma=0.99 conditioning, gradient sanity, checkpoint save/load roundtrip
+ old-checkpoint compatibility, and LM training-step smoke.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import HDCLanguageModel, build_model_from_config
from v07_model import (
    HDCBlockV07,
    HDCLanguageModelV07,
    V07_DEFAULTS,
    build_v07_from_config,
)


def _base_cfg():
    return {"model": {"dimension": 128, "context_length": 32, "num_layers": 2,
                      "memory_size": 256, "reasoning_steps": 1,
                      "binding": "elementwise", "bundling": "sum",
                      "positional_encoding": "permutation", "dropout": 0.0,
                      "ablations": {"fixed_decay": 0.99}}}


def test_unknown_flag_rejected():
    try:
        HDCBlockV07(32, 64, v07={"telepathy": True})
    except ValueError:
        return
    raise AssertionError("unknown v07 flag must raise")


def test_default_path_byte_identical_to_base():
    torch.manual_seed(7)
    m0 = HDCLanguageModel(vocab_size=55, dimension=64, context_length=16,
                          num_layers=2, memory_size=64,
                          ablations={"fixed_decay": 0.99})
    m1 = HDCLanguageModelV07(vocab_size=55, dimension=64, context_length=16,
                             num_layers=2, memory_size=64,
                             ablations={"fixed_decay": 0.99})
    m1.load_state_dict(m0.state_dict(), strict=True)
    x = torch.randint(0, 55, (3, 16))
    assert torch.equal(m0(x), m1(x))
    l0, s0 = m0(x, return_diagnostics=True)
    l1, s1 = m1(x, return_diagnostics=True)
    assert torch.equal(l0, l1)
    assert set(s0) == set(s1)


def test_v07_label():
    m = HDCLanguageModelV07(vocab_size=20, dimension=32, context_length=8,
                            num_layers=1, memory_size=32)
    assert m.v07_label() == "base"
    m2 = HDCLanguageModelV07(vocab_size=20, dimension=32, context_length=8,
                            num_layers=1, memory_size=32,
                            v07={"directional_binding": True})
    assert m2.v07_label() == "directional_binding"


def test_directional_block_edges_match_functional():
    import directional_binding as DB
    torch.manual_seed(0)
    blk = HDCBlockV07(64, 64, ablations={"fixed_decay": 0.99},
                      v07={"directional_binding": True})
    p = torch.randn(2, 8, 64)
    assert torch.allclose(blk.bound_sequence(p),
                          DB.edge_sequence(p), atol=1e-5)
    blk_s = HDCBlockV07(64, 64, ablations={"fixed_decay": 0.99},
                        v07={"directional_binding": True,
                             "structured_position": True})
    assert torch.allclose(blk_s.bound_sequence(p),
                          DB.edge_sequence(p, use_slots=True), atol=1e-5)


def test_directional_trace_is_discounted_edge_bundle():
    torch.manual_seed(0)
    blk = HDCBlockV07(64, 64, ablations={"fixed_decay": 0.5},
                      v07={"directional_binding": True})
    blk.eval()
    p = torch.randn(1, 5, 64)
    e = blk.bound_sequence(p)
    s = blk.causal_bundle_trace(p)
    ref = sum(0.5 ** (4 - i) * e[:, i, :] for i in range(5))
    assert torch.allclose(s[:, -1, :], ref, atol=1e-4)


def test_gamma_fixed_099():
    m = build_v07_from_config(
        {"model": dict(_base_cfg()["model"],
                       v07={"directional_binding": True})}, 55)
    for blk in m.blocks:
        assert abs(float(blk.gamma.item()) - 0.99) < 1e-6


def test_structured_memory_zero_init_matches_mlp():
    torch.manual_seed(0)
    blk = HDCBlockV07(64, 64, v07={"structured_memory": True})
    h = torch.randn(2, 6, 64)
    mlp_out = torch.nn.Sequential(*list(blk.memory))  # inner modules
    # memory(h) with zero res_w must equal the bare MLP
    assert torch.allclose(blk.memory(h), mlp_out(h), atol=1e-6)


def test_structured_memory_param_count():
    m = HDCLanguageModelV07(vocab_size=55, dimension=128, context_length=32,
                            num_layers=2, memory_size=256,
                            v07={"directional_binding": True,
                                 "structured_position": True,
                                 "structured_memory": True})
    n = sum(p.numel() for p in m.parameters())
    assert n == 147458 + 256, f"expected 147714, got {n}"
    m_b = HDCLanguageModelV07(vocab_size=55, dimension=128, context_length=32,
                              num_layers=2, memory_size=256,
                              v07={"directional_binding": True})
    assert sum(p.numel() for p in m_b.parameters()) == 147458


def test_forward_finite_all_variants():
    torch.manual_seed(0)
    x = torch.randint(0, 55, (2, 24))
    for flags in ({}, {"directional_binding": True},
                  {"directional_binding": True, "structured_position": True},
                  {"directional_binding": True, "structured_memory": True},
                  {"directional_binding": True, "structured_position": True,
                   "structured_memory": True}):
        m = HDCLanguageModelV07(vocab_size=55, dimension=64, context_length=24,
                                num_layers=2, memory_size=64,
                                ablations={"fixed_decay": 0.99}, v07=flags)
        logits = m(x)
        assert torch.isfinite(logits).all(), flags
        loss = HDCLanguageModel.causal_loss(
            logits, torch.randint(0, 55, (2, 24)))
        assert torch.isfinite(loss).item(), flags


def test_gradients_finite_directional():
    torch.manual_seed(0)
    m = HDCLanguageModelV07(vocab_size=55, dimension=64, context_length=24,
                            num_layers=2, memory_size=64,
                            ablations={"fixed_decay": 0.99},
                            v07={"directional_binding": True,
                                 "structured_position": True,
                                 "structured_memory": True})
    x = torch.randint(0, 55, (2, 24))
    y = torch.randint(0, 55, (2, 24))
    loss = HDCLanguageModel.causal_loss(m(x), y)
    loss.backward()
    for name, p in m.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name


def test_checkpoint_roundtrip_v07(tmp_path):
    from utils import save_checkpoint, load_checkpoint
    torch.manual_seed(0)
    m = HDCLanguageModelV07(vocab_size=55, dimension=64, context_length=24,
                            num_layers=2, memory_size=64,
                            ablations={"fixed_decay": 0.99},
                            v07={"directional_binding": True,
                                 "structured_position": True,
                                 "structured_memory": True})
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    p = str(tmp_path / "ckpt.pt")
    save_checkpoint(p, m, opt, 5, {"model": {}}, None)
    m2 = HDCLanguageModelV07(vocab_size=55, dimension=64, context_length=24,
                             num_layers=2, memory_size=64,
                             ablations={"fixed_decay": 0.99},
                             v07={"directional_binding": True,
                                  "structured_position": True,
                                  "structured_memory": True})
    load_checkpoint(p, m2)
    x = torch.randint(0, 55, (2, 24))
    assert torch.equal(m(x), m2(x))


def test_old_checkpoint_loads_into_unstructured_v07():
    # B/C add no keys: a base state dict must load strictly.
    torch.manual_seed(0)
    m0 = HDCLanguageModel(vocab_size=55, dimension=64, context_length=16,
                          num_layers=2, memory_size=64,
                          ablations={"fixed_decay": 0.99})
    m1 = HDCLanguageModelV07(vocab_size=55, dimension=64, context_length=16,
                             num_layers=2, memory_size=64,
                             ablations={"fixed_decay": 0.99},
                             v07={"directional_binding": True,
                                  "structured_position": True})
    m1.load_state_dict(m0.state_dict(), strict=True)


def test_old_checkpoint_loads_into_structured_v07_nonstrict():
    # D/E add exactly one key per layer: memory.res_w.
    torch.manual_seed(0)
    m0 = HDCLanguageModel(vocab_size=55, dimension=64, context_length=16,
                          num_layers=2, memory_size=64,
                          ablations={"fixed_decay": 0.99})
    m1 = HDCLanguageModelV07(vocab_size=55, dimension=64, context_length=16,
                             num_layers=2, memory_size=64,
                             ablations={"fixed_decay": 0.99},
                             v07={"directional_binding": True,
                                  "structured_memory": True})
    missing, unexpected = m1.load_state_dict(m0.state_dict(), strict=False)
    assert sorted(missing) == ["blocks.0.memory.res_w",
                               "blocks.1.memory.res_w"], missing
    assert unexpected == []


def test_training_step_decreases_loss_smoke():
    torch.manual_seed(0)
    m = HDCLanguageModelV07(vocab_size=55, dimension=64, context_length=24,
                            num_layers=2, memory_size=64,
                            ablations={"fixed_decay": 0.99},
                            v07={"directional_binding": True})
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    x = torch.randint(0, 55, (4, 24))
    y = torch.randint(0, 55, (4, 24))
    losses = []
    for _ in range(5):
        opt.zero_grad()
        loss = HDCLanguageModel.causal_loss(m(x), y)
        losses.append(loss.item())
        loss.backward()
        opt.step()
    assert all(v == v and abs(v) < 1e4 for v in losses)
    assert losses[-1] < losses[0]


def test_build_from_config_v07_flags():
    cfg = _base_cfg()
    cfg["model"]["v07"] = {"directional_binding": True,
                           "structured_memory": True}
    m = build_v07_from_config(cfg, 55)
    assert m.v07_label() == "directional_binding+structured_memory"
    assert all(b.directional for b in m.blocks)
