import glob

import pytest
import torch
import yaml

from model import ABLATION_DEFAULTS, HDCLanguageModel, build_model_from_config
from utils import count_parameters

ALL_VARIANTS = [{}, {"no_binding": True}, {"no_permutation": True},
                {"no_recurrence": True}, {"fixed_decay": 0.5},
                {"fixed_decay": 0.9}, {"fixed_decay": 0.99},
                {"frozen_embeddings": True}, {"randomized_positions": True},
                {"constrained_decay": True}, {"adaptive_decay": True},
                {"context_path": True}]


def tiny(ab):
    return HDCLanguageModel(vocab_size=24, dimension=32, context_length=16,
                            num_layers=1, memory_size=64, ablations=ab,
                            frozen_embeddings=ab.get("frozen_embeddings", False))


def test_all_ablation_configs_load_and_build():
    paths = sorted(glob.glob("configs/ablations/*.yaml"))
    # 9 v0.2 configs + 3 v0.4 memory-horizon configs.
    assert len(paths) == 12, f"expected 12 ablation configs, got {len(paths)}"
    for p in paths:
        cfg = yaml.safe_load(open(p, encoding="utf-8"))
        assert set(cfg["model"]["ablations"]) == set(ABLATION_DEFAULTS)
        m = build_model_from_config(cfg, vocab_size=40)
        if cfg["experiment"]["ablation"] == "full":
            assert m.ablation_label() == "full"
        else:
            assert m.ablation_label() != "full"
        if "v04_" in p:
            total, trainable = count_parameters(m)
            assert total == trainable  # no frozen params in v0.4 variants


def test_full_label():
    assert tiny({}).ablation_label() == "full"


@pytest.mark.parametrize("ab", ALL_VARIANTS)
def test_variant_forward_loss_backward(ab):
    torch.manual_seed(0)
    m = tiny(ab)
    m.train()
    x = torch.randint(0, 24, (2, 16))
    logits = m(x)
    assert logits.shape == (2, 16, 24)
    loss = HDCLanguageModel.causal_loss(m(x), x)
    assert torch.isfinite(loss)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    opt.zero_grad()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.parameters() if p.requires_grad)
    opt.step()


@pytest.mark.parametrize("ab", ALL_VARIANTS)
def test_causal_across_variants(ab):
    torch.manual_seed(1)
    m = tiny(ab)
    m.eval()
    x = torch.randint(0, 24, (1, 16))
    with torch.no_grad():
        before = m(x)[:, :-1, :]
        x2 = x.clone()
        x2[0, -1] = (x2[0, -1] + 1) % 24
        after = m(x2)[:, :-1, :]
    assert torch.equal(before, after), f"future leakage with {ab}"


@pytest.mark.parametrize("decay", [0.5, 0.9, 0.99])
def test_fixed_decay_behavior(decay):
    m = tiny({"fixed_decay": decay})
    assert abs(m.blocks[0].gamma.item() - decay) < 1e-6
    assert not m.blocks[0].logit_decay.requires_grad
    # learned baseline stays learnable at 0.5 init
    base = tiny({})
    assert base.blocks[0].logit_decay.requires_grad
    assert abs(base.blocks[0].gamma.item() - 0.5) < 1e-6


def test_frozen_embeddings():
    m = tiny({"frozen_embeddings": True})
    assert not m.token_hv.weight.requires_grad
    total, trainable = count_parameters(m)
    assert trainable < total
    m2 = tiny({})
    assert m2.token_hv.weight.requires_grad


def test_randomized_positions_reproducible():
    torch.manual_seed(0)
    a = tiny({"randomized_positions": True})
    torch.manual_seed(0)
    b = tiny({"randomized_positions": True})
    assert torch.equal(a.blocks[0].rand_pos, b.blocks[0].rand_pos)
    x = torch.randint(0, 24, (1, 16))
    a.eval()
    b.eval()
    with torch.no_grad():
        assert torch.equal(a(x), b(x))


def test_variants_behaviorally_differ_from_full():
    """Regression: ablation flags must actually change the forward pass."""
    torch.manual_seed(0)
    ref = tiny({})
    x = torch.randint(0, 24, (1, 16))
    ref.eval()
    with torch.no_grad():
        y_ref = ref(x)
    for ab in ({"no_binding": True}, {"no_permutation": True},
               {"no_recurrence": True}, {"fixed_decay": 0.9},
               {"randomized_positions": True}):
        torch.manual_seed(0)
        m = tiny(ab)
        m.eval()
        with torch.no_grad():
            y = m(x)
        assert not torch.equal(y, y_ref), f"{ab} has no behavioral effect"
    # fixed_decay=0.5 equals learned init gamma=sigmoid(0)=0.5 at init: same output
    torch.manual_seed(0)
    m05 = tiny({"fixed_decay": 0.5})
    m05.eval()
    with torch.no_grad():
        assert torch.equal(m05(x), y_ref)


def test_invalid_ablation_combos_raise():
    with pytest.raises(ValueError):
        tiny({"no_permutation": True, "randomized_positions": True})
    with pytest.raises(ValueError):
        tiny({"fixed_decay": 1.5})


def test_param_count_differences_documented():
    base_t, base_tr = count_parameters(tiny({}))
    fd_t, fd_tr = count_parameters(tiny({"fixed_decay": 0.9}))
    assert fd_t == base_t and fd_tr == base_t - 1  # frozen decay param
    fr_t, fr_tr = count_parameters(tiny({"frozen_embeddings": True}))
    assert fr_t == base_t and fr_tr == base_t - 24 * 32
    # v0.4 (single-layer tiny): constrained +0, adaptive/context +1 each.
    c_t, c_tr = count_parameters(tiny({"constrained_decay": True}))
    assert (c_t, c_tr) == (base_t, base_tr)
    d_t, d_tr = count_parameters(tiny({"adaptive_decay": True}))
    assert (d_t, d_tr) == (base_t + 1, base_tr + 1)
    e_t, e_tr = count_parameters(tiny({"context_path": True}))
    assert (e_t, e_tr) == (base_t + 1, base_tr + 1)
