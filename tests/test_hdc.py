import torch

from hdc import (bind, bundle, permute, unpermute, permute_by_position,
                 cosine_similarity, dot_similarity)


def test_bind_elementwise():
    a = torch.tensor([1.0, 2.0, -3.0])
    b = torch.tensor([2.0, -1.0, 0.5])
    assert torch.allclose(bind(a, b), torch.tensor([2.0, -2.0, -1.5]))
    # differentiable
    a = torch.randn(4, requires_grad=True)
    bind(a, torch.ones(4)).sum().backward()
    assert a.grad is not None and torch.allclose(a.grad, torch.ones(4))


def test_bundle_sum_and_normalize():
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([0.0, 1.0])
    assert torch.allclose(bundle(a, b), torch.tensor([1.0, 1.0]))
    n = bundle(a, b, normalize=True)
    assert torch.allclose(n.norm(), torch.tensor(1.0), atol=1e-5)
    # gradient flows through bundling
    x = torch.randn(3, requires_grad=True)
    bundle(x, torch.ones(3)).sum().backward()
    assert x.grad is not None


def test_permute_deterministic_invertible_differentiable():
    x = torch.arange(8, dtype=torch.float32)
    p = permute(x, shift=3)
    assert torch.allclose(p, torch.tensor([5., 6., 7., 0., 1., 2., 3., 4.]))
    assert torch.allclose(unpermute(p, shift=3), x)
    assert torch.allclose(permute(x, shift=0), x)
    xd = torch.randn(8, requires_grad=True)
    permute(xd, shift=2).sum().backward()
    assert xd.grad is not None and torch.allclose(xd.grad, torch.ones(8))


def test_permute_by_position_shape_and_order():
    x = torch.zeros(1, 4, 8)
    x[0, 0, 0] = 1.0
    x[0, 1, 0] = 1.0
    out = permute_by_position(x, base_shift=1)
    # position 0 unshifted, position 1 rolled by 1 -> one-hot moves
    assert out[0, 0, 0].item() == 1.0
    assert out[0, 1, 1].item() == 1.0


def test_similarity():
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([0.0, 1.0])
    assert abs(cosine_similarity(a, b).item()) < 1e-6
    assert abs(cosine_similarity(a, a).item() - 1.0) < 1e-6
    assert dot_similarity(a, torch.tensor([3.0, 4.0])).item() == 3.0
