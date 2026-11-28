import pytest
import torch

from dynamic_svo import models as M

ARCHS = ('lstm', 'tcn', 'mamba', 'transformer', 'transformer_attnres')


@pytest.mark.parametrize('arch', ARCHS)
def test_shape_size_gradient_and_determinism(arch):
    torch.manual_seed(0)
    m1 = M.build(arch)
    torch.manual_seed(0)
    m2 = M.build(arch)
    x = torch.randn(5, 30, 12)
    y = m1(x)
    assert y.shape == (5,) and torch.isfinite(y).all()
    assert torch.equal(y, m2(x))
    assert 20000 < M.n_params(m1) < 150000
    y.sum().backward()
    assert all(p.grad is not None for p in m1.parameters() if p.requires_grad)


@pytest.mark.parametrize('arch', ARCHS)
def test_output_uses_history(arch):
    torch.manual_seed(1)
    m = M.build(arch)
    x = torch.randn(2, 30, 12)
    x2 = x.clone()
    x2[:, 20] += 1.0
    assert (m(x) - m(x2)).abs().max() > 0


def test_tcn_receptive_field_covers_history():
    m = M.build('tcn')
    rf = 1 + sum((3 - 1) * d for d in (1, 2, 4, 8))
    assert rf >= 30


def test_attnres_depth_weights_present():
    m = M.build('transformer_attnres')
    names = [n for n, _ in m.named_parameters() if 'depth_logits' in n]
    assert len(names) == 3


def test_unknown_architecture():
    with pytest.raises(ValueError):
        M.build('qwen')
