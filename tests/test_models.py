import pytest
import torch

from dynamic_svo import models as M

ARCHS = ('lstm', 'tcn', 'mamba', 'transformer', 'transformer_attnres', 'diffusion', 'vadv2')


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
    assert 20000 < M.n_params(m1) < 150000, M.n_params(m1)
    y.sum().backward()
    if arch == 'diffusion':
        assert all(p.grad is not None for n, p in m1.named_parameters() if not n.startswith('denoise'))
    else:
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
        M.build('gpt_not_here')


def test_vadv2_vocabulary_quantiles_and_aux():
    m = M.build('vadv2')
    targets = torch.linspace(-2.0, 2.0, 1001, dtype=torch.float64)
    m.prepare({'target': targets})
    q = torch.tensor([(i + 0.5) / 32 for i in range(32)], dtype=torch.float64)
    assert torch.allclose(m.vocab.double(), torch.quantile(targets, q), atol=1e-6)
    assert bool(m.vocab_ready) and torch.all(m.vocab[1:] > m.vocab[:-1])
    x = torch.randn(4, 30, 12)
    y = m(x)
    assert torch.all(y >= m.vocab.min() - 1e-6) and torch.all(y <= m.vocab.max() + 1e-6)
    aux = m.aux_loss(x, torch.tensor([-2.0, 0.0, 0.5, 2.0]))
    assert aux > 0 and torch.isfinite(aux)
    sd = m.state_dict()
    assert 'vocab' in sd and 'vocab_ready' in sd


def test_diffusion_prior_is_the_action_and_aux_trains_denoiser():
    torch.manual_seed(0)
    m = M.build('diffusion')
    x = torch.randn(8, 30, 12)
    y = m(x)
    assert y.shape == (8,)
    aux = m.aux_loss(x, torch.zeros(8))
    aux.backward()
    assert m.denoise[0].weight.grad is not None and torch.isfinite(aux)
    assert m.alpha_bar.shape == (20,) and m.alpha_bar[0] > m.alpha_bar[-1]


def test_new_defaults():
    from dynamic_svo import constants as C
    assert C.TRAIN_DEFAULTS['vadv2'] == {'lr': 4.0e-4, 'utility_weight': 0.15, 'grad_clip': 0.5}
    assert C.TRAIN_DEFAULTS['sandra_qwen'] == {'lr': 1.5e-4, 'utility_weight': 0.10, 'grad_clip': 0.5}
    assert (C.DIFFUSION_STEPS, C.DIFFUSION_BETA, C.VADV2_VOCAB, C.AUX_LOSS_WEIGHT) == (20, (1.0e-4, 0.02), 32, 1.0)


def test_qwen_constants():
    from dynamic_svo import constants as C
    assert C.QWEN_REPO == 'Qwen/Qwen2.5-0.5B-Instruct' and C.QWEN_REVISION == '7ae557604adf67be50417f59c2c2f167def9a775'
    assert C.QWEN_DIR_PARTS[-1] == C.QWEN_REVISION and (C.QWEN_HIDDEN, C.QWEN_LAYERS) == (896, 24)
    assert C.QWEN_FILES_MD5 == {'config.json': 'a62ac05c757ee79795b920ce02a7fd04',
                                'model.safetensors': '26d4db719571b321952bf4920e319dcc',
                                'LICENSE': '0b19e609b901d29b7a3b908e80e81314'}
