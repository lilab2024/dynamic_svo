import os

import pytest
import torch

from dynamic_svo import constants as C
from dynamic_svo import features as FT
from dynamic_svo import models as M

transformers = pytest.importorskip('transformers')


def _tiny():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                   num_key_value_heads=1, vocab_size=16, max_position_embeddings=64)
    return transformers.Qwen2Model(cfg)


def test_constants():
    assert C.SANDRA_DECISIONS == (-3.0, -1.0, 0.0, 1.0, 2.0)
    assert C.LLM_REFRESH_STEPS == 10


def test_backbone_md5_checked_before_loading(tmp_path):
    for f in C.QWEN_FILES_MD5:
        (tmp_path / f).write_bytes(b'not the real file')
    with pytest.raises(ValueError):
        M.load_qwen_backbone(str(tmp_path))


@pytest.mark.parametrize('arch', ['qwen', 'sandra_qwen'])
def test_frozen_backbone_trainable_parts_and_save_state(arch):
    m = M.build(arch, backbone=_tiny())
    x = torch.randn(3, 30, 12)
    y = m(x)
    assert y.shape == (3,)
    assert all(not p.requires_grad for p in m.backbone.parameters())
    n_train = M.n_params(m)
    assert 0 < n_train < 50000
    y.sum().backward()
    assert m.proj.weight.grad is not None and m.proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in m.backbone.parameters())
    sd = m.save_state()
    assert sd and not any(k.startswith('backbone.') for k in sd)
    m.train()
    assert not m.backbone.training


def test_backbone_read_every_ten_steps():
    m = M.build('qwen', backbone=_tiny())
    calls = []
    orig = m.encode

    def counting(h):
        calls.append(1)
        return orig(h)

    m.encode = counting
    h = torch.randn(2, 30, 12)
    for k in range(23):
        m.act(h + 0.01 * k, k)
    assert len(calls) == 3
    m(h)
    assert len(calls) == 4


def test_sandra_output_range_and_aux():
    m = M.build('sandra_qwen', backbone=_tiny())
    x = torch.randn(4, 30, 12)
    y = m(x)
    assert torch.all(y >= -3.0 - 1e-6) and torch.all(y <= 2.0 + 1e-6)
    aux = m.aux_loss(x, torch.tensor([-3.5, -0.4, 0.6, 2.4]))
    assert torch.isfinite(aux) and aux > 0
    assert torch.equal(m.decisions, torch.tensor(C.SANDRA_DECISIONS))


def test_history_policy_passes_step_to_act():
    seen = []

    class Fake(torch.nn.Module):
        def act(self, h, step):
            seen.append(step)
            return torch.zeros(h.shape[0])

    pol = FT.HistoryPolicy(Fake(), torch.zeros(1, 30, 12))
    v = torch.ones(1, 6)
    g = torch.full((1, 6), 20.0)
    for k in range(3):
        pol({'step': k, 'v': v, 'gap': g, 'v_prev': v})
    assert seen == [0, 1, 2]


def test_training_with_tiny_backbone_keeps_backbone_fixed():
    import test_training as TT
    from dynamic_svo import samples as SM
    from dynamic_svo import train as TR
    s = SM.build(TT._loader, TT._params(), experiments=('A',), intervals=TT.SMALL)
    bb = _tiny()
    before = {k: v.clone() for k, v in bb.state_dict().items()}
    for arch in ('qwen', 'sandra_qwen'):
        m, info = TR.train(s, arch, 'V4', seed=1, steps=2, batch=4, model_kwargs={'backbone': bb})
        assert not info['diverged']
    assert all(torch.equal(before[k], v) for k, v in bb.state_dict().items())


def test_model_state_helper():
    from dynamic_svo import runs as RN
    m = M.build('qwen', backbone=_tiny())
    assert not any(k.startswith('backbone.') for k in RN.model_state(m))
    l = M.build('lstm')
    assert set(RN.model_state(l)) == set(l.state_dict())
