import math

import numpy as np
import pandas as pd
import pytest
import torch

from dynamic_svo import constants as C
from dynamic_svo import data as D
from dynamic_svo import diffsim as T
from dynamic_svo import features as FT
from dynamic_svo import models as M
from dynamic_svo import samples as SM
from dynamic_svo import train as TR

P = {'v0': 12.0, 'T': 1.2, 's0': 2.0, 'a': 1.5, 'b': 2.0}
SMALL = {'A': (30.0, 45.0)}


def _loader(exp, n=8):
    rows = []
    t = np.arange(300, 450)
    for j in range(n):
        vid = '%02d' % (j + 1)
        v = 6.0 + 0.8 * np.sin(2 * np.pi * (t * 0.1) / 15.0 + j * 0.7)
        x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.1)]) + 1000.0 - 20.0 * j
        for i, k in enumerate(t):
            rows.append({'veh_id': vid, 'leader_id': '%02d' % ((j - 1) % n + 1), 'length': 5.0, 'step': int(k),
                         'cam_distance': x[i], 'cam_velocity': v[i], 'cam_leader_gap': 15.0 + 0.3 * np.sin(i / 9.0 + j)})
    return pd.DataFrame(rows)


def _params():
    return {'%02d|%s' % (j, r): {'params': dict(P)} for j in range(1, 9) for r in ('I', 'II')}


@pytest.fixture(scope='module')
def samples():
    return SM.build(_loader, _params(), experiments=('A',), intervals=SMALL)


def test_constants():
    assert (C.HISTORY_STEPS, C.SAMPLE_STRIDE_STEPS, C.TRAIN_FOLLOWERS) == (30, 10, 2)
    assert (C.TRAIN_STEPS, C.TRAIN_BATCH, C.N_FEATURES, C.LLM_REFRESH_STEPS) == (5000, 32, 12, 10)
    assert C.FEATURE_SCALE == {'speed': 10.0, 'gap': 20.0, 'accel': 3.0}
    assert C.TRAIN_DEFAULTS['lstm'] == {'lr': 5.0e-4, 'utility_weight': 0.10, 'grad_clip': 1.0}
    assert set(C.TRAIN_DEFAULTS) == {'lstm', 'tcn', 'mamba', 'transformer', 'transformer_attnres', 'diffusion', 'qwen', 'vadv2', 'sandra_qwen'}


def test_step_features_layout_and_scaling():
    v = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    gap = torch.tensor([[float('inf'), 10.0, 20.0, 30.0, 40.0, 50.0]])
    vp = torch.tensor([[1.0, 2.0, 3.0, 3.7, 5.0, 6.0]])
    f = FT.step_features(v, gap, vp)
    assert f.shape == (1, 12)
    assert torch.allclose(f, torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.5, 1.0, 1.5, 2.0, 2.5, 1.0]]))


def test_samples_count_targets_and_frames(samples):
    assert samples['hist'].shape == (7 * 8, 30, 12)
    assert samples['lead_x'].shape == (56, 3, 51) and samples['x0'].shape == (56, 3) and samples['idm'].shape == (56, 2, 5)
    assert sorted(set(m[2] for m in samples['meta'])) == [330, 340, 350, 360, 370, 380, 390]
    df = _loader('A')
    e, ego, k0 = samples['meta'][0]
    me = df[df['veh_id'] == ego].set_index('step')['cam_velocity']
    assert math.isclose(float(samples['target'][0]), (me[k0 + 1] - me[k0]) / 0.1, rel_tol=1e-12)
    g0 = samples['lead_x'][:, 2, 0] - samples['lengths'][:, 2] - samples['x0'][:, 0]
    i = 0
    gap_ego = df[(df['veh_id'] == ego) & (df['step'] == k0)]['cam_leader_gap'].iloc[0]
    assert math.isclose(float(g0[i]), gap_ego, rel_tol=1e-12)
    assert math.isclose(float(samples['hist'][0, -1, 3]), me[k0] / 10.0, rel_tol=1e-12)


def test_samples_refuse_test_set_before_loading():
    def loader(exp):
        raise AssertionError('must not load')

    for e in C.TEST_SET:
        with pytest.raises(D.LockedTestSetError):
            SM.build(loader, _params(), experiments=(e,))


def test_history_policy_rolls_buffer():
    seen = []

    class Rec(torch.nn.Module):
        def forward(self, h):
            seen.append(h.clone())
            return torch.zeros(h.shape[0])

    h0 = torch.zeros(2, 30, 12)
    pol = FT.HistoryPolicy(Rec(), h0)
    v = torch.ones(2, 6)
    gap = torch.full((2, 6), 20.0)
    pol({'step': 0, 'v': v, 'gap': gap, 'v_prev': v})
    pol({'step': 1, 'v': 2 * v, 'gap': gap, 'v_prev': v})
    assert torch.equal(seen[0], h0)
    assert torch.allclose(seen[1][:, -1, 0], torch.full((2,), 0.2)) and torch.equal(seen[1][:, :-1], h0[:, 1:])


def test_lstm_shape_and_size():
    m = M.build('lstm')
    assert m(torch.zeros(4, 30, 12)).shape == (4,)
    assert 30000 < M.n_params(m) < 100000
    with pytest.raises(ValueError):
        M.build('mamba_not_yet')


def test_training_runs_changes_params_and_is_deterministic(samples):
    torch.set_num_threads(1)
    m1, info1 = TR.train(samples, 'lstm', 'V4', seed=3, steps=3, batch=4)
    m2, info2 = TR.train(samples, 'lstm', 'V4', seed=3, steps=3, batch=4)
    assert not info1['diverged'] and info1['utility_weight_used'] == 0.10
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)
    m0 = M.build('lstm')
    TR.seed_all(3)
    m0 = M.build('lstm')
    changed = any(not torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))
    assert changed
    assert all(math.isfinite(r['loss']) for r in info1['history'])


def test_v0_never_rolls_out(samples, monkeypatch):
    def boom(*a, **k):
        raise AssertionError('rollout must not run for V0')

    monkeypatch.setattr(T, 'rollout', boom)
    _, info = TR.train(samples, 'lstm', 'V0', seed=1, steps=2, batch=4)
    assert info['utility_weight_used'] == 0.0


def test_missing_defaults_refused(samples):
    with pytest.raises(ValueError):
        TR.train(samples, 'lstm', 'V4', seed=1, steps=1, batch=2, hyper={'lr': None, 'utility_weight': 0.1, 'grad_clip': 0.5})


def test_follower_gradient_nonzero(samples):
    m = M.build('lstm').to(torch.float32)
    assert TR.follower_gradient_norm(m, samples, 'V4', n=4) > 0


def test_vadv2_vocabulary_built_from_training_targets(samples):
    m, info = TR.train(samples, 'vadv2', 'V4', seed=2, steps=2, batch=4)
    assert bool(m.vocab_ready)
    q = torch.tensor([(i + 0.5) / 32 for i in range(32)], dtype=torch.float64)
    assert torch.allclose(m.vocab.double(), torch.quantile(samples['target'], q), atol=1e-5)
    assert info['history'][-1]['aux'] > 0


def test_diffusion_trains_with_aux_loss(samples):
    m, info = TR.train(samples, 'diffusion', 'V2', seed=2, steps=2, batch=4)
    r = info['history'][-1]
    assert not info['diverged'] and r['aux'] > 0
    assert math.isclose(r['loss'], r['imit'] + 0.15 * r['util'] + 1.0 * r['aux'], rel_tol=1e-5)


def test_timing_fields_recorded(samples):
    _, info = TR.train(samples, 'lstm', 'V0', seed=1, steps=3, batch=4)
    assert info['sec_per_step'] is not None and info['sec_per_step'] > 0
    assert info['peak_mem_mb'] is None
    assert all('t' in r for r in info['history'])
