import math

import numpy as np
import pytest
import torch

from dynamic_svo import constants as C
from dynamic_svo import diffsim as T
from dynamic_svo import sim as S



@pytest.fixture(autouse=True, scope='module')
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)
P = {'v0': 12.0, 'T': 1.2, 's0': 2.0, 'a': 1.5, 'b': 2.0}


def _leaders(H, B=2, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(H + 1) * C.SIM_DT_S
    xs, vs = [], []
    for b in range(B):
        v = 6.0 + 1.5 * np.sin(2 * np.pi * t / 20.0 + rng.uniform(0, 6))
        x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * C.SIM_DT_S)]) + 300.0
        xs.append(np.stack([x + 34.0, x + 17.0, x]))
        vs.append(np.stack([v, v, v]))
    return torch.tensor(np.array(xs)), torch.tensor(np.array(vs))


def _init(lead_x, lead_v, gap0=12.0, L=5.0):
    B = lead_x.shape[0]
    x0 = torch.stack([lead_x[:, 2, 0] - L - gap0 * (i + 1) - L * i for i in range(6)], dim=1)
    v0 = lead_v[:, 2, :1].repeat(1, 6)
    return x0, v0, torch.full((B, 9), L)


def _params(B):
    return {k: torch.full((B, 5), v) for k, v in P.items()}


def test_ballistic_and_idm_match_numpy():
    x = np.array([0.0, 0.0, 0.0])
    v = np.array([5.0, 0.2, 3.0])
    a = np.array([1.0, -4.0, -2.0])
    xn, vn = S.ballistic_step(x, v, a)
    xt, vt = T.ballistic_step(torch.tensor(x), torch.tensor(v), torch.tensor(a))
    assert np.allclose(xt.numpy(), xn) and np.allclose(vt.numpy(), vn)
    vv = np.array([6.0, 10.0, 5.0, 5.0])
    vl = np.array([6.0, 0.0, 5.0, 5.0])
    g = np.array([20.0, 0.5, 0.0, 15.0])
    pn = {k: v for k, v in P.items()}
    pt = {k: torch.full((4,), v) for k, v in P.items()}
    assert np.allclose(T.idm_accel(torch.tensor(vv), torch.tensor(vl), torch.tensor(g), pt).numpy(),
                       S.idm_accel(vv, vl, g, pn))


def test_shield_bound_matches_numpy():
    rng = np.random.default_rng(0)
    v = rng.uniform(0, 15, 5000)
    vl = rng.uniform(0, 15, 5000)
    s = np.maximum(S.safe_gap(v, vl), 0.3) + rng.uniform(-1, 5, 5000)
    s = np.maximum(s, 0.05)
    bn, fn = S.safety_upper_bound(s, v, vl)
    bt, ft = T.safety_upper_bound(torch.tensor(s), torch.tensor(v), torch.tensor(vl))
    finite = np.isfinite(bn)
    assert np.allclose(bt.numpy()[finite], bn[finite], atol=1e-9)
    assert np.array_equal(ft.numpy(), fn)


def test_rollout_matches_numpy_simulator():
    H = 80
    lx, lv = _leaders(H, B=1)
    x0, v0, L = _init(lx, lv)
    acts = 0.3 * np.sin(np.arange(H) / 7.0)
    res = T.rollout(lx, lv, x0, v0, L, lambda obs: torch.tensor([acts[obs['step']]]), _params(1), 'V4', H)

    def ctrl(obs):
        return acts[obs['step']]

    rn = S.rollout(lx[0].numpy(), lv[0].numpy(), x0[0].numpy(), v0[0].numpy(), L[0].numpy(), ctrl, [P] * 5, shield_ego=True)
    assert rn['collision'] is None
    assert np.allclose(res['x'][0].numpy(), rn['x'][:, :H + 1], atol=1e-9)
    assert np.allclose(res['v'][0].numpy(), rn['v'][:, :H + 1], atol=1e-9)


def _grad_rear(H):
    lx, lv = _leaders(H)
    x0, v0, L = _init(lx, lv)
    a = torch.zeros(2, H, requires_grad=True)
    res = T.rollout(lx, lv, x0, v0, L, lambda obs: a[:, obs['step']], _params(2), 'V4', H)
    res['r_other_rear'].sum().backward()
    return a.grad


def test_follower_reward_gradient_zero_for_one_step_nonzero_for_multi_step():
    g1 = _grad_rear(1)
    assert torch.all(g1 == 0)
    g50 = _grad_rear(C.ROLLOUT_STEPS)
    assert g50[:, 0].abs().min() > 1e-6
    assert C.ROLLOUT_STEPS == 50


def test_phi_is_detached_and_loss_shapes():
    H = 10
    lx, lv = _leaders(H)
    x0, v0, L = _init(lx, lv)
    a = torch.zeros(2, H, requires_grad=True)
    res = T.rollout(lx, lv, x0, v0, L, lambda obs: a[:, obs['step']], _params(2), 'V5', H)
    assert res['loss'].shape == (2, H) and res['phi'].shape == (2, H)
    assert not res['phi'].requires_grad and res['loss'].requires_grad
    assert res['clipped'].dtype == torch.bool and res['shield_active'].shape == (2, H)
    with pytest.raises(ValueError):
        T.rollout(lx, lv, x0, v0, L, lambda obs: a[:, obs['step']], _params(2), 'V0', H)
