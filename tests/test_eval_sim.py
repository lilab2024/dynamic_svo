import math

import numpy as np
import pytest
import torch

from dynamic_svo import classical as CL
from dynamic_svo import constants as C
from dynamic_svo import diffsim as T
from dynamic_svo import features as FT
from dynamic_svo import models as M
from dynamic_svo import sim as S

P = {'v0': 12.0, 'T': 1.2, 's0': 2.0, 'a': 1.5, 'b': 2.0}


@pytest.fixture(autouse=True, scope='module')
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _scenario(H=120, B=2, gap0=12.0, L=5.0, nf=5):
    rng = np.random.default_rng(0)
    t = np.arange(H + 1) * 0.1
    xs, vs = [], []
    for b in range(B):
        v = 6.0 + 1.5 * np.sin(2 * np.pi * t / 20.0 + rng.uniform(0, 6))
        x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.1)]) + 400.0
        xs.append(np.stack([x + 34.0, x + 17.0, x]))
        vs.append(np.stack([v, v, v]))
    lx, lv = torch.tensor(np.array(xs)), torch.tensor(np.array(vs))
    x0 = torch.stack([lx[:, 2, 0] - L - gap0 * (i + 1) - L * i for i in range(1 + nf)], dim=1)
    v0 = lv[:, 2, :1].repeat(1, 1 + nf)
    ve = lv[:, 2, :] * 0.98
    v0[:, 0] = ve[:, 0]
    xe = x0[:, :1] + torch.cumsum(torch.cat([torch.zeros(B, 1), 0.5 * (ve[:, 1:] + ve[:, :-1]) * 0.1], dim=1), dim=1)
    return lx, lv, x0, v0, torch.full((B, 4 + nf), L), (xe, ve)


def _idm(B, nf=5):
    return {k: torch.full((B, nf), v) for k, v in P.items()}


def test_constants():
    assert (C.WARMUP_STEPS, C.AVG_WINDOW_STEPS) == (30, 380)
    assert (C.ACC_K1, C.ACC_K2, C.ACC_T, C.ACC_S0) == (0.23, 0.07, 1.5, 2.0)
    assert C.FS_DX0 == (4.5, 5.25, 6.0) and C.FS_D == (1.5, 1.0, 0.5)
    assert (C.PI_GL, C.PI_GU, C.PI_VCATCH, C.PI_GAMMA, C.PI_HEADWAY, C.PI_DXS_MIN) == (7.0, 30.0, 1.0, 2.0, 2.0, 4.0)
    assert (C.LOWLEVEL_TAU_ACC, C.LOWLEVEL_TAU_BRAKE, C.LOWLEVEL_BRAKE_THRESHOLD) == (0.73, 0.36, 0.25)


def test_simulate_without_warmup_matches_numpy_rollout():
    lx, lv, x0, v0, L, _ = _scenario(B=1)
    acts = 0.4 * np.sin(np.arange(120) / 9.0)
    r = T.simulate(lx, lv, x0, v0, L, lambda o: torch.tensor([acts[o['step']]]), _idm(1), 120)
    rn = S.rollout(lx[0].numpy(), lv[0].numpy(), x0[0].numpy(), v0[0].numpy(), L[0].numpy(),
                   lambda o: acts[o['step']], [P] * 5, shield_ego=True)
    assert rn['collision'] is None
    assert np.allclose(r['x'][0].numpy(), rn['x'][:, :121], atol=1e-9)
    assert np.allclose(r['v'][0].numpy(), rn['v'][:, :121], atol=1e-9)


def test_warmup_replays_ego_then_hands_over():
    lx, lv, x0, v0, L, rec = _scenario()
    calls = []

    def pol(o):
        calls.append(o['step'])
        return torch.full((2,), 0.3)

    r = T.simulate(lx, lv, x0, v0, L, pol, _idm(2), 120, ego_rec=rec, warmup=30)
    assert calls == list(range(120))
    assert torch.allclose(r['x'][:, 3, :31], rec[0][:, :31]) and torch.allclose(r['v'][:, 3, :31], rec[1][:, :31])
    rn = S.rollout(lx[0, :, 30:].numpy(), lv[0, :, 30:].numpy(), r['x'][0, 3:, 30].numpy(), r['v'][0, 3:, 30].numpy(),
                   L[0].numpy(), lambda o: 0.3, [P] * 5, shield_ego=True)
    assert np.allclose(r['x'][0, :, 30:].numpy(), rn['x'][:, :91], atol=1e-9)


def test_follower_stopper_regions():
    U = torch.tensor([7.0, 7.0, 7.0, 7.0])
    v = torch.tensor([5.0, 5.0, 5.0, 5.0])
    vl = torch.tensor([5.0, 5.0, 5.0, 5.0])
    gap = torch.tensor([4.0, 4.875, 5.625, 20.0])
    out = CL.follower_stopper_command(gap, v, vl, U)
    assert torch.allclose(out, torch.tensor([0.0, 2.5, 6.0, 7.0]))
    dv_close = CL.follower_stopper_command(torch.tensor([7.5]), torch.tensor([8.0]), torch.tensor([5.0]), torch.tensor([7.0]))
    assert torch.allclose(dv_close, torch.tensor([0.0]))
    opening = CL.follower_stopper_command(torch.tensor([6.0]), torch.tensor([5.0]), torch.tensor([8.0]), torch.tensor([7.0]))
    assert torch.allclose(opening, torch.tensor([7.0]))


def test_running_mean_uses_prehistory_and_ignores_nan():
    pre = torch.full((1, 380), float('nan'))
    pre[0, -10:] = 4.0
    rm = CL.RunningMean(pre)
    rm.push(torch.tensor([6.0]))
    assert torch.allclose(rm.mean(), torch.tensor([(4.0 * 10 + 6.0) / 11.0]))
    for _ in range(400):
        rm.push(torch.tensor([2.0]))
    assert torch.allclose(rm.mean(), torch.tensor([2.0]))


def test_pi_saturation_follows_leader_at_short_gap_and_catches_up_at_long_gap():
    pre = torch.full((2, 380), 5.0)
    ctrl = CL.pi_saturation(pre)
    v = torch.tensor([[0, 0, 4.0, 5.0, 0, 0, 0, 0, 0], [0, 0, 5.0, 5.0, 0, 0, 0, 0, 0]])
    gap = torch.tensor([[1e9, 1e9, 1e9, 3.0, 1, 1, 1, 1, 1], [1e9, 1e9, 1e9, 40.0, 1, 1, 1, 1, 1]])
    a = ctrl({'v': v, 'gap': gap})
    assert a[0] < 0 and a[1] > 0
    v_cmd_short = 1.0 * 4.0
    assert torch.allclose(a[0], torch.tensor((v_cmd_short - 5.0) / 0.36))
    assert torch.allclose(a[1], torch.tensor(((0.5 * 6.0 + 0.5 * 5.0) - 5.0) / 0.73))


def test_acc_formula():
    ctrl = CL.acc_controller()
    v = torch.tensor([[0, 0, 6.0, 5.0, 0, 0, 0, 0, 0]])
    gap = torch.tensor([[1e9, 1e9, 1e9, 12.0, 1, 1, 1, 1, 1]])
    assert torch.allclose(ctrl({'v': v, 'gap': gap}), torch.tensor([0.23 * (12.0 - 2.0 - 7.5) + 0.07 * 1.0]))


def test_eval_policy_history_and_handover():
    m = M.build('lstm').to(torch.float64)
    lx, lv, x0, v0, L, rec = _scenario()
    pol = FT.EvalPolicy(m, batch=2, warmup=30)
    r = T.simulate(lx, lv, x0, v0, L, pol, _idm(2), 60, ego_rec=rec, warmup=30)
    assert pol.hist.shape == (2, 30, 12)
    assert torch.isfinite(r['x']).all()
    assert not torch.allclose(r['x'][:, 3, 31:], rec[0][:, 31:61])
