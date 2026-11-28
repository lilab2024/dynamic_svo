import math

import numpy as np
import pytest
import torch

from dynamic_svo import constants as C
from dynamic_svo import svo as V



@pytest.fixture(autouse=True, scope='module')
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _state(v=None, gap=None):
    v = torch.tensor([v or [6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0]])
    gap = torch.tensor([gap or [0.0, 10.0, 12.0, 14.0, 8.0, 6.0, 9.0, 9.0, 9.0]])
    return v, gap


def test_constants():
    assert (C.SVO_SPEED_FLOOR, C.SVO_SPACING_FLOOR, C.UTILITY_CLIP) == (1.0, 0.1, 25.0)
    assert C.REWARD_HEADWAY_S == 1.5 and C.PHI_NEUTRAL == math.pi / 4
    assert C.FRONT_PAIR_RANKS == (1, 2, 3) and C.REAR_PAIR_RANKS == (1, 2)
    assert C.VARIANTS == ('V0', 'V1', 'V2', 'V3', 'V4', 'V5')


def test_weighted_spacings_inverse_rank():
    v, gap = _state()
    wf = np.array([1, 1 / 2, 1 / 3]) / (1 + 1 / 2 + 1 / 3)
    wr = np.array([1, 1 / 2]) / 1.5
    assert torch.allclose(V.front_spacing(gap), torch.tensor([wf @ np.array([14.0, 12.0, 10.0])]))
    assert torch.allclose(V.rear_spacing(gap), torch.tensor([wr @ np.array([8.0, 6.0])]))
    assert torch.allclose(V.desired_speed(torch.tensor([[1.0, 2.0, 3.0, 9, 9, 9, 9, 9, 9]])),
                          torch.tensor([wf @ np.array([3.0, 2.0, 1.0])]))


def test_phi_rules_and_detach():
    v, gap = _state()
    gap.requires_grad_(True)
    for name, val in (('V1', 0.0), ('V2', math.pi / 4), ('V3', math.pi / 2)):
        assert torch.allclose(V.phi(name, v, gap), torch.tensor([val]))
    sf, sr = V.front_spacing(gap).detach(), V.rear_spacing(gap).detach()
    p4 = V.phi('V4', v, gap)
    assert torch.allclose(p4, math.pi / 2 * sf / (sf + sr)) and not p4.requires_grad
    v5 = v.clone()
    v5[0, 3] = 0.2
    p5 = V.phi('V5', v5, gap)
    wf = torch.tensor([1, 1 / 2, 1 / 3]) / (1 + 1 / 2 + 1 / 3)
    hf = (wf * torch.tensor([14.0 / 1.0, 12.0 / 6.0, 10.0 / 6.0])).sum()
    wr = torch.tensor([1, 1 / 2]) / 1.5
    hr = (wr * torch.tensor([8.0 / 6.0, 6.0 / 6.0])).sum()
    assert torch.allclose(p5, math.pi / 2 * hf / (hf + hr)) and not p5.requires_grad
    with pytest.raises(ValueError):
        V.phi('V0', v, gap)


def test_phi_spacing_floor_and_neutral():
    v, gap = _state(gap=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 9.0, 9.0])
    assert torch.allclose(V.phi('V4', v, gap), torch.tensor([math.pi / 4]))
    v, gap = _state(gap=[0.0, 5.0, 5.0, 5.0, 0.0, -3.0, 9.0, 9.0, 9.0])
    sf = V.front_spacing(gap)
    assert torch.allclose(V.rear_spacing(gap), torch.tensor([0.1]))
    assert torch.allclose(V.phi('V4', v, gap), math.pi / 2 * sf / (sf + 0.1))


def test_ego_reward_zero_at_target_and_finite_at_standstill():
    r = V.r_ego(torch.tensor([6.0]), torch.tensor([6.0]), torch.tensor([20.0]))
    assert torch.allclose(r, torch.tensor([0.0]))
    r = V.r_ego(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
    assert torch.isfinite(r).all() and torch.allclose(r, torch.tensor([0.0]))
    r = V.r_ego(torch.tensor([4.0]), torch.tensor([0.0]), torch.tensor([3.0]))
    assert torch.allclose(r, torch.tensor([-16.0 - 9.0 / 36.0]))


def test_other_reward_terms():
    v_prev = torch.tensor([[5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]])
    v_now = torch.tensor([[5.0, 5.0, 4.0, 6.0, 5.5, 5.2, 5.0, 5.0, 5.0]])
    rear, front, ref = V.r_other_terms(v_now, v_prev)
    assert torch.allclose(rear, torch.tensor([(0.5 + 0.2) / 3.0]))
    assert torch.allclose(front, torch.tensor([(2.0 + 1.0 + 1.0) / 3.0]))
    assert torch.allclose(ref, torch.tensor([(5.0 + 5.0 + 4.0 + 5.5 + 5.2) / 5.0]))
    assert torch.allclose(V.r_other(v_now, v_prev), (rear - front) / ref)
    rear, front, ref = V.r_other_terms(torch.zeros(1, 9), torch.zeros(1, 9))
    assert torch.allclose(ref, torch.tensor([1.0]))


def test_utility_and_clipped_loss():
    phi = torch.tensor([0.0, math.pi / 2, math.pi / 4])
    re = torch.tensor([-1.0, -1.0, -100.0])
    ro = torch.tensor([3.0, 3.0, -100.0])
    u = V.utility(phi, re, ro)
    assert torch.allclose(u, torch.tensor([-1.0, 3.0, -100.0 * math.sqrt(2)]))
    loss, clipped = V.utility_loss(u)
    assert torch.allclose(loss, torch.tensor([1.0, -3.0, 25.0]))
    assert clipped.tolist() == [False, False, True]
