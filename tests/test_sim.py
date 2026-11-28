import numpy as np
import pytest

from dynamic_svo import constants as C
from dynamic_svo import sim as S

IDM_P = {'v0': 12.0, 'T': 1.2, 's0': 2.0, 'a': 1.5, 'b': 2.0}


def test_constants_match_plan_revision_5():
    assert (C.A_MIN, C.A_MAX, C.B_EGO, C.B_LEAD) == (-4.5, 3.0, 4.5, 4.5)
    assert (C.S0_SAFE, C.TAU_SAFE, C.GAMMA_CBF) == (2.0, 0.1, 0.2)
    assert C.HUMAN_A_MIN == -9.0 and C.IDM_DELTA == 4.0
    assert C.IDM_BOUNDS == {'v0': (8.0, 25.0), 'T': (0.3, 3.0), 's0': (0.5, 5.0), 'a': (0.3, 4.0), 'b': (0.5, 5.0)}


def test_ballistic_step_constant_acceleration():
    x, v = S.ballistic_step(np.array([10.0]), np.array([5.0]), np.array([1.0]), 0.1)
    assert np.allclose(x, 10.0 + 0.5 + 0.005) and np.allclose(v, 5.1)


def test_ballistic_step_stops_inside_step():
    x, v = S.ballistic_step(np.array([0.0]), np.array([0.2]), np.array([-4.0]), 0.1)
    assert np.allclose(v, 0.0) and np.allclose(x, 0.2 ** 2 / 8.0)
    x, v = S.ballistic_step(np.array([0.0]), np.array([0.0]), np.array([-4.0]), 0.1)
    assert np.allclose(v, 0.0) and np.allclose(x, 0.0)


def test_idm_free_road_equilibrium_and_limits():
    a = S.idm_accel(np.array([6.0]), np.array([6.0]), np.array([1e6]), IDM_P)
    assert np.allclose(a, 1.5 * (1 - (6.0 / 12.0) ** 4), atol=1e-6)
    v = 6.0
    s_e = (2.0 + v * 1.2) / np.sqrt(1 - (v / 12.0) ** 4)
    assert abs(S.idm_accel(np.array([v]), np.array([v]), np.array([s_e]), IDM_P)[0]) < 1e-9
    assert S.idm_accel(np.array([10.0]), np.array([0.0]), np.array([0.5]), IDM_P)[0] == C.HUMAN_A_MIN
    assert S.idm_accel(np.array([5.0]), np.array([5.0]), np.array([0.0]), IDM_P)[0] == C.HUMAN_A_MIN
    assert S.idm_accel(np.array([5.0]), np.array([5.0]), np.array([-1.0]), IDM_P)[0] == C.HUMAN_A_MIN


def _random_states(n, seed, h_max=20.0):
    rng = np.random.default_rng(seed)
    v = rng.uniform(0, 15, n)
    vl = rng.uniform(0, 15, n)
    h = rng.uniform(0, h_max, n)
    s = h + S.safe_gap(v, vl)
    keep = s > 0
    return s[keep], v[keep], vl[keep]


def test_bound_is_exact_and_monotone():
    s, v, vl = _random_states(20000, 1)
    ub, feas = S.safety_upper_bound(s, v, vl)
    h = S.barrier(s, v, vl)
    target = (1 - C.GAMMA_CBF) * h
    hn = S.next_barrier_worst_case(s, v, vl, ub)
    inner = feas & (ub < C.A_MAX - 1e-9) & (ub > C.A_MIN + 1e-9)
    assert inner.sum() > 1000
    assert np.allclose(hn[inner], target[inner], atol=1e-7)
    assert np.all(hn[feas] >= target[feas] - 1e-7)
    hn_up = S.next_barrier_worst_case(s, v, vl, np.minimum(ub + 1e-3, C.A_MAX))
    assert np.all(hn_up[inner] < target[inner])
    lower = np.maximum(ub - 1.0, C.A_MIN)
    assert np.all(S.next_barrier_worst_case(s, v, vl, lower)[feas] >= target[feas] - 1e-7)


def test_feasible_from_every_safe_state():
    s, v, vl = _random_states(200000, 2)
    ub, feas = S.safety_upper_bound(s, v, vl)
    assert feas.all() and np.all(ub >= C.A_MIN)
    s, v, vl = _random_states(200000, 3, h_max=0.05)
    ub, feas = S.safety_upper_bound(s, v, vl)
    assert feas.all()


def test_shield_passes_safe_commands_and_clips_others():
    s, v, vl = np.array([40.0]), np.array([5.0]), np.array([5.0])
    a, active, infeasible = S.shield(np.array([0.5]), s, v, vl)
    assert a[0] == 0.5 and not active[0] and not infeasible[0]
    s = np.array([S.safe_gap(np.array([5.0]), np.array([5.0]))[0] + 0.01])
    a, active, infeasible = S.shield(np.array([3.0]), s, v, vl)
    assert active[0] and a[0] < 3.0 and not infeasible[0]
    a, active, infeasible = S.shield(np.array([-9.0]), s, v, vl)
    assert a[0] == C.A_MIN


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_forward_invariance_against_adversarial_leader(seed):
    rng = np.random.default_rng(seed)
    dt = C.SIM_DT_S
    v = np.array([rng.uniform(0, 12)])
    vl = np.array([rng.uniform(0, 12)])
    s = np.maximum(S.safe_gap(v, vl), 0.5) + rng.uniform(0, 3)
    xl = np.array([100.0])
    xe = xl - 5.0 - s
    for k in range(600):
        al = np.array([-C.B_LEAD if (k // 40) % 2 == 0 else rng.uniform(-C.B_LEAD, 2.0)])
        gap = xl - 5.0 - xe
        a, _, infeasible = S.shield(np.array([C.A_MAX]), gap, v, vl)
        assert not infeasible[0]
        xe, v = S.ballistic_step(xe, v, a, dt)
        xl, vl = S.ballistic_step(xl, vl, al, dt)
        gap = xl - 5.0 - xe
        assert gap[0] > 0
        assert S.barrier(gap, v, vl)[0] >= -1e-9


def _replay(T=600, v0=6.0):
    t = np.arange(T) * C.SIM_DT_S
    v = v0 + 1.5 * np.sin(2 * np.pi * t / 30.0)
    v[200:260] = np.maximum(v[200:260] - np.linspace(0, 4, 60), 0.5)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * C.SIM_DT_S)]) + 200.0
    return x, v


def _platoon(n_followers=5, gap0=12.0, v0=6.0, length=5.0):
    xl, vl = _replay(v0=v0)
    lead_x = np.stack([xl + 2 * (gap0 + length), xl + (gap0 + length), xl])
    lead_v = np.stack([vl, vl, vl])
    n = 1 + n_followers
    x0 = np.array([xl[0] - length - gap0 * (i + 1) - length * i for i in range(n)])
    v0a = np.full(n, vl[0])
    return lead_x, lead_v, x0, v0a, np.full(3 + n, length)


def test_rollout_idm_platoon_no_collision_and_deterministic():
    lead_x, lead_v, x0, v0, lengths = _platoon()
    params = [IDM_P] * 6
    ego = S.idm_controller(IDM_P)
    r1 = S.rollout(lead_x, lead_v, x0, v0, lengths, ego, params[1:], shield_ego=False)
    r2 = S.rollout(lead_x, lead_v, x0, v0, lengths, ego, params[1:], shield_ego=False)
    assert r1['collision'] is None
    assert r1['x'].shape == (9, 600) and np.array_equal(r1['x'], r2['x'])
    gaps = r1['x'][:-1] - lengths[:-1, None] - r1['x'][1:]
    assert np.all(gaps > 0)
    assert np.all(r1['v'] >= 0)


def test_rollout_detects_collision_and_shield_prevents_it():
    lead_x, lead_v, x0, v0, lengths = _platoon(gap0=6.0)
    params = [IDM_P] * 5

    def reckless(obs):
        return C.A_MAX

    r = S.rollout(lead_x, lead_v, x0, v0, lengths, reckless, params, shield_ego=False)
    assert r['collision'] is not None and r['collision']['pair'] == (2, 3)
    k = r['collision']['step']
    assert r['steps_run'] == k + 1 and k < 599
    r = S.rollout(lead_x, lead_v, x0, v0, lengths, reckless, params, shield_ego=True)
    assert r['collision'] is None
    assert r['shield_active'].sum() > 0 and r['shield_infeasible'].sum() == 0
