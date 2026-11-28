import numpy as np
import pandas as pd
import pytest

from dynamic_svo import calibrate as K
from dynamic_svo import constants as C
from dynamic_svo import data as D
from dynamic_svo import sim as S

TRUE_P = {'v0': 11.0, 'T': 1.1, 's0': 2.5, 'a': 1.2, 'b': 1.8}


def _leader(T, seed, v0=6.0):
    t = np.arange(T) * C.SIM_DT_S
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * np.pi)
    v = np.maximum(v0 + 2.0 * np.sin(2 * np.pi * t / 25.0 + ph) + 0.8 * np.sin(2 * np.pi * t / 7.0), 0.0)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * C.SIM_DT_S)]) + 50.0
    return x, v


def _follower(xl, vl, len_l, p, gap0):
    T = len(xl)
    x = np.empty(T)
    v = np.empty(T)
    x[0] = xl[0] - len_l - gap0
    v[0] = vl[0]
    for k in range(T - 1):
        gap = xl[k] - len_l - x[k]
        a = S.idm_accel(np.array([v[k]]), np.array([vl[k]]), np.array([gap]), p)
        xn, vn = S.ballistic_step(np.array([x[k]]), np.array([v[k]]), a)
        x[k + 1], v[k + 1] = xn[0], vn[0]
    return x, v


def _segdata(n_seg=2, T=600, p=TRUE_P):
    segs = []
    for i in range(n_seg):
        xl, vl = _leader(T, i)
        xf, vf = _follower(xl, vl, 5.0, p, gap0=10.0)
        segs.append({'lead_x': xl, 'lead_v': vl, 'lead_len': 5.0, 'x0': xf[0], 'v0': vf[0],
                     'gap': xl - 5.0 - xf})
    return K.stack_segments(segs)


def test_segments_are_non_overlapping_and_inside_interval():
    assert K.segment_bounds((30.0, 406.0)) == [(300 + 600 * i, 900 + 600 * i) for i in range(6)]
    assert K.segment_bounds((30.0, 89.9)) == []
    assert K.segment_bounds((30.0, 90.0)) == [(300, 900)]


def test_batch_simulation_reproduces_generating_model():
    sd = _segdata()
    P = K.params_matrix([TRUE_P, {'v0': 20.0, 'T': 2.0, 's0': 1.0, 'a': 0.5, 'b': 3.0}])
    r = K.gap_rmse(P, sd)
    assert r.shape == (2,)
    assert r[0] < 1e-9 and r[1] > 0.5


def test_calibration_recovers_parameters_and_is_deterministic():
    sd = _segdata()
    r1 = K.calibrate_segments(sd, seed=7, maxiter=60, popsize=12)
    r2 = K.calibrate_segments(sd, seed=7, maxiter=60, popsize=12)
    assert r1['params'] == r2['params'] and r1['rmse'] == r2['rmse']
    assert r1['rmse'] < 0.05
    for k, (lo, hi) in C.IDM_BOUNDS.items():
        assert lo <= r1['params'][k] <= hi
    assert abs(r1['params']['T'] - TRUE_P['T']) / TRUE_P['T'] < 0.15
    assert abs(r1['params']['s0'] - TRUE_P['s0']) / TRUE_P['s0'] < 0.25


def _ring_df(exp, vids, T=600, k_start=300):
    rows = []
    n = len(vids)
    for j, vid in enumerate(vids):
        xl, vl = _leader(T, j)
        lead = vids[(j - 1) % n]
        for k in range(T):
            rows.append({'veh_id': vid, 'leader_id': lead, 'length': 5.0, 'step': k_start + k,
                         'cam_distance': 1000.0 - 30.0 * j + xl[k], 'cam_velocity': vl[k],
                         'cam_leader_gap': 25.0})
    return pd.DataFrame(rows)


def test_driver_segments_use_only_requested_experiments():
    calls = []

    def loader(exp):
        calls.append(exp)
        return _ring_df(exp, ['01', '02', '03'])

    data = K.driver_segments(loader, '02', 'I', experiments=('A', 'C'), intervals={'A': (30.0, 90.0), 'C': (30.0, 90.0)})
    assert calls == ['A', 'C']
    assert data['n_segments'] == 2 and data['experiments'] == ('A', 'C')
    assert data['lead_x'].shape == (2, 600)


def test_test_experiments_are_refused():
    def loader(exp):
        raise AssertionError('loader must not be called')

    for exp in C.TEST_SET:
        with pytest.raises(D.LockedTestSetError):
            K.driver_segments(loader, '02', 'I', experiments=(exp,))
    with pytest.raises(ValueError):
        K.driver_segments(loader, '02', 'II', experiments=('F',))


def test_fallback_rule_for_missing_regime():
    have = {('07', 'I'): {'params': dict(TRUE_P), 'rmse': 0.3}, ('08', 'I'): {'params': dict(TRUE_P), 'rmse': 0.2},
            ('08', 'II'): {'params': dict(TRUE_P), 'rmse': 0.4}}
    full = K.apply_fallback(have, ['07', '08'])
    assert full[('07', 'II')]['fallback_from'] == 'I'
    assert full[('07', 'II')]['params'] == have[('07', 'I')]['params']
    assert 'fallback_from' not in full[('08', 'II')]
    with pytest.raises(ValueError):
        K.apply_fallback({('09', 'I'): {'params': dict(TRUE_P), 'rmse': 0.1}}, ['10'])


def test_regimes_of_development_set():
    assert K.regime_experiments('I') == ('A', 'C', 'E')
    assert K.regime_experiments('II') == ('G',)


def test_calibration_constants():
    assert C.CAL_SEGMENT_S == 60.0 and C.CAL_SEED == 20261127 and C.CAL_SEED_DIAGNOSTIC == 20261128
    assert (C.CAL_MAXITER, C.CAL_POPSIZE, C.CAL_TOL) == (1000, 15, 0.0001)
    assert K.PARAM_NAMES == ('v0', 'T', 's0', 'a', 'b')
