import math

import numpy as np
import pytest

from dynamic_svo import metrics as MT
from dynamic_svo import stats as ST


def _platoon(T=101, collide_at=None):
    t = np.arange(T) * 0.1
    n = 9
    L = np.full(n, 5.0)
    v = np.zeros((n, T))
    for i in range(n):
        v[i] = 6.0 + (0.5 + 0.1 * i) * np.sin(t)
    x = np.zeros((n, T))
    x[0] = 500.0 + np.concatenate([[0.0], np.cumsum(v[0][1:] * 0.1)])
    for i in range(1, n):
        x[i] = x[i - 1] - L[i - 1] - (10.0 + 0.2 * np.sin(t + i))
    if collide_at is not None:
        x[5, collide_at:] = x[4, collide_at:] - L[4] + 0.5
    return x, v, L


def test_far_pairs_and_stds():
    x, v, L = _platoon()
    m = MT.scenario_metrics(x, v, L, np.zeros(100, bool), np.zeros(100, bool), warmup=30)
    sd = v.std(axis=1)
    assert m['far'] == pytest.approx(sd[8] / sd[2])
    assert m['pair_ratio_0'] == pytest.approx(sd[3] / sd[2]) and m['pair_ratio_5'] == pytest.approx(sd[8] / sd[7])
    g = MT.gaps(x, L)
    assert m['spacing_std'] == pytest.approx(g[3:].std(axis=1).mean())
    assert m['min_gap_ego'] == pytest.approx(g[3].min())
    assert m['mean_speed'] == pytest.approx(v[3:].mean())
    assert m['flow_vph'] == pytest.approx(3600 * v[3:].mean() / (g[3:] + 5.0).mean())
    assert not m['collision'] and m['valid_steps'] == 101


def test_ttc_on_closing_pairs_only():
    x, v, L = _platoon()
    g = MT.gaps(x, L)
    closing = v[3:] - v[2:-1]
    mask = closing > 0
    m = MT.scenario_metrics(x, v, L, np.zeros(100, bool), np.zeros(100, bool))
    assert m['ttc_p05'] == pytest.approx(np.percentile(g[3:][mask] / closing[mask], 5))


def test_collision_truncates_and_flags():
    x, v, L = _platoon(collide_at=60)
    m = MT.scenario_metrics(x, v, L, np.zeros(100, bool), np.zeros(100, bool))
    assert m['collision'] and m['collision_step'] == 60 and m['valid_steps'] == 60
    assert m['far'] == pytest.approx(v[8, :60].std() / v[2, :60].std())


def test_shield_counts_after_warmup():
    x, v, L = _platoon()
    sa = np.zeros(100, bool)
    sa[10] = True
    sa[40:50] = True
    si = np.zeros(100, bool)
    si[45] = True
    m = MT.scenario_metrics(x, v, L, sa, si, warmup=30)
    assert m['shield_share'] == pytest.approx(10 / 70) and m['infeasible_steps'] == 1


def test_seed_average_uses_common_scenarios():
    out = ST.seed_average([{'a': 1.0, 'b': 2.0}, {'a': 3.0, 'b': 4.0, 'c': 9.0}])
    assert out == {'a': 2.0, 'b': 3.0}


def test_bootstrap_constant_difference_and_p_values():
    a = {i: 1.0 for i in range(20)}
    b = {i: 2.0 for i in range(20)}
    cl = {i: i // 4 for i in range(20)}
    r = ST.paired_bootstrap(a, b, cl, resamples=999)
    assert r['mean_diff'] == -1.0 and r['ci95'] == (-1.0, -1.0)
    assert r['p_less'] == pytest.approx(1 / 1000) and r['p_greater'] == pytest.approx(1.0)
    assert r['p_two_sided'] == pytest.approx(2 / 1000) and r['n_clusters'] == 5


def test_bootstrap_resamples_whole_clusters():
    a = {0: 0.0, 1: 0.0, 2: 10.0, 3: 10.0}
    b = {k: 0.0 for k in a}
    cl = {0: 'x', 1: 'x', 2: 'y', 3: 'y'}
    r = ST.paired_bootstrap(a, b, cl, resamples=2000, seed=1)
    lo, hi = r['ci95']
    assert lo == 0.0 and hi == 10.0


def test_holm_textbook_example():
    adj = ST.holm({'a': 0.01, 'b': 0.04, 'c': 0.03, 'd': 0.005})
    assert adj['d'] == pytest.approx(0.02) and adj['a'] == pytest.approx(0.03)
    assert adj['c'] == pytest.approx(0.06) and adj['b'] == pytest.approx(0.06)


def test_family_of_nine_with_directions():
    rng = np.random.default_rng(0)
    keys = list(range(40))
    cl = {k: k // 5 for k in keys}
    base = {k: 1.0 + 0.1 * rng.standard_normal() for k in keys}
    sa = {'V0': base, 'V1': base, 'V2': base, 'V3': base,
          'V4': {k: base[k] - 0.5 for k in keys}, 'V5': {k: base[k] + 0.5 for k in keys}}
    res = ST.family_tests(sa, cl, 'lstm')
    assert len(res) == 9
    assert all(res['lstm:V4-V%d' % i]['supported'] for i in range(4))
    assert all(res['lstm:V5-V%d' % i]['supported'] for i in range(4))
    assert res['lstm:V5-V4']['supported'] and res['lstm:V5-V4']['p'] == res['lstm:V5-V4']['p_two_sided']
    assert res['lstm:V4-V0']['p'] == res['lstm:V4-V0']['p_less']
    worse = dict(sa)
    worse['V4'] = sa['V5']
    res2 = ST.family_tests(worse, cl, 'lstm')
    assert not any(res2['lstm:V4-V%d' % i]['supported'] for i in range(4))


def test_constants():
    assert ST.BOOTSTRAP_RESAMPLES == 10000 and ST.BOOTSTRAP_SEED == 20261127
