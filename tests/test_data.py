import csv
import os

import numpy as np
import pytest

from dynamic_svo import constants as C
from dynamic_svo import data as D


COLUMNS = list(D.COLUMNS)


def _write_ring_csv(path, exp_id, n_veh=10, seconds=120.0, ring=260.0):
    # Vehicles 01..n on a ring, leader of k is k-1 (01 follows n). Front-bumper cumulative distance;
    # gaps are raw differences without wrapping, as in the recorded data (F013).
    ids = ['%02d' % (k + 1) for k in range(n_veh)]
    lengths = [4.5 + 0.1 * k for k in range(n_veh)]
    n_frames = int(round(seconds * 30))
    spacing = ring / n_veh
    rows = []
    for k, vid in enumerate(ids):
        lead = (k - 1) % n_veh
        fol = (k + 1) % n_veh
        for f in range(n_frames):
            t = f / 30.0
            ph = 2.0 * np.pi * k / n_veh
            v = 5.0 + 0.5 * np.sin(0.2 * t + ph)
            d = -k * spacing + 5.0 * t - (0.5 / 0.2) * np.cos(0.2 * t + ph)
            rows.append([k, lead, fol, f, t, v, d])
    # distances per (vehicle, frame)
    dist = {}
    for k, lead, fol, f, t, v, d in rows:
        dist[(k, f)] = d
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator=chr(10))
        w.writerow(COLUMNS)
        for k, lead, fol, f, t, v, d in rows:
            dl = dist[(lead, f)]
            gap = dl - d - lengths[lead]
            dfol = dist[(fol, f)]
            fgap = d - dfol - lengths[k]
            w.writerow([exp_id, ids[k], lengths[k], 1.7, 'Make', 2013, 'Model', t, d, v, 0.0,
                        ids[lead], gap, ids[fol], fgap, v, 1.0, 1, 2, 3, 4])
    return ids, lengths


@pytest.fixture()
def ring_dir(tmp_path):
    _write_ring_csv(str(tmp_path / 'expA.csv'), 'expA', seconds=120.0)
    return str(tmp_path)


def test_constants_match_plan():
    assert C.DEV_SET == ('A', 'C', 'E', 'G')
    assert C.TEST_SET == ('B', 'D', 'H')
    assert C.UNUSED == ('F',)
    assert C.USABLE_INTERVAL_S == {'A': (30.0, 406.0), 'C': (30.0, 378.0), 'E': (30.0, 323.0),
                                   'G': (30.0, 312.0), 'B': (30.0, 432.0), 'D': (30.0, 470.0),
                                   'H': (30.0, 191.0)}
    assert C.RING_LENGTH_M == 260.0 and C.SIM_DT_S == 0.1 and C.DECIMATION == 3
    assert C.WINDOW_LENGTH_S == 60.0 and C.WINDOW_STRIDE_S == 30.0
    assert (C.N_LEADERS_DEFAULT, C.N_FOLLOWERS_DEFAULT) == (3, 5)
    assert set(C.DATA_MD5) == set('ABCDEFGH')


def test_test_set_is_locked_before_any_file_access(tmp_path):
    for exp in C.TEST_SET:
        with pytest.raises(D.LockedTestSetError):
            D.load_experiment(str(tmp_path / 'does_not_exist'), exp)


def test_unused_and_unknown_experiments_refused(tmp_path):
    with pytest.raises(ValueError):
        D.load_experiment(str(tmp_path), 'F')
    with pytest.raises(ValueError):
        D.load_experiment(str(tmp_path), 'Z')


def test_md5_mismatch_raises(ring_dir):
    with pytest.raises(D.DataIntegrityError):
        D.load_experiment(ring_dir, 'A')


def _load(ring_dir):
    md5 = D.file_md5(os.path.join(ring_dir, 'expA.csv'))
    return D.load_experiment(ring_dir, 'A', expected_md5=md5, usable_interval=(30.0, 110.0))


def test_usable_interval_and_decimation(ring_dir):
    df = _load(ring_dir)
    assert df['frame'].min() == 900 and df['frame'].max() < 3300
    assert (df['frame'] % 3 == 0).all()
    steps = np.sort(df['step'].unique())
    assert steps[0] == 300 and np.all(np.diff(steps) == 1)
    assert np.allclose(df['time'], df['frame'] / 30.0)


def test_wrap_gap_fixed_and_ring_identity(ring_dir):
    df = _load(ring_dir)
    assert (df['cam_leader_gap'] > 0).all()
    assert (df['cam_follower_gap'] > 0).all()
    lsum = df.groupby('veh_id')['length'].first().sum()
    tot = df.groupby('frame')['cam_leader_gap'].sum() + lsum
    assert np.allclose(tot, C.RING_LENGTH_M)


def test_leader_maps(ring_dir):
    df = _load(ring_dir)
    lead = D.leader_map(df)
    fol = D.follower_map(lead)
    assert lead['01'] == '10' and lead['05'] == '04'
    assert fol['10'] == '01' and fol['04'] == '05'


def test_windows_inside_interval_with_chain_order(ring_dir):
    df = _load(ring_dir)
    wins = D.make_windows(df, 'A', usable_interval=(30.0, 110.0))
    starts = sorted(set(w['t0'] for w in wins))
    assert starts == [30.0]
    assert len(wins) == 10
    wins2 = D.make_windows(df, 'A', usable_interval=(30.0, 120.0))
    assert sorted(set(w['t0'] for w in wins2)) == [30.0, 60.0]
    w = [w for w in wins if w['ego'] == '05' and w['t0'] == 30.0][0]
    assert w['leaders'] == ('04', '03', '02')
    assert w['followers'] == ('06', '07', '08', '09', '10')
    assert all(x['t1'] - x['t0'] == 60.0 and x['t1'] <= 110.0 for x in wins)


def test_windows_refuse_too_few_vehicles(ring_dir):
    df = _load(ring_dir)
    with pytest.raises(ValueError):
        D.make_windows(df, 'A', n_leaders=5, n_followers=5, usable_interval=(30.0, 110.0))


def test_window_arrays_positions_consistent(ring_dir):
    df = _load(ring_dir)
    wins = D.make_windows(df, 'A', usable_interval=(30.0, 110.0))
    for w in wins:
        arr = D.window_arrays(df, w)
        assert arr['vehicles'][3] == w['ego']
        assert arr['x'].shape == (9, 600) and arr['v'].shape == (9, 600)
        recon = arr['x'][:-1] - arr['length'][:-1, None] - arr['x'][1:]
        assert np.allclose(recon, arr['gap'][1:], atol=1e-9)
        sub = df[df['veh_id'].isin(arr['vehicles'])]
        for i, vid in enumerate(arr['vehicles']):
            raw = sub[sub['veh_id'] == vid].sort_values('step')['cam_distance'].to_numpy()
            k0 = int(round(w['t0'] / C.SIM_DT_S))
            off = arr['x'][i] - raw[k0 - 300:k0 - 300 + 600]
            assert np.allclose(off, off[0], atol=1e-9)
            assert abs(off[0] / C.RING_LENGTH_M - round(off[0] / C.RING_LENGTH_M)) < 1e-9


@pytest.mark.skipif(not os.environ.get('DYNAMIC_SVO_DATA_DIR'), reason='real data folder not given')
def test_real_development_data():
    d = os.environ['DYNAMIC_SVO_DATA_DIR']
    expected_veh = {'A': 20, 'C': 22, 'E': 19, 'G': 21}
    for exp in C.DEV_SET:
        df = D.load_experiment(d, exp)
        lo, hi = C.USABLE_INTERVAL_S[exp]
        n_steps = int(round((hi - lo) / C.SIM_DT_S))
        assert df['veh_id'].nunique() == expected_veh[exp]
        assert len(df) == expected_veh[exp] * n_steps
        assert (df['cam_leader_gap'] > 0).all()
        wins = D.make_windows(df, exp)
        n_starts = int((hi - lo - C.WINDOW_LENGTH_S) // C.WINDOW_STRIDE_S) + 1
        assert len(wins) == n_starts * expected_veh[exp]
        arr = D.window_arrays(df, wins[0])
        recon = arr['x'][:-1] - arr['length'][:-1, None] - arr['x'][1:]
        assert np.allclose(recon, arr['gap'][1:], atol=1e-6)
