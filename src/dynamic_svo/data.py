# Data layer: raw csv loading with md5 check, locked test set, usable intervals,
# wrap-gap correction, 10 Hz decimation, scenario windows (analysis_plan.md sections 2 and 4.1).
import hashlib
import os

import numpy as np
import pandas as pd

from . import constants as C

COLUMNS = (
    'exp_id', 'veh_id', 'length', 'height', 'make', 'year', 'model', 'timestamp',
    'cam_distance', 'cam_velocity', 'cam_acceleration', 'leader_id', 'cam_leader_gap',
    'follower_id', 'cam_follower_gap', 'obd_velocity', 'obd_fuel_rate',
    'cam_upper_front_x', 'cam_upper_front_y', 'cam_lower_rear_x', 'cam_lower_rear_y',
)


class LockedTestSetError(RuntimeError):
    pass


class DataIntegrityError(RuntimeError):
    pass


def check_access(exp, allow_test=False):
    if exp in C.UNUSED:
        raise ValueError('experiment ' + exp + ' is not used (D016)')
    if exp not in C.DEV_SET and exp not in C.TEST_SET:
        raise ValueError('unknown experiment ' + repr(exp))
    if exp in C.TEST_SET and not allow_test:
        raise LockedTestSetError('experiment ' + exp + ' belongs to the locked test set (D016)')


def file_md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def csv_path(data_dir, exp):
    return os.path.join(data_dir, 'exp' + exp + '.csv')


def fix_wrap_gaps(df, ring=C.RING_LENGTH_M):
    out = df.copy()
    for col in ('cam_leader_gap', 'cam_follower_gap'):
        neg = out[col] < 0
        out.loc[neg, col] = out.loc[neg, col] + ring
        if (out[col] <= 0).any():
            raise DataIntegrityError(col + ' not positive after adding the ring length')
    return out


def decimate(df, factor=C.DECIMATION):
    out = df[df['frame'] % factor == 0].copy()
    out['step'] = (out['frame'] // factor).astype(np.int64)
    out['time'] = out['frame'] / float(C.RAW_HZ)
    return out


def load_experiment(data_dir, exp, allow_test=False, expected_md5=None, usable_interval=None):
    check_access(exp, allow_test)
    path = csv_path(data_dir, exp)
    want = C.DATA_MD5[exp] if expected_md5 is None else expected_md5
    got = file_md5(path)
    if got != want:
        raise DataIntegrityError('md5 of ' + path + ' is ' + got + ', expected ' + want)
    df = pd.read_csv(path, dtype={'veh_id': str, 'leader_id': str, 'follower_id': str})
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise DataIntegrityError('missing columns: ' + ', '.join(missing))
    df['frame'] = np.rint(df['timestamp'].to_numpy() * C.RAW_HZ).astype(np.int64)
    lo, hi = C.USABLE_INTERVAL_S[exp] if usable_interval is None else usable_interval
    f_lo = int(round(lo * C.RAW_HZ))
    f_hi = int(round(hi * C.RAW_HZ))
    df = df[(df['frame'] >= f_lo) & (df['frame'] < f_hi)]
    df = fix_wrap_gaps(df)
    df = decimate(df)
    return df.sort_values(['veh_id', 'step']).reset_index(drop=True)


def leader_map(df):
    n = df.groupby('veh_id')['leader_id'].nunique()
    if (n != 1).any():
        raise DataIntegrityError('leader_id is not constant for ' + ', '.join(n[n != 1].index))
    return df.groupby('veh_id')['leader_id'].first().to_dict()


def follower_map(leaders):
    out = {}
    for vid, lead in leaders.items():
        if lead in out:
            raise DataIntegrityError('two vehicles follow ' + lead)
        out[lead] = vid
    return out


def _walk(start, nxt, n):
    seq = []
    cur = start
    for _ in range(n):
        cur = nxt[cur]
        seq.append(cur)
    return tuple(seq)


def make_windows(df, exp, n_leaders=C.N_LEADERS_DEFAULT, n_followers=C.N_FOLLOWERS_DEFAULT,
                 length=C.WINDOW_LENGTH_S, stride=C.WINDOW_STRIDE_S, usable_interval=None):
    lo, hi = C.USABLE_INTERVAL_S[exp] if usable_interval is None else usable_interval
    leaders = leader_map(df)
    followers = follower_map(leaders)
    vids = sorted(leaders)
    if n_leaders + n_followers + 1 > len(vids):
        raise ValueError('platoon of %d vehicles needs more than the %d available' % (n_leaders + n_followers + 1, len(vids)))
    starts = []
    k = 0
    while lo + k * stride + length <= hi + 1e-9:
        starts.append(lo + k * stride)
        k += 1
    wins = []
    for t0 in starts:
        for ego in vids:
            wins.append({'exp': exp, 'ego': ego, 't0': t0, 't1': t0 + length,
                         'leaders': _walk(ego, leaders, n_leaders),
                         'followers': _walk(ego, followers, n_followers)})
    return wins


def window_arrays(df, window):
    order = list(window['leaders'][::-1]) + [window['ego']] + list(window['followers'])
    k0 = int(round(window['t0'] / C.SIM_DT_S))
    k1 = int(round(window['t1'] / C.SIM_DT_S))
    steps = np.arange(k0, k1)
    sub = df[df['veh_id'].isin(order) & (df['step'] >= k0) & (df['step'] < k1)]
    piv = {c: sub.pivot(index='step', columns='veh_id', values=c).reindex(index=steps, columns=order)
           for c in ('cam_distance', 'cam_velocity', 'cam_acceleration', 'cam_leader_gap')}
    for c, p in piv.items():
        if p.isna().to_numpy().any():
            raise DataIntegrityError('missing samples in window for ' + c)
    lengths = sub.groupby('veh_id')['length'].first().reindex(order).to_numpy(dtype=float)
    gap = piv['cam_leader_gap'].to_numpy().T
    x = np.empty_like(gap)
    x[0] = piv['cam_distance'][order[0]].to_numpy()
    for i in range(1, len(order)):
        x[i] = x[i - 1] - lengths[i - 1] - gap[i]
    return {'vehicles': tuple(order), 'steps': steps, 'x': x,
            'v': piv['cam_velocity'].to_numpy().T, 'a': piv['cam_acceleration'].to_numpy().T,
            'gap': gap, 'length': lengths}
