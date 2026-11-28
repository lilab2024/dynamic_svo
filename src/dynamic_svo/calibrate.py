# IDM calibration per driver and instruction type on development data only
# (analysis_plan.md section 4.3; D018, D021, D033, D046).
import numpy as np
from scipy.optimize import differential_evolution

from . import constants as C
from . import data as D
from . import sim as S

PARAM_NAMES = ('v0', 'T', 's0', 'a', 'b')


def regime_experiments(regime):
    return tuple(e for e in C.DEV_SET if C.INSTRUCTION[e] == regime)


def segment_bounds(interval, length=C.CAL_SEGMENT_S):
    lo, hi = interval
    k_lo = int(round(lo / C.SIM_DT_S))
    k_hi = int(round(hi / C.SIM_DT_S))
    n = int(round(length / C.SIM_DT_S))
    out = []
    k = k_lo
    while k + n <= k_hi:
        out.append((k, k + n))
        k += n
    return out


def stack_segments(segs):
    return {'lead_x': np.stack([s['lead_x'] for s in segs]), 'lead_v': np.stack([s['lead_v'] for s in segs]),
            'lead_len': np.array([s['lead_len'] for s in segs], dtype=float),
            'x0': np.array([s['x0'] for s in segs], dtype=float), 'v0': np.array([s['v0'] for s in segs], dtype=float),
            'gap': np.stack([s['gap'] for s in segs]), 'n_segments': len(segs)}


def driver_segments(loader, driver, regime, experiments=None, intervals=None):
    exps = regime_experiments(regime) if experiments is None else tuple(experiments)
    for e in exps:
        D.check_access(e)
    intervals = C.USABLE_INTERVAL_S if intervals is None else intervals
    segs = []
    used = []
    for e in exps:
        df = loader(e)
        if driver not in set(df['veh_id']):
            continue
        used.append(e)
        lead = D.leader_map(df)[driver]
        me = df[df['veh_id'] == driver].set_index('step').sort_index()
        ld = df[df['veh_id'] == lead].set_index('step').sort_index()
        lead_len = float(ld['length'].iloc[0])
        for k0, k1 in segment_bounds(intervals[e]):
            steps = np.arange(k0, k1)
            m = me.reindex(steps)
            l = ld.reindex(steps)
            if m['cam_distance'].isna().any() or l['cam_distance'].isna().any():
                raise D.DataIntegrityError('missing samples for driver ' + driver + ' in ' + e)
            gap = m['cam_leader_gap'].to_numpy(dtype=float)
            x_self = m['cam_distance'].to_numpy(dtype=float)
            # leader position in the follower frame, consistent with the corrected gap (F013, D039)
            lead_x = x_self + gap + lead_len
            segs.append({'lead_x': lead_x, 'lead_v': l['cam_velocity'].to_numpy(dtype=float), 'lead_len': lead_len,
                         'x0': x_self[0], 'v0': float(m['cam_velocity'].iloc[0]), 'gap': gap})
    if not segs:
        return {'n_segments': 0, 'experiments': tuple(used)}
    out = stack_segments(segs)
    out['experiments'] = tuple(used)
    return out


def params_matrix(plist):
    return np.array([[p[k] for k in PARAM_NAMES] for p in plist], dtype=float)


def gap_rmse(P, sd):
    P = np.atleast_2d(np.asarray(P, dtype=float))
    p = {k: P[:, i][:, None] for i, k in enumerate(PARAM_NAMES)}
    n_seg, T = sd['gap'].shape
    x = np.broadcast_to(sd['x0'][None, :], (P.shape[0], n_seg)).copy()
    v = np.broadcast_to(sd['v0'][None, :], (P.shape[0], n_seg)).copy()
    err2 = np.zeros(P.shape[0])
    for k in range(T):
        gap = sd['lead_x'][None, :, k] - sd['lead_len'][None, :] - x
        err2 += ((gap - sd['gap'][None, :, k]) ** 2).sum(axis=1)
        if k == T - 1:
            break
        a = S.idm_accel(v, sd['lead_v'][None, :, k], gap, p)
        x, v = S.ballistic_step(x, v, a)
    return np.sqrt(err2 / (n_seg * T))


def calibrate_segments(sd, seed=C.CAL_SEED, maxiter=C.CAL_MAXITER, popsize=C.CAL_POPSIZE, tol=C.CAL_TOL):
    bounds = [C.IDM_BOUNDS[k] for k in PARAM_NAMES]

    def f(X):
        return gap_rmse(np.asarray(X).T, sd)

    res = differential_evolution(f, bounds, seed=seed, maxiter=maxiter, popsize=popsize, tol=tol,
                                 vectorized=True, updating='deferred', polish=False)
    params = {k: float(v) for k, v in zip(PARAM_NAMES, res.x)}
    return {'params': params, 'rmse': float(gap_rmse(res.x[None, :], sd)[0]), 'nfev': int(res.nfev),
            'nit': int(res.nit), 'success': bool(res.success), 'n_segments': int(sd['n_segments'])}


def apply_fallback(results, drivers):
    out = dict(results)
    for d in drivers:
        have = [r for r in ('I', 'II') if (d, r) in results]
        if not have:
            raise ValueError('driver ' + d + ' has no development data in any instruction type')
        for r in ('I', 'II'):
            if (d, r) not in results:
                other = have[0]
                out[(d, r)] = dict(results[(d, other)])
                out[(d, r)]['fallback_from'] = other
    return out
