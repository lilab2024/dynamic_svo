# Training samples from development experiments (D058): one start per second for every vehicle as ego,
# 3 s of recorded history before the start and 5 s of replayed leaders after it.
import numpy as np
import torch

from . import calibrate as K
from . import constants as C
from . import data as D
from . import features as FT


def _chain(df):
    lead = D.leader_map(df)
    fol = D.follower_map(lead)
    return lead, fol


def build(loader, idm_params, experiments=C.DEV_SET, intervals=None):
    intervals = C.USABLE_INTERVAL_S if intervals is None else intervals
    H = C.HISTORY_STEPS
    R = C.ROLLOUT_STEPS
    out = {k: [] for k in ('hist', 'target', 'lead_x', 'lead_v', 'x0', 'v0', 'v_prev0', 'lengths', 'idm', 'meta')}
    for e in experiments:
        D.check_access(e)
        df = loader(e)
        regime = C.INSTRUCTION[e]
        lead, fol = _chain(df)
        piv = {c: df.pivot(index='step', columns='veh_id', values=c) for c in ('cam_distance', 'cam_velocity', 'cam_leader_gap')}
        lengths_all = df.groupby('veh_id')['length'].first()
        lo, hi = intervals[e]
        k_lo = int(round(lo / C.SIM_DT_S))
        k_hi = int(round(hi / C.SIM_DT_S))
        for ego in sorted(lead):
            l1 = lead[ego]
            l2 = lead[l1]
            l3 = lead[l2]
            f1 = fol[ego]
            f2 = fol[f1]
            order = [l3, l2, l1, ego, f1, f2]
            if len(set(order)) < 6:
                continue
            V = piv['cam_velocity'][order].to_numpy()
            G = piv['cam_leader_gap'][order].to_numpy()
            X = piv['cam_distance'][order].to_numpy()
            steps = piv['cam_velocity'].index.to_numpy()
            L = lengths_all[order].to_numpy(dtype=float)
            for k0 in range(k_lo + H, k_hi - R, C.SAMPLE_STRIDE_STEPS):
                i0 = int(np.searchsorted(steps, k0))
                if steps[i0] != k0:
                    continue
                sl = slice(i0 - H + 1, i0 + 1)
                v_h = torch.tensor(V[sl])
                g_h = torch.tensor(G[sl])
                v_hp = torch.tensor(V[i0 - H:i0])
                g_h = torch.cat([torch.full((H, 1), float('inf'), dtype=g_h.dtype), g_h[:, 1:]], dim=1)
                hist = FT.step_features(v_h, g_h, v_hp)
                # positions in one frame: front leader from data, others from corrected gaps
                xs = np.empty((6, R + 1))
                xs[0] = X[i0:i0 + R + 1, 0]
                for j in range(1, 6):
                    xs[j] = xs[j - 1] - L[j - 1] - G[i0:i0 + R + 1, j]
                out['hist'].append(hist)
                out['target'].append((V[i0 + 1, 3] - V[i0, 3]) / C.SIM_DT_S)
                out['lead_x'].append(xs[0:3])
                out['lead_v'].append(V[i0:i0 + R + 1, 0:3].T)
                out['x0'].append(xs[3:6, 0])
                out['v0'].append(V[i0, 3:6])
                out['v_prev0'].append(V[i0 - 1, 0:6])
                out['lengths'].append(L)
                out['idm'].append([[idm_params[d + '|' + regime]['params'][n] for n in K.PARAM_NAMES] for d in (f1, f2)])
                out['meta'].append((e, ego, int(k0)))
    if not out['meta']:
        raise ValueError('no training samples')
    t = {k: torch.tensor(np.array(out[k]), dtype=torch.float64) for k in ('target', 'lead_x', 'lead_v', 'x0', 'v0', 'v_prev0', 'lengths', 'idm')}
    t['hist'] = torch.stack(out['hist']).to(torch.float64)
    t['meta'] = out['meta']
    return t
