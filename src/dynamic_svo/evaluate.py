# Evaluation of controllers on scenario windows (analysis_plan.md sections 4, 6; D017, D034, D081 to D083, D089).
import csv
import os

import numpy as np
import torch

from . import calibrate as K
from . import classical as CL
from . import constants as C
from . import data as D
from . import diffsim as T
from . import features as FT
from . import metrics as MT
from . import models as M

BASELINES = ('human_idm', 'acc', 'follower_stopper', 'pi_saturation')


def build_windows(loader, idm_params, experiments, intervals=None, allow_test=False):
    intervals = C.USABLE_INTERVAL_S if intervals is None else intervals
    rows = {k: [] for k in ('x', 'v', 'length', 'idm_f', 'idm_ego', 'pre_lead', 'pre_ego')}
    meta = []
    for e in experiments:
        D.check_access(e, allow_test=allow_test)
        df = loader(e)
        regime = C.INSTRUCTION[e]
        piv_v = df.pivot(index='step', columns='veh_id', values='cam_velocity')
        lo = int(round(intervals[e][0] / C.SIM_DT_S))
        for w in D.make_windows(df, e, usable_interval=intervals[e]):
            arr = D.window_arrays(df, w)
            k0 = int(round(w['t0'] / C.SIM_DT_S))
            n = C.AVG_WINDOW_STEPS
            pre = {}
            for name, vid in (('pre_lead', w['leaders'][0]), ('pre_ego', w['ego'])):
                hist = piv_v[vid].loc[max(lo, k0 - n):k0 - 1].to_numpy(dtype=float)
                buf = np.full(n, np.nan)
                if len(hist):
                    buf[n - len(hist):] = hist
                pre[name] = buf
            rows['x'].append(arr['x'])
            rows['v'].append(arr['v'])
            rows['length'].append(arr['length'])
            rows['idm_f'].append([[idm_params[f + '|' + regime]['params'][p] for p in K.PARAM_NAMES] for f in w['followers']])
            rows['idm_ego'].append([idm_params[w['ego'] + '|' + regime]['params'][p] for p in K.PARAM_NAMES])
            rows['pre_lead'].append(pre['pre_lead'])
            rows['pre_ego'].append(pre['pre_ego'])
            meta.append({'exp': e, 't0': w['t0'], 'ego': w['ego'], 'scenario': e + '_' + str(int(w['t0'])) + '_' + w['ego'],
                         'cluster': e + '_' + str(int(w['t0']))})
    out = {k: torch.tensor(np.array(v), dtype=torch.float64) for k, v in rows.items()}
    out['meta'] = meta
    return out


def _slice(W, idx, device, dtype):
    return {k: W[k][idx].to(device=device, dtype=dtype) for k in W if k != 'meta'}


def make_policy(name, w, model=None, device='cpu', dtype=torch.float64):
    if name == 'human_idm':
        p = {n: w['idm_ego'][:, i] for i, n in enumerate(K.PARAM_NAMES)}
        return lambda o: T.idm_accel(o['v'][:, 3], o['v'][:, 2], o['gap'][:, 3], p), False
    if name == 'acc':
        return CL.acc_controller(), True
    if name == 'follower_stopper':
        return CL.follower_stopper(w['pre_lead']), True
    if name == 'pi_saturation':
        return CL.pi_saturation(w['pre_ego']), True
    if model is not None:
        mdtype = next(model.parameters()).dtype
        return FT.EvalPolicy(model, batch=w['x'].shape[0], dtype=mdtype, device=device), True
    raise ValueError('unknown controller ' + str(name))


def run_controller(W, name, model=None, chunk=256, device='cpu', dtype=torch.float64):
    n = W['x'].shape[0]
    T_steps = W['x'].shape[2] - 1
    results = []
    for s in range(0, n, chunk):
        idx = torch.arange(s, min(n, s + chunk))
        w = _slice(W, idx, device, dtype)
        policy, shielded = make_policy(name, w, model, device, dtype)
        idm_f = {p: w['idm_f'][:, :, i] for i, p in enumerate(K.PARAM_NAMES)}
        with torch.no_grad():
            if model is not None:
                model.eval()
            r = T.simulate(w['x'][:, :3], w['v'][:, :3], w['x'][:, 3:, 0], w['v'][:, 3:, 0], w['length'], policy, idm_f,
                           T_steps, shield_ego=shielded, ego_rec=(w['x'][:, 3], w['v'][:, 3]), warmup=C.WARMUP_STEPS)
        x, v = r['x'].cpu().numpy(), r['v'].cpu().numpy()
        sa, si = r['shield_active'].cpu().numpy(), r['shield_infeasible'].cpu().numpy()
        L = w['length'].cpu().numpy()
        for j, gi in enumerate(idx.tolist()):
            m = MT.scenario_metrics(x[j], v[j], L[j], sa[j], si[j])
            m.update(W['meta'][gi])
            results.append(m)
    return results


def load_trained(run_dir, model_kwargs=None, device='cpu'):
    import json
    with open(os.path.join(run_dir, 'provenance.json'), encoding='utf-8') as fh:
        s = json.load(fh)['settings']
    model = M.build(s['arch'], **(model_kwargs or {}))
    state = torch.load(os.path.join(run_dir, 'model.pt'), map_location='cpu', weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith('backbone.') for k in missing):
        raise ValueError('state does not match the architecture: missing ' + str(missing[:3]) + ' unexpected ' + str(unexpected[:3]))
    return model.to(device=device, dtype=torch.float32).eval(), s


def write_csv(path, rows):
    keys = ['scenario', 'cluster', 'exp', 't0', 'ego'] + sorted(k for k in rows[0] if k not in ('scenario', 'cluster', 'exp', 't0', 'ego'))
    with open(path, 'x', encoding='utf-8', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, lineterminator=chr(10))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r[k] for k in keys})
