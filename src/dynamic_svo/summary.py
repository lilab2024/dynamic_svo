# Summary of evaluation results (analysis_plan.md sections 1, 6, 7, 8.2; D037, D084 to D086, D090, D091).
import csv
import os
import re

import numpy as np

from . import constants as C
from . import stats as ST

TRAIN_RE = re.compile('^train_([a-z0-9_]+)_(V[0-5])_s([0-9]+)_[0-9a-f]{8}(_r[0-9]+)?$')
FLOAT_KEYS = ('far', 'speed_std', 'spacing_std', 'min_gap_ego', 'ttc_p05', 'shield_share', 'infeasible_steps',
              'h_negative_steps', 'mean_speed', 'flow_vph', 'pair_ratio_0', 'pair_ratio_1', 'pair_ratio_2', 'pair_ratio_3',
              'pair_ratio_4', 'pair_ratio_5')


def read_metrics(path):
    with open(path, encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        d = {k: float(r[k]) for k in FLOAT_KEYS if k in r}
        d['collision'] = r['collision'] == 'True'
        d['cluster'] = r['cluster']
        out[r['scenario']] = d
    return out


def collect(eval_dirs):
    # returns ({target: {scenario: row}}, cluster_of)
    data = {}
    cluster_of = {}
    for d in eval_dirs:
        for f in sorted(os.listdir(d)):
            if f.startswith('metrics_') and f.endswith('.csv'):
                tgt = f[len('metrics_'):-len('.csv')]
                if tgt in data:
                    raise ValueError('target evaluated twice: ' + tgt)
                data[tgt] = read_metrics(os.path.join(d, f))
                for s, r in data[tgt].items():
                    cluster_of[s] = r['cluster']
    return data, cluster_of


def group_trained(data):
    # {(arch, variant): {seed: target}}; a later attempt (_rN) of a seed replaces an earlier one
    groups = {}
    for tgt in data:
        m = TRAIN_RE.match(tgt)
        if not m:
            continue
        arch, variant, seed, retry = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        att = int(retry[2:]) if retry else 0
        cur = groups.setdefault((arch, variant), {}).get(seed)
        if cur is None or cur[1] < att:
            groups[(arch, variant)][seed] = (tgt, att)
    return {k: {s: t for s, (t, _) in v.items()} for k, v in groups.items()}


def metric(data, tgt, key):
    return {s: r[key] for s, r in data[tgt].items()}


def averaged(data, targets, key):
    return ST.seed_average([metric(data, t, key) for t in targets])


def relative_change(a, b):
    keys = sorted(set(a) & set(b))
    return {k: 100.0 * (a[k] - b[k]) / b[k] for k in keys if b[k] != 0}


def summarize(data, cluster_of, archs=C.LEARNED_ARCHS):
    groups = group_trained(data)
    human = metric(data, 'human_idm', 'far')
    out = {'controllers': {}, 'H1': {}, 'family': {}, 'H2_supported': {}, 'H5': {}, 'efficiency': {}, 'seeds': {}}
    ctrl_far = {}
    for b in ('human_idm', 'acc', 'follower_stopper', 'pi_saturation'):
        if b in data:
            ctrl_far[b] = metric(data, b, 'far')
            out['controllers'][b] = _controller_summary(data, [b])
    for arch in archs:
        sa = {}
        for v in C.VARIANTS:
            seeds = groups.get((arch, v), {})
            out['seeds'][arch + ':' + v] = sorted(seeds)
            if not seeds:
                continue
            tg = [seeds[s] for s in sorted(seeds)]
            sa[v] = averaged(data, tg, 'far')
            out['controllers'][arch + ':' + v] = _controller_summary(data, tg)
        if 'V4' in sa:
            r = ST.paired_bootstrap(sa['V4'], human, cluster_of)
            r['p'] = r['p_less']
            r['supported'] = r['p'] <= 0.05
            out['H1'][arch] = r
            for b in ('acc', 'follower_stopper', 'pi_saturation'):
                if b in ctrl_far:
                    r = ST.paired_bootstrap(sa['V4'], ctrl_far[b], cluster_of)
                    r['p'] = r['p_two_sided']
                    out['H5'][arch + ':V4-' + b] = r
        if all(v in sa for v in C.VARIANTS[:6]):
            fam = ST.family_tests(sa, cluster_of, arch)
            out['family'].update(fam)
            out['H2_supported'][arch] = all(fam[arch + ':V4-V%d' % i]['supported'] for i in range(4))
    out['H4_count'] = sum(1 for v in out['H2_supported'].values() if v)
    for name, c in out['controllers'].items():
        tg = c['targets']
        for key in ('mean_speed', 'flow_vph'):
            ctrl = ST.seed_average([metric(data, t, key) for t in tg])
            rel = relative_change(ctrl, metric(data, 'human_idm', key))
            zero = {k: 0.0 for k in rel}
            r = ST.paired_bootstrap(rel, zero, cluster_of)
            out['efficiency'][name + ':' + key] = {'mean_pct': r['mean_diff'], 'ci95': r['ci95']}
    return out


def _controller_summary(data, targets):
    coll = sum(1 for t in targets for r in data[t].values() if r['collision'])
    res = {'targets': list(targets), 'collision_scenarios': coll, 'safety_gate_passed': coll == 0}
    for key in ('far', 'speed_std', 'spacing_std', 'min_gap_ego', 'ttc_p05', 'shield_share', 'infeasible_steps',
                'h_negative_steps', 'mean_speed', 'flow_vph'):
        avg = averaged(data, targets, key)
        vals = np.array(list(avg.values()), dtype=float)
        res[key + '_mean'] = float(np.mean(vals[np.isfinite(vals)])) if np.isfinite(vals).any() else float('nan')
    res['min_gap_ego_min'] = float(min(r['min_gap_ego'] for t in targets for r in data[t].values()))
    return res
