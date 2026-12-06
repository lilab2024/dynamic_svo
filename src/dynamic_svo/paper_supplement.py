# Supplementary tables of the manuscript (appendix): pairwise amplification ratios, safety-layer statistics, variation
# across seeds, unadjusted and Holm-adjusted p-values, and training diagnostics (D087, D099, D100).
# Usage: python -m dynamic_svo.paper_supplement --results-root RR --test-summary RUN --eval-runs RUN1,RUN2,... --study-id STUDY --out OUT_DIR
import argparse
import hashlib
import json
import math
import os

from . import constants as C
from . import summary as SU

ARCH_NAME = {'lstm': 'LSTM', 'tcn': 'TCN', 'transformer': 'Transformer', 'diffusion': 'Diffusion', 'vadv2': 'VADv2',
             'qwen': 'Qwen', 'sandra_qwen': 'SanDRA-Qwen'}
BASE_NAME = {'human_idm': 'Human driver (IDM)', 'acc': 'ACC', 'follower_stopper': 'FollowerStopper', 'pi_saturation': 'PI with saturation'}
BASELINES = ('human_idm', 'acc', 'follower_stopper', 'pi_saturation')
PAIRS = ('$L_1\\to$ego', 'ego$\\to F_1$', '$F_1\\to F_2$', '$F_2\\to F_3$', '$F_3\\to F_4$', '$F_4\\to F_5$')
FAMILY = ('V4-V0', 'V4-V1', 'V4-V2', 'V4-V3', 'V5-V0', 'V5-V1', 'V5-V2', 'V5-V3', 'V5-V4')
NL = chr(10)
BS = chr(92)


def num(x, d=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return '--'
    s = ('%.' + str(d) + 'f') % x
    return (BS + 'ensuremath{-}' + s[1:]) if s.startswith('-') else s


def pv(p):
    return '$<$0.001' if p < 0.001 else '%.3f' % p


def nanmean(xs):
    v = [x for x in xs if isinstance(x, float) and math.isfinite(x)]
    return sum(v) / len(v) if v else float('nan')


def seed_mean(data, targets, key):
    # per scenario mean over seeds (finite values only), then mean over scenarios
    scen = set(data[targets[0]])
    for t in targets[1:]:
        scen &= set(data[t])
    return nanmean([nanmean([data[t][s][key] for t in targets]) for s in sorted(scen)])


def wrap(colspec, head, rows, sep=None):
    out = [BS + 'setlength{' + BS + 'tabcolsep}{3pt}', BS + 'begin{tabular}{' + colspec + '}', BS + 'toprule',
           ' & '.join(head) + ' ' + BS + BS, BS + 'midrule']
    for r in rows:
        out.append(BS + 'midrule' if r is None else ' & '.join(r) + ' ' + BS + BS)
    out += [BS + 'bottomrule', BS + 'end{tabular}']
    return NL.join(out) + NL


def controllers(data):
    groups = SU.group_trained(data)
    rows = [(BASE_NAME[b], [b]) for b in BASELINES if b in data]
    v4 = [(ARCH_NAME[a], [groups[(a, 'V4')][s] for s in sorted(groups[(a, 'V4')])]) for a in C.LEARNED_ARCHS]
    return rows, v4, groups


def tab_pairs(data):
    base, v4, _ = controllers(data)
    rows = [[n] + [num(seed_mean(data, t, 'pair_ratio_%d' % i)) for i in range(6)] + [num(seed_mean(data, t, 'far'))] for n, t in base]
    rows.append(None)
    rows += [[n] + [num(seed_mean(data, t, 'pair_ratio_%d' % i)) for i in range(6)] + [num(seed_mean(data, t, 'far'))] for n, t in v4]
    return wrap('l' + 'r' * 7, ['Controller'] + list(PAIRS) + ['FAR'], rows)


def tab_safety(summ):
    c = summ['controllers']
    keys = ('speed_std_mean', 'spacing_std_mean', 'shield_share_mean', 'infeasible_steps_mean', 'h_negative_steps_mean', 'ttc_p05_mean')
    rows = []
    for b in BASELINES:
        rows.append([BASE_NAME[b]] + [num(c[b][k]) for k in keys] + [num(c[b]['min_gap_ego_min'], 2), str(c[b]['collision_scenarios'])])
    for a in C.LEARNED_ARCHS:
        rows.append(None)
        for v in C.VARIANTS:
            k = c[a + ':' + v]
            rows.append([ARCH_NAME[a] + ' ' + v] + [num(k[x]) for x in keys] + [num(k['min_gap_ego_min'], 2), str(k['collision_scenarios'])])
    head = ['Controller', 'Speed std (m/s)', 'Spacing std (m)', 'Shield share', 'Infeasible steps', '$h<0$ steps', 'TTC p05 (s)',
            'Min gap (m)', 'Coll.']
    return wrap('l' + 'r' * 8, head, rows)


def tab_seeds(data):
    groups = SU.group_trained(data)
    rows = []
    for a in C.LEARNED_ARCHS:
        cells = [ARCH_NAME[a]]
        for v in C.VARIANTS:
            g = groups[(a, v)]
            vals = [seed_mean(data, [g[s]], 'far') for s in sorted(g)]
            cells.append(num(min(vals)) + '--' + num(max(vals)))
        rows.append(cells)
    return wrap('l' + 'c' * 6, ['Architecture'] + list(C.VARIANTS), rows)


def tab_pvalues(summ):
    fam = summ['family']
    head = ['Comparison'] + [ARCH_NAME[a] for a in C.LEARNED_ARCHS]
    rows = []
    for x in FAMILY:
        rows.append([x.replace('-', '$-$')] + [pv(fam[a + ':' + x]['p']) + ' / ' + pv(fam[a + ':' + x]['p_holm']) for a in C.LEARNED_ARCHS])
    return wrap('l' + 'c' * 7, head, rows)


def tab_training(results_root, study_id):
    with open(os.path.join(results_root, study_id, 'study_status.json'), encoding='utf-8') as fh:
        jobs = json.load(fh)['jobs']
    per = {}
    for k in sorted(jobs):
        att = jobs[k][1]
        rid = 'train_' + k + '_' + study_id.split('_')[-1] + ('' if att == 0 else '_r' + str(att))
        with open(os.path.join(results_root, rid, 'train_log.json'), encoding='utf-8') as fh:
            tl = json.load(fh)
        a, v = k.split('_V')[0], 'V' + k.split('_V')[1][0]
        per.setdefault(a, []).append((v, tl))
    rows = []
    for a in C.LEARNED_ARCHS:
        soc = [tl for v, tl in per[a] if v != 'V0']
        g = [tl['follower_grad_norm'] for tl in soc]
        clip = [nanmean([float(h['clipped_share']) for h in tl['history']]) for tl in soc]
        clip_max = max(max(float(h['clipped_share']) for h in tl['history']) for tl in soc)
        div = sum(1 for v, tl in per[a] if tl.get('diverged'))
        rows.append([ARCH_NAME[a], str(len(soc)), '%.3g' % min(g) + '--' + '%.3g' % max(g), sum(1 for x in g if x == 0.0).__str__(),
                     num(nanmean(clip), 4), num(clip_max, 4), str(div)])
    head = ['Architecture', 'Runs (V1--V5)', 'Follower gradient norm', 'Zero norms', 'Clipped share (mean)', 'Clipped share (max)', 'Diverged']
    return wrap('lrcrrrr', head, rows)


def build(results_root, test_summary, eval_runs, study_id):
    with open(os.path.join(results_root, test_summary, 'summary.json'), 'rb') as fh:
        b = fh.read()
    summ = json.loads(b.decode('utf-8'))
    data, _ = SU.collect([os.path.join(results_root, r) for r in eval_runs])
    hd = ('% Generated by dynamic_svo.paper_supplement; do not edit by hand.' + NL + '% ' + test_summary + ' md5 ' + hashlib.md5(b).hexdigest() +
          '; metrics of ' + ', '.join(eval_runs) + '; training logs of ' + study_id + NL)
    return {'tab_sup_pairs.tex': hd + tab_pairs(data), 'tab_sup_safety.tex': hd + tab_safety(summ), 'tab_sup_seeds.tex': hd + tab_seeds(data),
            'tab_sup_pvalues.tex': hd + tab_pvalues(summ), 'tab_sup_training.tex': hd + tab_training(results_root, study_id)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-root', required=True)
    ap.add_argument('--test-summary', required=True)
    ap.add_argument('--eval-runs', required=True)
    ap.add_argument('--study-id', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    files = build(a.results_root, a.test_summary, [r for r in a.eval_runs.split(',') if r], a.study_id)
    for name in files:
        if os.path.exists(os.path.join(a.out, name)):
            raise FileExistsError(os.path.join(a.out, name))
    for name, text in sorted(files.items()):
        with open(os.path.join(a.out, name), 'x', encoding='utf-8', newline='') as fh:
            fh.write(text)
        print(name, len(text.encode('utf-8')), hashlib.md5(text.encode('utf-8')).hexdigest())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
