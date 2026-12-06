# Tests for dynamic_svo.paper_supplement (D099, D100).
import csv
import json
import os

import pytest

from dynamic_svo import constants as C
from dynamic_svo import paper_supplement as PS

COLS = ['scenario', 'cluster', 'collision', 'far', 'speed_std', 'spacing_std', 'min_gap_ego', 'ttc_p05', 'shield_share', 'infeasible_steps',
        'h_negative_steps', 'mean_speed', 'flow_vph'] + ['pair_ratio_%d' % i for i in range(6)]


def _metrics(path, base):
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for j, s in enumerate(('B_30_01', 'B_30_02')):
            pr = [base + 0.1 * i for i in range(6)]
            if j == 1:
                pr[0] = float('nan')
            w.writerow([s, 'B_30', 'False', base + j, 1, 1, 2, 9, 0.1, 0, 0, 3, 900] + pr)


def _make(tmp_path):
    rr = tmp_path / 'res'
    ev = rr / 'eval_x'
    os.makedirs(ev)
    os.makedirs(rr / 'study_abcdef12')
    for i, b in enumerate(PS.BASELINES):
        _metrics(ev / ('metrics_' + b + '.csv'), 1.0 + i)
    jobs = {}
    ctrl, fam = {}, {}
    for a in C.LEARNED_ARCHS:
        for v in range(6):
            for s in range(3):
                k = '%s_V%d_s%d' % (a, v, s)
                att = 1 if (a == 'diffusion' and v == 4 and s == 0) else 0
                jobs[k] = ['finished', att]
                rid = 'train_' + k + '_abcdef12' + ('_r1' if att else '')
                _metrics(ev / ('metrics_' + rid + '.csv'), 0.5 + 0.1 * s)
                os.makedirs(rr / rid)
                hist = [{'clipped_share': 0.0}, {'clipped_share': 0.02 if v == 3 else 0.0}]
                with open(rr / rid / 'train_log.json', 'w', encoding='utf-8') as fh:
                    json.dump({'follower_grad_norm': 0.0 if v == 0 else 0.1 * (s + 1), 'history': hist, 'diverged': False}, fh)
            ctrl[a + ':V%d' % v] = {k2: 0.5 for k2 in ('speed_std_mean', 'spacing_std_mean', 'shield_share_mean', 'infeasible_steps_mean',
                                                      'h_negative_steps_mean', 'ttc_p05_mean')}
            ctrl[a + ':V%d' % v].update({'min_gap_ego_min': 1.833, 'collision_scenarios': 0})
        for x in PS.FAMILY:
            fam[a + ':' + x] = {'p': 0.0001, 'p_holm': 0.2309}
    for b in PS.BASELINES:
        ctrl[b] = dict(ctrl['lstm:V0'])
    os.makedirs(rr / 'sum_x')
    with open(rr / 'sum_x' / 'summary.json', 'w', encoding='utf-8') as fh:
        json.dump({'controllers': ctrl, 'family': fam}, fh)
    with open(rr / 'study_abcdef12' / 'study_status.json', 'w', encoding='utf-8') as fh:
        json.dump({'jobs': jobs}, fh)
    return str(rr)


def test_build(tmp_path):
    rr = _make(tmp_path)
    f = PS.build(rr, 'sum_x', ['eval_x'], 'study_abcdef12')
    pairs = f['tab_sup_pairs.tex']
    assert 'Human driver (IDM) & 1.000 & 1.100 & 1.200 & 1.300 & 1.400 & 1.500 & 1.500' in pairs
    assert 'LSTM & 0.600 & 0.700' in pairs
    seeds = f['tab_sup_seeds.tex']
    assert 'Diffusion & 1.000--1.200' in seeds
    pv = f['tab_sup_pvalues.tex']
    assert '$<$0.001 / 0.231' in pv and pv.count('V5$-$V4') == 1
    tr = f['tab_sup_training.tex']
    assert 'TCN & 15 & 0.1--0.3 & 0 & 0.0020 & 0.0200 & 0' in tr
    assert f['tab_sup_safety.tex'].count('SanDRA-Qwen V') == 6


def test_main_refuses_to_overwrite(tmp_path):
    rr = _make(tmp_path)
    out = str(tmp_path / 'out')
    os.makedirs(out)
    args = ['--results-root', rr, '--test-summary', 'sum_x', '--eval-runs', 'eval_x', '--study-id', 'study_abcdef12', '--out', out]
    assert PS.main(args) == 0
    assert len(os.listdir(out)) == 5
    with pytest.raises(FileExistsError):
        PS.main(args)
