# Tests for dynamic_svo.paper_settings_tables (D095, D099).
import json
import os

import pytest

from dynamic_svo import constants as C
from dynamic_svo import paper_settings_tables as PS


def _make(tmp_path, change_hyper=None, n_params_diff=False):
    rr = tmp_path / 'res'
    os.makedirs(rr / 'study_x' )
    os.makedirs(rr / 'cal')
    idm = {}
    for d in ('01', '02'):
        idm[d + '|I'] = {'params': {'v0': 20.0, 'T': 1.5, 's0': 2.0, 'a': 1.0, 'b': 2.0}, 'rmse': 1.234, 'experiments': ['A']}
    idm['01|II'] = {'params': {'v0': 11.0, 'T': 0.6, 's0': 3.0, 'a': 2.0, 'b': 4.0}, 'rmse': 0.7, 'experiments': ['G']}
    idm['02|II'] = {'params': dict(idm['02|I']['params']), 'rmse': 1.234, 'experiments': []}
    with open(rr / 'cal' / 'idm_params.json', 'w', encoding='utf-8') as fh:
        json.dump(idm, fh)
    jobs = {}
    for a in C.LEARNED_ARCHS:
        for v in range(6):
            for s in range(3):
                k = '%s_V%d_s%d' % (a, v, s)
                att = 1 if (a == 'diffusion' and v == 4 and s == 0) else 0
                jobs[k] = ['finished', att]
                rid = 'train_' + k + '_x' + ('_r1' if att else '')
                os.makedirs(rr / rid)
                h = dict(C.TRAIN_DEFAULTS[a])
                if change_hyper == a and v == 5:
                    h['lr'] = 1.0
                if v == 0:
                    h['utility_weight'] = 0.0
                n = 1000 + (1 if (n_params_diff and a == 'tcn' and s == 2) else 0)
                with open(rr / rid / 'train_log.json', 'w', encoding='utf-8') as fh:
                    json.dump({'hyper': h, 'n_params': n, 'sec_per_step': 1.0 + s, 'peak_mem_mb': 100.0 + v}, fh)
    with open(rr / 'study_x' / 'study_status.json', 'w', encoding='utf-8') as fh:
        json.dump({'jobs': jobs}, fh)
    return str(rr)


def test_build(tmp_path):
    rr = _make(tmp_path)
    files = PS.build(rr, 'study_x', 'cal')
    idm = files['tab_idm_params.tex']
    assert 'equal instruction I: 02' in idm
    assert idm.count('as instruction I') == 1
    assert '01 & 20.00 & 1.50 & 2.00 & 1.00 & 2.00 & 1.23 & 11.00 & 0.60 & 3.00 & 2.00 & 4.00 & 0.70' in idm
    st = files['tab_train_settings.tex']
    assert '126 train_log.json files' in st
    assert 'LSTM & 5.0e-04 & 0.10 & 1.0 & 1,000 & 2.00 & 105' in st
    assert 'SanDRA-Qwen & 1.5e-04 & 0.10 & 0.5' in st


def test_inconsistent_runs_refused(tmp_path):
    with pytest.raises(ValueError):
        PS.build(_make(tmp_path / 'a', change_hyper='vadv2'), 'study_x', 'cal')
    with pytest.raises(ValueError):
        PS.build(_make(tmp_path / 'b', n_params_diff=True), 'study_x', 'cal')


def test_main_refuses_to_overwrite(tmp_path):
    rr = _make(tmp_path)
    out = str(tmp_path / 'out')
    os.makedirs(out)
    args = ['--results-root', rr, '--study-id', 'study_x', '--idm-run', 'cal', '--out', out]
    assert PS.main(args) == 0
    with pytest.raises(FileExistsError):
        PS.main(args)
