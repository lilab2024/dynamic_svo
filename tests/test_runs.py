import json
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from dynamic_svo import provenance as PV
from dynamic_svo import runs as RN

SMALL = {'A': (30.0, 90.0), 'C': (30.0, 90.0), 'E': (30.0, 90.0), 'G': (30.0, 90.0)}


def _git(repo, *args):
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args], cwd=repo, check=True,
                   capture_output=True, text=True)


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / 'code'
    (r / 'src').mkdir(parents=True)
    (r / 'src' / 'a.py').write_bytes(b'x = 1' + bytes([10]))
    (r / '.gitignore').write_bytes(b'__pycache__/' + bytes([10]))
    (r / '.gitattributes').write_bytes(b'* text=auto eol=lf' + bytes([10]))
    _git(r, 'init', '-q', '-b', 'main')
    _git(r, 'add', '-A')
    _git(r, 'commit', '-q', '-m', 'init')
    os.remove(r / '.git' / 'index')
    return str(r)


def test_working_tree_state_without_index(repo):
    st = PV.working_tree_state(repo)
    assert st['clean'] and len(st['commit']) == 40 and st['modified'] == [] and st['untracked'] == []
    os.makedirs(os.path.join(repo, 'src', '__pycache__'))
    with open(os.path.join(repo, 'src', '__pycache__', 'a.cpython-311.pyc'), 'wb') as fh:
        fh.write(b'0')
    assert PV.working_tree_state(repo)['clean']
    with open(os.path.join(repo, 'src', 'a.py'), 'ab') as fh:
        fh.write(b'y = 2' + bytes([10]))
    with open(os.path.join(repo, 'new.txt'), 'wb') as fh:
        fh.write(b'n')
    st = PV.working_tree_state(repo)
    assert not st['clean'] and st['modified'] == ['src/a.py'] and st['untracked'] == ['new.txt']
    os.remove(os.path.join(repo, 'src', 'a.py'))
    assert PV.working_tree_state(repo)['modified'] == ['src/a.py']


def test_exclusive_run_dir_and_json(tmp_path):
    d = RN.new_run_dir(str(tmp_path), 'run1')
    with pytest.raises(FileExistsError):
        RN.new_run_dir(str(tmp_path), 'run1')
    p = os.path.join(d, 'x.json')
    RN.write_json_exclusive(p, {'b': 1, 'a': [1, 2]})
    with pytest.raises(FileExistsError):
        RN.write_json_exclusive(p, {})
    with open(p, 'rb') as fh:
        raw = fh.read()
    assert bytes([13]) not in raw and json.loads(raw.decode('utf-8')) == {'a': [1, 2], 'b': 1}
    with pytest.raises(ValueError):
        RN.new_run_dir(str(tmp_path), 'bad/id')


def _leader(T, seed):
    t = np.arange(T) * 0.1
    rng = np.random.default_rng(seed)
    v = np.maximum(6.0 + 2.0 * np.sin(2 * np.pi * t / 25.0 + rng.uniform(0, 6)), 0.0)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.1)])
    return x, v


def _loader_factory(calls):
    def loader(exp):
        calls.append(exp)
        vids = ['01', '02', '03'] if exp != 'G' else ['01', '02']
        rows = []
        for j, vid in enumerate(vids):
            x, v = _leader(600, j + ord(exp))
            for k in range(600):
                rows.append({'veh_id': vid, 'leader_id': vids[(j - 1) % len(vids)], 'length': 5.0, 'step': 300 + k,
                             'cam_distance': 500.0 - 20.0 * j + x[k], 'cam_velocity': v[k],
                             'cam_leader_gap': 15.0 + 0.5 * np.sin(k / 50.0 + j)})
        return pd.DataFrame(rows)
    return loader


def test_run_calibration_outputs_and_fallback(tmp_path):
    calls = []
    out = RN.run_calibration(str(tmp_path), _loader_factory(calls), intervals=SMALL, maxiter=3, popsize=5)
    assert sorted(set(calls)) == ['A', 'C', 'E', 'G'] and len(calls) == 4
    assert out[('03', 'II')]['fallback_from'] == 'I'
    assert 'fallback_from' not in out[('01', 'II')]
    with open(os.path.join(str(tmp_path), 'idm_params.json'), encoding='utf-8') as fh:
        js = json.load(fh)
    assert set(js) == {'01|I', '02|I', '03|I', '01|II', '02|II', '03|II'}
    assert js['03|II']['fallback_from'] == 'I' and js['01|I']['experiments'] == ['A', 'C', 'E']
    with open(os.path.join(str(tmp_path), 'calibration_summary.csv'), encoding='utf-8') as fh:
        lines = fh.read().splitlines()
    assert lines[0] == 'driver,regime,rmse_m,n_segments,experiments,fallback_from,v0,T,s0,a,b' and len(lines) == 7


def test_cli_refuses_dirty_tree_and_runs_when_clean(repo, tmp_path):
    results = str(tmp_path / 'results')
    with open(os.path.join(repo, 'dirty.txt'), 'wb') as fh:
        fh.write(b'd')
    rc = RN.cli(['calibrate', '--data-dir', 'unused', '--results-root', results, '--run-id', 'r1', '--maxiter', '2',
                 '--popsize', '5'], loader=_loader_factory([]), code_dir=repo, intervals=SMALL)
    assert rc == 2 and not os.path.exists(os.path.join(results, 'r1'))
    os.remove(os.path.join(repo, 'dirty.txt'))
    rc = RN.cli(['calibrate', '--data-dir', 'unused', '--results-root', results, '--run-id', 'r1', '--maxiter', '2',
                 '--popsize', '5'], loader=_loader_factory([]), code_dir=repo, intervals=SMALL)
    assert rc == 0
    names = sorted(os.listdir(os.path.join(results, 'r1')))
    assert names == ['calibration_summary.csv', 'finished.json', 'idm_params.json', 'provenance.json', 'run.log']
    with open(os.path.join(results, 'r1', 'provenance.json'), encoding='utf-8') as fh:
        prov = json.load(fh)
    assert prov['git']['clean'] is True and prov['task'] == 'calibrate'
    assert prov['settings']['maxiter'] == 2 and prov['settings']['seed'] == 20261127
    assert set(prov['versions']) >= {'python', 'numpy', 'pandas', 'scipy'}
    rc = RN.cli(['calibrate', '--data-dir', 'unused', '--results-root', results, '--run-id', 'r1'],
                loader=_loader_factory([]), code_dir=repo, intervals=SMALL)
    assert rc == 3


def test_cli_train_checks_params_and_writes_outputs(repo, tmp_path):
    import hashlib
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    import test_training as TT
    results = str(tmp_path / 'results')
    os.makedirs(os.path.join(results, 'calib'))
    p = os.path.join(results, 'calib', 'idm_params.json')
    with open(p, 'w', encoding='utf-8') as fh:
        json.dump(TT._params(), fh)
    with open(p, 'rb') as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    small = {'A': (30.0, 45.0), 'C': (30.0, 45.0), 'E': (30.0, 45.0), 'G': (30.0, 45.0)}
    base = ['train', '--data-dir', 'unused', '--results-root', results, '--idm-run', 'calib', '--arch', 'lstm',
            '--variant', 'V4', '--seed', '1', '--steps', '2', '--batch', '4', '--device', 'cpu']
    rc = RN.cli(base + ['--run-id', 't0'], loader=TT._loader, code_dir=repo, intervals=small, expected_idm_md5='0' * 32)
    assert rc == 4 and not os.path.exists(os.path.join(results, 't0'))
    rc = RN.cli(base + ['--run-id', 't1'], loader=TT._loader, code_dir=repo, intervals=small, expected_idm_md5=md5)
    assert rc == 0
    names = sorted(os.listdir(os.path.join(results, 't1')))
    assert names == ['finished.json', 'model.pt', 'provenance.json', 'run.log', 'train_log.json']
    with open(os.path.join(results, 't1', 'provenance.json'), encoding='utf-8') as fh:
        prov = json.load(fh)
    assert prov['settings']['idm_params_md5'] == md5 and prov['settings']['variant'] == 'V4'
    with open(os.path.join(results, 't1', 'train_log.json'), encoding='utf-8') as fh:
        info = json.load(fh)
    assert info['follower_grad_norm'] > 0 and info['diverged'] is False
    rc = RN.cli(base + ['--run-id', 't1'], loader=TT._loader, code_dir=repo, intervals=small, expected_idm_md5=md5)
    assert rc == 3


def test_idm_params_constants():
    from dynamic_svo import constants as C
    assert C.IDM_PARAMS_RUN == 'calibrate_aa838f46_s20261127'
    assert C.IDM_PARAMS_MD5 == {'calibrate_aa838f46_s20261127': 'af4672e5a261befea35b5e58a3a36f35',
                                'calibrate_aa838f46_s20261128': 'b9d2d2dba273ecd0b8c3a5ab93092095'}


def test_working_tree_state_in_a_git_worktree(repo, tmp_path):
    wt = str(tmp_path / 'wt')
    subprocess.run(['git', 'worktree', 'add', '--detach', wt, 'HEAD'], cwd=repo, check=True, capture_output=True, text=True,
                   env={k: v for k, v in os.environ.items() if k != 'GIT_INDEX_FILE'})
    assert os.path.isfile(os.path.join(wt, '.git'))
    st = PV.working_tree_state(wt)
    assert st['clean'] and st['untracked'] == [] and st['commit'] == PV.working_tree_state(repo)['commit'], st

