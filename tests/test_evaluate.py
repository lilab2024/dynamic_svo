import csv
import os

import numpy as np
import pandas as pd
import pytest
import torch

from dynamic_svo import constants as C
from dynamic_svo import data as D
from dynamic_svo import evaluate as EV
from dynamic_svo import models as M
from dynamic_svo import train as TR

P = {'v0': 12.0, 'T': 1.2, 's0': 2.0, 'a': 1.5, 'b': 2.0}
SMALL = {'A': (30.0, 120.0)}


def _loader(exp, n=10, spacing=22.0):
    ring = n * spacing
    steps = np.arange(300, 1200)
    t = steps * 0.1
    xs = {}
    vs = {}
    for j in range(n):
        v = 6.0 + 0.8 * np.sin(2 * np.pi * t / 25.0 + 2 * np.pi * j / n)
        xs[j] = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.1)]) + 2000.0 - spacing * j
        vs[j] = v
    rows = []
    for j in range(n):
        lead = (j - 1) % n
        gap = np.mod(xs[lead] - xs[j], ring) - 5.0
        acc = np.gradient(vs[j], 0.1)
        for i, k in enumerate(steps):
            rows.append({'veh_id': '%02d' % (j + 1), 'leader_id': '%02d' % (lead + 1), 'length': 5.0, 'step': int(k),
                         'cam_distance': xs[j][i], 'cam_velocity': vs[j][i], 'cam_acceleration': acc[i], 'cam_leader_gap': gap[i]})
    return pd.DataFrame(rows)


def _params():
    return {'%02d|%s' % (j, r): {'params': dict(P)} for j in range(1, 11) for r in ('I', 'II')}


@pytest.fixture(scope='module')
def W():
    return EV.build_windows(_loader, _params(), ('A',), intervals=SMALL)


def test_windows_shapes_prehistory_and_meta(W):
    n = len(W['meta'])
    assert n == 2 * 10
    assert W['x'].shape == (n, 9, 600) and W['idm_f'].shape == (n, 5, 5) and W['idm_ego'].shape == (n, 5)
    assert W['pre_lead'].shape == (n, 380)
    first = [i for i, m in enumerate(W['meta']) if m['t0'] == 30.0][0]
    assert torch.isnan(W['pre_lead'][first]).all()
    second = [i for i, m in enumerate(W['meta']) if m['t0'] == 60.0][0]
    assert torch.isnan(W['pre_lead'][second, :80]).all() and not torch.isnan(W['pre_lead'][second, 80:]).any()
    assert W['meta'][0]['cluster'] == 'A_30' and W['meta'][0]['scenario'].startswith('A_30_')


def test_test_split_refused_without_flag():
    def loader(e):
        raise AssertionError('must not load')
    with pytest.raises(D.LockedTestSetError):
        EV.build_windows(loader, _params(), ('B',))


@pytest.mark.parametrize('name', EV.BASELINES)
def test_baselines_run_and_report_metrics(W, name):
    res = EV.run_controller(W, name, chunk=7)
    assert len(res) == len(W['meta'])
    r = res[0]
    for k in ('far', 'pair_ratio_0', 'speed_std', 'min_gap_ego', 'ttc_p05', 'collision', 'shield_share', 'mean_speed', 'flow_vph', 'scenario'):
        assert k in r
    if name == 'human_idm':
        assert all(x['shield_share'] == 0.0 for x in res)


def test_chunking_does_not_change_results(W):
    a = EV.run_controller(W, 'follower_stopper', chunk=5)
    b = EV.run_controller(W, 'follower_stopper', chunk=100)
    assert [x['far'] for x in a] == pytest.approx([x['far'] for x in b])


def test_trained_model_round_trip_and_csv(W, tmp_path):
    import json
    import test_training as TT
    from dynamic_svo import samples as SM
    s = SM.build(TT._loader, TT._params(), experiments=('A',), intervals=TT.SMALL)
    m, info = TR.train(s, 'vadv2', 'V4', seed=1, steps=2, batch=4)
    d = tmp_path / 'run'
    d.mkdir()
    torch.save(m.state_dict(), d / 'model.pt')
    (d / 'provenance.json').write_text(json.dumps({'settings': {'arch': 'vadv2', 'variant': 'V4'}}))
    m2, settings = EV.load_trained(str(d))
    assert torch.equal(m2.vocab, m.vocab.float())
    res = EV.run_controller(W, 'trained', model=m2, chunk=50)
    assert len(res) == len(W['meta']) and all(np.isfinite(r['far']) or r['collision'] for r in res)
    p = tmp_path / 'metrics.csv'
    EV.write_csv(str(p), res)
    with open(p, encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(res) and list(rows[0])[:5] == ['scenario', 'cluster', 'exp', 't0', 'ego']
    with pytest.raises(FileExistsError):
        EV.write_csv(str(p), res)


def test_load_trained_rejects_wrong_architecture(tmp_path):
    import json
    d = tmp_path / 'run'
    d.mkdir()
    torch.save(M.build('lstm').state_dict(), d / 'model.pt')
    (d / 'provenance.json').write_text(json.dumps({'settings': {'arch': 'tcn', 'variant': 'V0'}}))
    with pytest.raises(ValueError):
        EV.load_trained(str(d))


def test_cli_evaluate_baselines_and_refusals(tmp_path):
    import hashlib
    import json
    import subprocess
    from dynamic_svo import runs as RN
    repo = tmp_path / 'code'
    repo.mkdir()
    (repo / 'a.txt').write_bytes(b'a' + bytes([10]))
    (repo / '.gitattributes').write_bytes(b'* text=auto eol=lf' + bytes([10]))
    subprocess.run(['git', 'init', '-q', '-b', 'main'], cwd=repo, check=True)
    subprocess.run(['git', 'add', '-A'], cwd=repo, check=True)
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'x'], cwd=repo, check=True)
    results = tmp_path / 'results'
    (results / 'calib').mkdir(parents=True)
    p = results / 'calib' / 'idm_params.json'
    p.write_text(json.dumps(_params()))
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    base = ['evaluate', '--data-dir', 'x', '--results-root', str(results), '--idm-run', 'calib', '--device', 'cpu']
    small = {'A': (30.0, 120.0), 'C': (30.0, 120.0), 'E': (30.0, 120.0), 'G': (30.0, 120.0)}
    rc = RN.cli(base + ['--run-id', 'e0', '--split', 'test', '--targets', 'acc'], loader=_loader, code_dir=str(repo),
                intervals=small, expected_idm_md5=md5)
    assert rc == 6 and not (results / 'e0').exists()
    rc = RN.cli(base + ['--run-id', 'e1', '--targets', 'human_idm,acc,train_missing'], loader=_loader, code_dir=str(repo),
                intervals=small, expected_idm_md5=md5)
    assert rc == 0
    names = sorted(os.listdir(results / 'e1'))
    assert names == ['finished.json', 'metrics_acc.csv', 'metrics_human_idm.csv', 'provenance.json', 'run.log']
    fin = json.loads((results / 'e1' / 'finished.json').read_text())
    assert fin['targets']['train_missing'] == 'not finished' and fin['targets']['acc']['scenarios'] == 4 * 20


def test_only_the_human_baseline_is_unshielded(W):
    w = {k: W[k][:2] for k in W if k != 'meta'}
    assert EV.make_policy('human_idm', w)[1] is False
    for name in ('acc', 'follower_stopper', 'pi_saturation'):
        assert EV.make_policy(name, w)[1] is True
    assert EV.make_policy('trained', w, model=M.build('lstm'))[1] is True
