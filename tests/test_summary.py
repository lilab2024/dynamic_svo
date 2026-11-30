import json
import os

import numpy as np
import pytest

from dynamic_svo import evaluate as EV
from dynamic_svo import summary as SU

H8 = 'abcdef12'


def _rows(far, speed, flow=None, coll=None):
    rows = []
    for i, (s, f) in enumerate(far.items()):
        r = {'scenario': s, 'cluster': s.split('_')[0] + '_' + s.split('_')[1], 'exp': 'A', 't0': 30.0, 'ego': '01',
             'far': f, 'speed_std': 1.0, 'spacing_std': 1.0, 'min_gap_ego': 5.0, 'ttc_p05': 9.0, 'shield_share': 0.0,
             'infeasible_steps': 0, 'h_negative_steps': 0, 'mean_speed': speed[s], 'flow_vph': (flow or speed)[s] * 100,
             'collision': bool(coll and s in coll), 'collision_step': None, 'valid_steps': 600}
        for k in range(6):
            r['pair_ratio_%d' % k] = 1.0
        rows.append(r)
    return rows


@pytest.fixture()
def evals(tmp_path):
    rng = np.random.default_rng(0)
    scen = ['A_%d_%02d' % (30 * c, e) for c in range(8) for e in range(5)]
    human = {s: 1.0 + 0.1 * rng.standard_normal() for s in scen}
    speed = {s: 6.0 + rng.standard_normal() * 0.2 for s in scen}
    d1 = tmp_path / 'eval1'
    d2 = tmp_path / 'eval2'
    d1.mkdir()
    d2.mkdir()
    EV.write_csv(str(d1 / 'metrics_human_idm.csv'), _rows(human, speed))
    EV.write_csv(str(d1 / 'metrics_acc.csv'), _rows({s: v - 0.1 for s, v in human.items()}, speed))
    for arch in ('lstm', 'tcn'):
        for v in ('V0', 'V1', 'V2', 'V3', 'V4', 'V5'):
            for seed in (0, 1, 2):
                shift = {'V4': -0.3, 'V5': 0.2}.get(v, 0.0) if arch == 'lstm' else {'V4': -0.3, 'V3': -0.3}.get(v, 0.0)
                far = {s: x + shift + 0.01 * seed for s, x in human.items()}
                sp = {s: x * (1.05 if v == 'V4' else 1.0) for s, x in speed.items()}
                name = 'train_%s_%s_s%d_%s' % (arch, v, seed, H8)
                coll = {scen[0]} if (arch == 'tcn' and v == 'V3' and seed == 1) else None
                EV.write_csv(str(d2 / ('metrics_' + name + '.csv')), _rows(far, sp, coll=coll))
    EV.write_csv(str(d2 / ('metrics_train_lstm_V4_s2_%s_r1.csv' % H8)), _rows({s: x - 0.3 for s, x in human.items()}, speed))
    return [str(d1), str(d2)]


def test_grouping_prefers_latest_attempt(evals):
    data, _ = SU.collect(evals)
    g = SU.group_trained(data)
    assert g[('lstm', 'V4')][2].endswith('_r1') and sorted(g[('lstm', 'V4')]) == [0, 1, 2]


def test_summary_decisions(evals):
    data, cl = SU.collect(evals)
    res = SU.summarize(data, cl, archs=('lstm', 'tcn'))
    assert res['H1']['lstm']['supported'] and res['H1']['tcn']['supported']
    assert res['family']['tcn:V4-V0']['supported'] and not res['family']['tcn:V4-V3']['supported']
    assert res['H2_supported'] == {'lstm': True, 'tcn': False} and res['H4_count'] == 1
    assert res['family']['lstm:V5-V0']['supported'] and res['family']['lstm:V5-V4']['supported']
    assert len([k for k in res['family'] if k.startswith('lstm:')]) == 9
    assert 'lstm:V4-acc' in res['H5']
    assert res['controllers']['tcn:V3']['collision_scenarios'] == 1 and not res['controllers']['tcn:V3']['safety_gate_passed']
    assert res['controllers']['lstm:V4']['safety_gate_passed']
    eff = res['efficiency']['tcn:V4:mean_speed']
    assert eff['mean_pct'] == pytest.approx(5.0, abs=1e-9)
    assert res['efficiency']['human_idm:mean_speed']['mean_pct'] == 0.0
    json.dumps(res)


def test_target_evaluated_twice_is_refused(evals, tmp_path):
    d3 = tmp_path / 'eval3'
    d3.mkdir()
    EV.write_csv(str(d3 / 'metrics_acc.csv'), _rows({'A_0_01': 1.0}, {'A_0_01': 6.0}))
    with pytest.raises(ValueError):
        SU.collect(evals + [str(d3)])


def test_cli_summarize(evals, tmp_path):
    import subprocess
    from dynamic_svo import runs as RN
    repo = tmp_path / 'code'
    repo.mkdir()
    (repo / 'a.txt').write_bytes(b'a' + bytes([10]))
    (repo / '.gitattributes').write_bytes(b'* text=auto eol=lf' + bytes([10]))
    subprocess.run(['git', 'init', '-q', '-b', 'main'], cwd=repo, check=True)
    subprocess.run(['git', 'add', '-A'], cwd=repo, check=True)
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'x'], cwd=repo, check=True)
    root = os.path.dirname(evals[0])
    base = ['summarize', '--data-dir', 'x', '--results-root', root, '--run-id', 'sum1']
    assert RN.cli(base + ['--eval-runs', 'eval1,eval2'], code_dir=str(repo)) == 5
    for d in evals:
        with open(os.path.join(d, 'finished.json'), 'w') as fh:
            fh.write('{}')
    assert RN.cli(base + ['--eval-runs', 'eval1,eval2'], code_dir=str(repo)) == 0
    with open(os.path.join(root, 'sum1', 'summary.json'), encoding='utf-8') as fh:
        res = json.load(fh)
    assert res['H4_count'] == 1 and set(os.listdir(os.path.join(root, 'sum1'))) == {'finished.json', 'provenance.json', 'summary.json'}
