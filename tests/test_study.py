import json
import os

from dynamic_svo import constants as C
from dynamic_svo import study as ST


def test_job_list_size_order_and_ids():
    jobs = ST.job_list('abcdef12')
    assert len(jobs) == 7 * 6 * 3 == 126
    groups = [j['group'] for j in jobs]
    assert groups == ['light'] * (5 * 18) + ['llm'] * (2 * 18)
    assert jobs[0]['base_id'] == 'train_lstm_V0_s0_abcdef12'
    assert len(set(j['base_id'] for j in jobs)) == 126
    assert {j['arch'] for j in jobs} == set(C.LEARNED_ARCHS)


class Fake:
    # simulates child runs: each launched run finishes after `life` loops with the given outcome
    def __init__(self, root, outcomes=None, life=2):
        self.root = root
        self.outcomes = outcomes or {}
        self.life = life
        self.alive = {}
        self.launched = []
        self.max_running = {'light': 0, 'llm': 0}

    def launch(self, job, rid):
        os.makedirs(os.path.join(self.root, rid))
        self.alive[rid] = (self.life, job)
        self.launched.append(rid)

    def is_alive(self, rid):
        return rid in self.alive

    def tick(self, _):
        run = {'light': 0, 'llm': 0}
        for rid, (_, job) in self.alive.items():
            run[job['group']] += 1
        for g in run:
            self.max_running[g] = max(self.max_running[g], run[g])
        for rid in list(self.alive):
            n, job = self.alive[rid]
            if n <= 1:
                del self.alive[rid]
                out = self.outcomes.get(rid, 'finished')
                d = os.path.join(self.root, rid)
                if out == 'finished':
                    open(os.path.join(d, 'finished.json'), 'w').write(json.dumps({'diverged': False}))
                elif out == 'diverged':
                    open(os.path.join(d, 'finished.json'), 'w').write(json.dumps({'diverged': True}))
                elif out == 'failed':
                    open(os.path.join(d, 'failed.json'), 'w').write(json.dumps({'error': 'x'}))
                elif out == 'refused':
                    os.rmdir(d)
            else:
                self.alive[rid] = (n - 1, job)


def _jobs():
    return ST.job_list('h', archs=('lstm', 'tcn', 'qwen'), variants=('V0', 'V4'), seeds=(0, 1))


def test_concurrency_order_failures_and_resume(tmp_path):
    root = str(tmp_path)
    jobs = _jobs()
    out = {'train_tcn_V4_s1_h': 'diverged', 'train_lstm_V4_s0_h': 'failed', 'train_qwen_V0_s1_h': 'interrupted'}
    f = Fake(root, outcomes=out)
    logs = []
    states = ST.run_study(jobs, root, f.launch, f.is_alive, lambda: 20000, logs.append, parallel={'light': 3, 'llm': 1},
                          poll_s=0, sleep=f.tick)
    assert f.max_running['light'] <= 3 and f.max_running['llm'] <= 1
    first_llm = min(i for i, r in enumerate(f.launched) if '_qwen_' in r)
    last_light = max(i for i, r in enumerate(f.launched) if '_qwen_' not in r)
    assert first_llm > last_light
    assert states['tcn_V4_s1'][0] == 'diverged' and 'train_tcn_V4_s1_h_r1' not in f.launched
    assert states['lstm_V4_s0'] == ('finished', 1) and 'train_lstm_V4_s0_h_r1' in f.launched
    assert states['qwen_V0_s1'] == ('finished', 1)
    assert sum(1 for s, _ in states.values() if s == 'finished') == len(jobs) - 1
    assert any(l.startswith('study complete') for l in logs)
    n_launched = len(f.launched)
    states2 = ST.run_study(jobs, root, f.launch, f.is_alive, lambda: 20000, logs.append, poll_s=0, sleep=f.tick)
    assert len(f.launched) == n_launched and states2 == states


def test_llm_waits_for_free_memory(tmp_path):
    root = str(tmp_path)
    jobs = ST.job_list('h', archs=('qwen',), variants=('V0',), seeds=(0,))
    f = Fake(root)
    logs = []
    ST.run_study(jobs, root, f.launch, f.is_alive, lambda: 9000, logs.append, poll_s=0, sleep=f.tick, max_loops=3)
    assert f.launched == [] and any('waiting: free GPU memory' in l for l in logs)


def test_gives_up_after_max_attempts(tmp_path):
    root = str(tmp_path)
    jobs = ST.job_list('h', archs=('lstm',), variants=('V0',), seeds=(0,))
    out = {'train_lstm_V0_s0_h': 'failed', 'train_lstm_V0_s0_h_r1': 'failed', 'train_lstm_V0_s0_h_r2': 'failed'}
    f = Fake(root, outcomes=out)
    states = ST.run_study(jobs, root, f.launch, f.is_alive, lambda: None, lambda m: None, poll_s=0, sleep=f.tick)
    assert states['lstm_V0_s0'][0] == 'gave_up' and len(f.launched) == 3


def test_parse_free_mb():
    from dynamic_svo import runs as RN
    assert RN.parse_free_mb('16384' + chr(10)) == 16384
    assert RN.parse_free_mb('') is None
    assert RN.parse_free_mb('9000' + chr(10) + '12000' + chr(10)) == 9000


def test_refused_run_stops_the_study(tmp_path):
    root = str(tmp_path)
    jobs = ST.job_list('h', archs=('lstm',), variants=('V0', 'V4'), seeds=(0,))
    f = Fake(root, outcomes={'train_lstm_V0_s0_h': 'refused', 'train_lstm_V4_s0_h': 'refused'})
    logs = []
    states = ST.run_study(jobs, root, f.launch, f.is_alive, lambda: None, logs.append, poll_s=0, sleep=f.tick,
                          was_launched=lambda rid: rid in f.launched)
    assert any(l.startswith('stopped: run refused') for l in logs)
    assert len(f.launched) == 2 and states['lstm_V0_s0'][0] == 'refused'
