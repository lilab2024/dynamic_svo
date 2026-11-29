# Formal training study scheduler (analysis_plan.md sections 7.4 and 8.1; D076, D078).
# Runs every (architecture, variant, seed) once from a frozen worktree; small networks share the GPU, Qwen-family
# jobs run one at a time after a free-memory check; finished runs are skipped on resume; technical failures and
# interruptions are restarted with the same seed under a new run id; diverged runs are never replaced.
import json
import os
import time

from . import constants as C

MAX_ATTEMPTS = 3


def job_list(head8, archs=C.LEARNED_ARCHS, variants=C.VARIANTS, seeds=(0, 1, 2)):
    jobs = []
    for group in ('light', 'llm'):
        for arch in archs:
            if (arch in C.LLM_ARCHS) != (group == 'llm'):
                continue
            for seed in seeds:
                for variant in variants:
                    jobs.append({'key': arch + '_' + variant + '_s' + str(seed), 'arch': arch, 'variant': variant,
                                 'seed': seed, 'group': group, 'base_id': 'train_' + arch + '_' + variant + '_s' + str(seed) + '_' + head8})
    return jobs


def run_id(job, attempt):
    return job['base_id'] if attempt == 0 else job['base_id'] + '_r' + str(attempt)


def run_state(results_root, rid, is_alive, was_launched=lambda rid: False):
    d = os.path.join(results_root, rid)
    if os.path.isfile(os.path.join(d, 'finished.json')):
        with open(os.path.join(d, 'finished.json'), encoding='utf-8') as fh:
            fin = json.load(fh)
        return 'diverged' if fin.get('diverged') else 'finished'
    if os.path.isfile(os.path.join(d, 'failed.json')):
        return 'failed'
    if is_alive(rid):
        return 'running'
    if os.path.isdir(d):
        return 'interrupted'
    if was_launched(rid):
        return 'refused'
    return 'absent'


def resolve(job, results_root, is_alive, was_launched=lambda rid: False):
    # returns (state, attempt) of the latest attempt; state in finished, diverged, running, refused, todo, gave_up
    attempt = 0
    while True:
        st = run_state(results_root, run_id(job, attempt), is_alive, was_launched)
        if st in ('finished', 'diverged', 'running', 'refused'):
            return st, attempt
        if st == 'absent':
            return 'todo', attempt
        attempt += 1
        if attempt >= MAX_ATTEMPTS:
            return 'gave_up', attempt


def run_study(jobs, results_root, launch, is_alive, free_mb, log, parallel=None, min_free_mb=15000,
              poll_s=30, status_path=None, sleep=time.sleep, max_loops=None, was_launched=lambda rid: False):
    parallel = parallel or {'light': 6, 'llm': 1}
    loops = 0
    while True:
        loops += 1
        states = {j['key']: resolve(j, results_root, is_alive, was_launched) for j in jobs}
        refused = [k for k, (st, _) in states.items() if st == 'refused']
        if refused:
            log('stopped: run refused before creating its folder (systematic problem, see the launcher log): ' + ', '.join(refused[:3]))
            return states
        running = {g: sum(1 for j in jobs if j['group'] == g and states[j['key']][0] == 'running') for g in parallel}
        todo = [j for j in jobs if states[j['key']][0] == 'todo']
        if status_path:
            counts = {}
            for st, _ in states.values():
                counts[st] = counts.get(st, 0) + 1
            with open(status_path, 'w', encoding='utf-8', newline='') as fh:
                fh.write(json.dumps({'counts': counts, 'jobs': {k: list(v) for k, v in states.items()}}, sort_keys=True) + chr(10))
        if not todo and sum(running.values()) == 0:
            counts = {}
            for st, _ in states.values():
                counts[st] = counts.get(st, 0) + 1
            log('study complete: ' + json.dumps(counts, sort_keys=True))
            return states
        light_pending = any(j['group'] == 'light' for j in todo) or running['light'] > 0
        for j in todo:
            g = j['group']
            if g == 'llm' and light_pending:
                continue
            if running[g] >= parallel[g]:
                continue
            if g == 'llm':
                fm = free_mb()
                if fm is not None and fm < min_free_mb:
                    log('waiting: free GPU memory %d MB below %d MB for %s' % (fm, min_free_mb, j['key']))
                    break
            att = states[j['key']][1]
            rid = run_id(j, att)
            log('launch %s (attempt %d)' % (rid, att))
            launch(j, rid)
            running[g] += 1
        if max_loops is not None and loops >= max_loops:
            return states
        sleep(poll_s)
