# Run framework: one exclusive folder per run under results/, provenance first, log, outputs,
# finished.json or failed.json last (spec section 6; D047). Task: IDM calibration (section 4.3).
import argparse
import json
import os
import re
import time
import traceback

from . import calibrate as K
from . import constants as C
from . import data as D
from . import provenance as PV


def load_idm_params(results_root, run, expected_md5=None):
    path = os.path.join(results_root, run, 'idm_params.json')
    want = C.IDM_PARAMS_MD5.get(run) if expected_md5 is None else expected_md5
    got = PV.file_md5(path)
    if want is None or got != want:
        raise D.DataIntegrityError('md5 of ' + path + ' is ' + got + ', expected ' + str(want))
    with open(path, encoding='utf-8') as fh:
        return json.load(fh), path, got

RUN_ID_RE = re.compile('^[A-Za-z0-9_.-]+$')


def new_run_dir(results_root, run_id):
    if not RUN_ID_RE.match(run_id):
        raise ValueError('run id may contain only letters, digits, dot, underscore and hyphen')
    os.makedirs(results_root, exist_ok=True)
    path = os.path.join(results_root, run_id)
    os.mkdir(path)
    return path


def model_state(model):
    return model.save_state() if hasattr(model, 'save_state') else model.state_dict()


def write_json_exclusive(path, obj):
    with open(path, 'x', encoding='utf-8', newline='') as fh:
        fh.write(json.dumps(obj, indent=2, sort_keys=True) + chr(10))


def _cached(loader):
    cache = {}

    def get(exp):
        if exp not in cache:
            cache[exp] = loader(exp)
        return cache[exp]
    return get


def run_calibration(run_dir, loader, intervals=None, seed=C.CAL_SEED, maxiter=C.CAL_MAXITER,
                    popsize=C.CAL_POPSIZE, tol=C.CAL_TOL, log=None):
    log = log or (lambda msg: None)
    get = _cached(loader)
    results = {}
    drivers = set()
    for regime in ('I', 'II'):
        exps = K.regime_experiments(regime)
        ids = set()
        for e in exps:
            D.check_access(e)
            ids |= set(get(e)['veh_id'])
        drivers |= ids
        for d in sorted(ids):
            t0 = time.time()
            sd = K.driver_segments(get, d, regime, intervals=intervals)
            if sd['n_segments'] == 0:
                continue
            r = K.calibrate_segments(sd, seed=seed, maxiter=maxiter, popsize=popsize, tol=tol)
            r['experiments'] = list(sd['experiments'])
            results[(d, regime)] = r
            log('driver %s regime %s: segments %d, rmse %.4f m, generations %d, %.1f s' % (
                d, regime, r['n_segments'], r['rmse'], r['nit'], time.time() - t0))
    full = K.apply_fallback(results, sorted(drivers))
    js = {d + '|' + r: v for (d, r), v in sorted(full.items())}
    write_json_exclusive(os.path.join(run_dir, 'idm_params.json'), js)
    header = 'driver,regime,rmse_m,n_segments,experiments,fallback_from,v0,T,s0,a,b'
    lines = [header]
    for (d, r), v in sorted(full.items()):
        p = v['params']
        lines.append(','.join([d, r, '%.6f' % v['rmse'], str(v['n_segments']), ' '.join(v['experiments']),
                               v.get('fallback_from', '')] + ['%.6f' % p[k] for k in K.PARAM_NAMES]))
    with open(os.path.join(run_dir, 'calibration_summary.csv'), 'x', encoding='utf-8', newline='') as fh:
        fh.write(chr(10).join(lines) + chr(10))
    return full


def cli(argv, loader=None, code_dir=None, intervals=None, expected_idm_md5=None, model_kwargs=None):
    ap = argparse.ArgumentParser(prog='dynamic_svo')
    ap.add_argument('task', choices=['calibrate', 'train', 'study', 'evaluate', 'summarize'])
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--results-root', required=True)
    ap.add_argument('--run-id', default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--maxiter', type=int, default=C.CAL_MAXITER)
    ap.add_argument('--popsize', type=int, default=C.CAL_POPSIZE)
    ap.add_argument('--tol', type=float, default=C.CAL_TOL)
    ap.add_argument('--arch', default='lstm')
    ap.add_argument('--variant', default='V4', choices=list(C.VARIANTS))
    ap.add_argument('--steps', type=int, default=C.TRAIN_STEPS)
    ap.add_argument('--batch', type=int, default=C.TRAIN_BATCH)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--idm-run', default=C.IDM_PARAMS_RUN)
    ap.add_argument('--study-id', default=None)
    ap.add_argument('--light-parallel', type=int, default=6)
    ap.add_argument('--llm-parallel', type=int, default=1)
    ap.add_argument('--min-free-mb', type=int, default=15000)
    ap.add_argument('--poll-s', type=int, default=30)
    ap.add_argument('--split', default='dev', choices=['dev', 'test'])
    ap.add_argument('--targets', default='')
    ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--i-confirm-frozen-test-run', action='store_true')
    ap.add_argument('--eval-runs', default='')
    a = ap.parse_args(argv)
    if a.seed is None:
        a.seed = C.CAL_SEED if a.task == 'calibrate' else 0
    if a.task in ('calibrate', 'train', 'evaluate', 'summarize') and not a.run_id:
        print('REFUSED: --run-id is required for ' + a.task)
        return 5
    if a.task == 'train':
        return _cli_train(a, loader, code_dir, intervals, expected_idm_md5)
    if a.task == 'study':
        return _cli_study(a, code_dir)
    if a.task == 'summarize':
        return _cli_summarize(a, code_dir)
    if a.task == 'evaluate':
        return _cli_evaluate(a, loader, code_dir, intervals, expected_idm_md5, model_kwargs)
    code_dir = code_dir or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    state = PV.working_tree_state(code_dir)
    if not state['clean']:
        print('REFUSED: working tree not clean; modified', state['modified'], 'untracked', state['untracked'])
        return 2
    try:
        run_dir = new_run_dir(a.results_root, a.run_id)
    except FileExistsError:
        print('REFUSED: run folder already exists:', os.path.join(a.results_root, a.run_id))
        return 3
    settings = {'seed': a.seed, 'maxiter': a.maxiter, 'popsize': a.popsize, 'tol': a.tol,
                'segment_s': C.CAL_SEGMENT_S, 'bounds': C.IDM_BOUNDS, 'experiments': list(C.DEV_SET),
                'intervals': {k: list(v) for k, v in (intervals or C.USABLE_INTERVAL_S).items() if k in C.DEV_SET}}
    data_files = {} if loader is not None else {e: D.csv_path(a.data_dir, e) for e in C.DEV_SET}
    write_json_exclusive(os.path.join(run_dir, 'provenance.json'), PV.collect(code_dir, a.task, settings, data_files))
    log_path = os.path.join(run_dir, 'run.log')

    def log(msg):
        line = PV.utc_now() + ' ' + msg
        with open(log_path, 'a', encoding='utf-8', newline='') as fh:
            fh.write(line + chr(10))
        print(line, flush=True)

    t0 = time.time()
    log('start calibrate in ' + run_dir)
    if loader is None:
        def loader(exp):
            return D.load_experiment(a.data_dir, exp)
    try:
        full = run_calibration(run_dir, loader, intervals=intervals, seed=a.seed, maxiter=a.maxiter,
                               popsize=a.popsize, tol=a.tol, log=log)
    except Exception as e:
        log('FAILED: ' + type(e).__name__ + ': ' + str(e))
        write_json_exclusive(os.path.join(run_dir, 'failed.json'), {'error': type(e).__name__ + ': ' + str(e),
                                                                   'traceback': traceback.format_exc(),
                                                                   'finished_utc': PV.utc_now()})
        return 1
    log('done: %d driver-regime entries in %.1f s' % (len(full), time.time() - t0))
    write_json_exclusive(os.path.join(run_dir, 'finished.json'), {'finished_utc': PV.utc_now(),
                                                                 'elapsed_s': round(time.time() - t0, 1),
                                                                 'entries': len(full)})
    return 0


def _cli_train(a, loader, code_dir, intervals, expected_idm_md5):
    import torch

    from . import models as M
    from . import samples as SM
    from . import train as TR

    code_dir = code_dir or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    state = PV.working_tree_state(code_dir)
    if not state['clean']:
        print('REFUSED: working tree not clean; modified', state['modified'], 'untracked', state['untracked'])
        return 2
    try:
        idm, idm_path, idm_md5 = load_idm_params(a.results_root, a.idm_run, expected_idm_md5)
    except (D.DataIntegrityError, FileNotFoundError) as e:
        print('REFUSED:', str(e))
        return 4
    try:
        run_dir = new_run_dir(a.results_root, a.run_id)
    except FileExistsError:
        print('REFUSED: run folder already exists:', os.path.join(a.results_root, a.run_id))
        return 3
    device = a.device if (a.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    settings = {'arch': a.arch, 'variant': a.variant, 'seed': a.seed, 'steps': a.steps, 'batch': a.batch,
                'device': device, 'idm_run': a.idm_run, 'idm_params_md5': idm_md5,
                'hyper': C.TRAIN_DEFAULTS.get(a.arch), 'history_steps': C.HISTORY_STEPS,
                'rollout_steps': C.ROLLOUT_STEPS, 'experiments': list(C.DEV_SET)}
    data_files = {} if loader is not None else {e: D.csv_path(a.data_dir, e) for e in C.DEV_SET}
    write_json_exclusive(os.path.join(run_dir, 'provenance.json'), PV.collect(code_dir, a.task, settings, data_files))
    log_path = os.path.join(run_dir, 'run.log')

    def log(msg):
        line = PV.utc_now() + ' ' + msg
        with open(log_path, 'a', encoding='utf-8', newline='') as fh:
            fh.write(line + chr(10))
        print(line, flush=True)

    t0 = time.time()
    log('start train ' + a.arch + ' ' + a.variant + ' seed ' + str(a.seed) + ' on ' + device + ' in ' + run_dir)
    if loader is None:
        def loader(exp):
            return D.load_experiment(a.data_dir, exp)
    try:
        samples = SM.build(loader, idm, intervals=intervals)
        log('samples: %d from %s in %.1f s' % (samples['hist'].shape[0], ' '.join(sorted(set(m[0] for m in samples['meta']))), time.time() - t0))
        model, info = TR.train(samples, a.arch, a.variant, a.seed, steps=a.steps, batch=a.batch, device=device, log=log)
        if a.variant != 'V0' and not info['diverged']:
            info['follower_grad_norm'] = TR.follower_gradient_norm(model, samples, a.variant, device=device)
        with open(os.path.join(run_dir, 'model.pt'), 'xb') as fh:
            torch.save(model_state(model), fh)
        write_json_exclusive(os.path.join(run_dir, 'train_log.json'), info)
    except Exception as e:
        log('FAILED: ' + type(e).__name__ + ': ' + str(e))
        write_json_exclusive(os.path.join(run_dir, 'failed.json'), {'error': type(e).__name__ + ': ' + str(e),
                                                                   'traceback': traceback.format_exc(),
                                                                   'finished_utc': PV.utc_now()})
        return 1
    log('done in %.1f s, diverged %s' % (time.time() - t0, info['diverged']))
    write_json_exclusive(os.path.join(run_dir, 'finished.json'), {'finished_utc': PV.utc_now(), 'elapsed_s': round(time.time() - t0, 1),
                                                                 'diverged': info['diverged'], 'n_samples': int(samples['hist'].shape[0]),
                                                                 'n_params': info.get('n_params')})
    return 0


def parse_free_mb(text):
    vals = [int(x.strip()) for x in text.strip().splitlines() if x.strip().isdigit()]
    return min(vals) if vals else None


def _cli_study(a, code_dir):
    import subprocess
    import sys

    from . import study as ST

    code_dir = code_dir or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    state = PV.working_tree_state(code_dir)
    if not state['clean']:
        print('REFUSED: working tree not clean; modified', state['modified'], 'untracked', state['untracked'])
        return 2
    head8 = state['commit'][:8]
    study_id = a.study_id or ('study_' + head8)
    study_dir = os.path.join(a.results_root, study_id)
    os.makedirs(study_dir, exist_ok=True)
    launch_dir = os.path.join(a.results_root, '_launcher')
    os.makedirs(launch_dir, exist_ok=True)
    log_path = os.path.join(study_dir, 'study.log')
    prov_path = os.path.join(study_dir, 'provenance_' + PV.utc_now().replace(':', '') + '.json')
    settings = {'study_id': study_id, 'steps': a.steps, 'parallel': {'light': a.light_parallel, 'llm': a.llm_parallel},
                'min_free_mb': a.min_free_mb, 'archs': list(C.LEARNED_ARCHS), 'variants': list(C.VARIANTS), 'seeds': [0, 1, 2],
                'code_dir': code_dir}
    write_json_exclusive(prov_path, PV.collect(code_dir, 'study', settings, {}))

    def log(msg):
        line = PV.utc_now() + ' ' + msg
        with open(log_path, 'a', encoding='utf-8', newline='') as fh:
            fh.write(line + chr(10))
        print(line, flush=True)

    env = dict(os.environ)
    env.update({'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'})
    flags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) | getattr(subprocess, 'DETACHED_PROCESS', 0)
    script = os.path.join(code_dir, 'scripts', 'dynamic_svo_run.py')

    def launch(job, rid):
        cmd = [sys.executable, script, 'train', '--data-dir', a.data_dir, '--results-root', a.results_root, '--run-id', rid,
               '--arch', job['arch'], '--variant', job['variant'], '--seed', str(job['seed']), '--steps', str(a.steps),
               '--device', 'cuda', '--idm-run', a.idm_run]
        with open(os.path.join(launch_dir, rid + '.log'), 'x', encoding='utf-8') as logf:
            proc = subprocess.Popen(cmd, cwd=code_dir, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
        with open(os.path.join(launch_dir, rid + '.pid'), 'w', encoding='utf-8') as fh:
            fh.write(str(proc.pid) + chr(10))

    def is_alive(rid):
        p = os.path.join(launch_dir, rid + '.pid')
        if not os.path.isfile(p):
            return False
        try:
            import psutil
            with open(p, encoding='utf-8') as fh:
                pid = int(fh.read().strip())
            if not psutil.pid_exists(pid):
                return False
            proc = psutil.Process(pid)
            return proc.status() != psutil.STATUS_ZOMBIE and any(rid in part for part in proc.cmdline())
        except Exception:
            return False

    def free_mb():
        try:
            r = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=30)
            return parse_free_mb(r.stdout)
        except Exception:
            return None

    def was_launched(rid):
        return os.path.isfile(os.path.join(launch_dir, rid + '.log'))

    jobs = ST.job_list(head8)
    log('study %s start: %d jobs from commit %s in %s' % (study_id, len(jobs), state['commit'], code_dir))
    ST.run_study(jobs, a.results_root, launch, is_alive, free_mb, log,
                 parallel={'light': a.light_parallel, 'llm': a.llm_parallel}, min_free_mb=a.min_free_mb,
                 poll_s=a.poll_s, status_path=os.path.join(study_dir, 'study_status.json'), was_launched=was_launched)
    return 0


def _cli_evaluate(a, loader, code_dir, intervals, expected_idm_md5, model_kwargs):
    import torch

    from . import evaluate as EV

    code_dir = code_dir or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    state = PV.working_tree_state(code_dir)
    if not state['clean']:
        print('REFUSED: working tree not clean; modified', state['modified'], 'untracked', state['untracked'])
        return 2
    if a.split == 'test' and not a.i_confirm_frozen_test_run:
        print('REFUSED: the test split needs --i-confirm-frozen-test-run (analysis_plan.md section 7.5)')
        return 6
    targets = [t for t in a.targets.split(',') if t]
    if not targets:
        print('REFUSED: no targets')
        return 5
    try:
        idm, _, idm_md5 = load_idm_params(a.results_root, a.idm_run, expected_idm_md5)
    except (D.DataIntegrityError, FileNotFoundError) as e:
        print('REFUSED:', str(e))
        return 4
    try:
        run_dir = new_run_dir(a.results_root, a.run_id)
    except FileExistsError:
        print('REFUSED: run folder already exists:', os.path.join(a.results_root, a.run_id))
        return 3
    exps = C.DEV_SET if a.split == 'dev' else C.TEST_SET
    device = a.device if (a.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    settings = {'split': a.split, 'experiments': list(exps), 'targets': targets, 'idm_run': a.idm_run, 'idm_params_md5': idm_md5,
                'device': device, 'chunk': a.chunk, 'warmup_steps': C.WARMUP_STEPS}
    data_files = {} if loader is not None else {e: D.csv_path(a.data_dir, e) for e in exps}
    write_json_exclusive(os.path.join(run_dir, 'provenance.json'), PV.collect(code_dir, a.task, settings, data_files))
    log_path = os.path.join(run_dir, 'run.log')

    def log(msg):
        line = PV.utc_now() + ' ' + msg
        with open(log_path, 'a', encoding='utf-8', newline='') as fh:
            fh.write(line + chr(10))
        print(line, flush=True)

    if loader is None:
        def loader(exp):
            return D.load_experiment(a.data_dir, exp, allow_test=(a.split == 'test'))
    t0 = time.time()
    summary = {}
    try:
        W = EV.build_windows(loader, idm, exps, intervals=intervals, allow_test=(a.split == 'test'))
        log('windows: %d from %s in %.1f s' % (len(W['meta']), ' '.join(exps), time.time() - t0))
        for tgt in targets:
            t1 = time.time()
            if tgt in EV.BASELINES:
                res = EV.run_controller(W, tgt, chunk=a.chunk, device=device)
            else:
                rdir = os.path.join(a.results_root, tgt)
                fin = os.path.join(rdir, 'finished.json')
                if not os.path.isfile(fin):
                    log('skip %s: not finished' % tgt)
                    summary[tgt] = 'not finished'
                    continue
                with open(fin, encoding='utf-8') as fh:
                    if json.load(fh).get('diverged'):
                        log('skip %s: diverged' % tgt)
                        summary[tgt] = 'diverged'
                        continue
                model, s = EV.load_trained(rdir, model_kwargs=model_kwargs, device=device)
                res = EV.run_controller(W, tgt, model=model, chunk=a.chunk, device=device)
                del model
                if device == 'cuda':
                    torch.cuda.empty_cache()
            EV.write_csv(os.path.join(run_dir, 'metrics_' + tgt + '.csv'), res)
            n_coll = sum(1 for r in res if r['collision'])
            summary[tgt] = {'scenarios': len(res), 'collisions': n_coll}
            log('%s: %d scenarios, %d with collision, %.1f s' % (tgt, len(res), n_coll, time.time() - t1))
    except Exception as e:
        log('FAILED: ' + type(e).__name__ + ': ' + str(e))
        write_json_exclusive(os.path.join(run_dir, 'failed.json'), {'error': type(e).__name__ + ': ' + str(e),
                                                                   'traceback': traceback.format_exc(), 'finished_utc': PV.utc_now()})
        return 1
    write_json_exclusive(os.path.join(run_dir, 'finished.json'), {'finished_utc': PV.utc_now(), 'elapsed_s': round(time.time() - t0, 1),
                                                                 'targets': summary})
    return 0


def _cli_summarize(a, code_dir):
    from . import summary as SU

    code_dir = code_dir or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    state = PV.working_tree_state(code_dir)
    if not state['clean']:
        print('REFUSED: working tree not clean; modified', state['modified'], 'untracked', state['untracked'])
        return 2
    runs = [r for r in a.eval_runs.split(',') if r]
    dirs = [os.path.join(a.results_root, r) for r in runs]
    missing = [d for d in dirs if not os.path.isfile(os.path.join(d, 'finished.json'))]
    if not runs or missing:
        print('REFUSED: evaluation runs missing or unfinished:', missing or 'none given')
        return 5
    try:
        run_dir = new_run_dir(a.results_root, a.run_id)
    except FileExistsError:
        print('REFUSED: run folder already exists:', os.path.join(a.results_root, a.run_id))
        return 3
    write_json_exclusive(os.path.join(run_dir, 'provenance.json'), PV.collect(code_dir, a.task, {'eval_runs': runs}, {}))
    data, cluster_of = SU.collect(dirs)
    res = SU.summarize(data, cluster_of)
    write_json_exclusive(os.path.join(run_dir, 'summary.json'), res)
    write_json_exclusive(os.path.join(run_dir, 'finished.json'), {'finished_utc': PV.utc_now(), 'targets': len(data)})
    print('summary written:', os.path.join(run_dir, 'summary.json'))
    return 0
