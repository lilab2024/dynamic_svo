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

RUN_ID_RE = re.compile('^[A-Za-z0-9_.-]+$')


def new_run_dir(results_root, run_id):
    if not RUN_ID_RE.match(run_id):
        raise ValueError('run id may contain only letters, digits, dot, underscore and hyphen')
    os.makedirs(results_root, exist_ok=True)
    path = os.path.join(results_root, run_id)
    os.mkdir(path)
    return path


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


def cli(argv, loader=None, code_dir=None, intervals=None):
    ap = argparse.ArgumentParser(prog='dynamic_svo')
    ap.add_argument('task', choices=['calibrate'])
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--results-root', required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--seed', type=int, default=C.CAL_SEED)
    ap.add_argument('--maxiter', type=int, default=C.CAL_MAXITER)
    ap.add_argument('--popsize', type=int, default=C.CAL_POPSIZE)
    ap.add_argument('--tol', type=float, default=C.CAL_TOL)
    a = ap.parse_args(argv)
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
