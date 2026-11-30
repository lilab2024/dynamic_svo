# Paired cluster-bootstrap comparisons with Holm correction (analysis_plan.md sections 7 and 8.2; D032, D037,
# D038, D084 to D086).
import numpy as np

from . import constants as C

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261127


def seed_average(per_seed):
    # per_seed: list of dicts {scenario_key: value} from the non-diverged seeds -> {scenario_key: mean}
    keys = set(per_seed[0])
    for d in per_seed[1:]:
        keys &= set(d)
    return {k: float(np.mean([d[k] for d in per_seed])) for k in sorted(keys)}


def paired_bootstrap(a, b, cluster_of, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    # a, b: {scenario: value}; cluster_of: {scenario: cluster id}. Statistic: mean of a - b over scenarios.
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys], dtype=float)
    cl = [cluster_of[k] for k in keys]
    ids = sorted(set(cl))
    index = {c: i for i, c in enumerate(ids)}
    sums = np.zeros(len(ids))
    cnts = np.zeros(len(ids))
    for c, x in zip(cl, d):
        sums[index[c]] += x
        cnts[index[c]] += 1
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=resamples)
    stats = (w @ sums) / (w @ cnts)
    ge = int((stats >= 0).sum())
    le = int((stats <= 0).sum())
    p_less = (ge + 1) / (resamples + 1)
    p_greater = (le + 1) / (resamples + 1)
    return {'mean_diff': float(d.mean()), 'ci95': (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))),
            'p_less': p_less, 'p_greater': p_greater, 'p_two_sided': min(1.0, 2.0 * min(p_less, p_greater)),
            'n_scenarios': len(keys), 'n_clusters': len(ids)}


def holm(pvals):
    # pvals: {name: p} -> {name: adjusted p}
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def family_tests(seed_avg, cluster_of, arch):
    # seed_avg: {variant: {scenario: FAR}} for one architecture. Family of 9 (D038, D086): V4 and V5 against V0 to
    # V3 (V4 one-sided lower, V5 two-sided) and V5 against V4 (two-sided).
    res = {}
    for base in ('V0', 'V1', 'V2', 'V3'):
        r = paired_bootstrap(seed_avg['V4'], seed_avg[base], cluster_of)
        r['p'] = r['p_less']
        res[arch + ':V4-' + base] = r
        r = paired_bootstrap(seed_avg['V5'], seed_avg[base], cluster_of)
        r['p'] = r['p_two_sided']
        res[arch + ':V5-' + base] = r
    r = paired_bootstrap(seed_avg['V5'], seed_avg['V4'], cluster_of)
    r['p'] = r['p_two_sided']
    res[arch + ':V5-V4'] = r
    adj = holm({k: v['p'] for k, v in res.items()})
    for k in res:
        res[k]['p_holm'] = adj[k]
        res[k]['supported'] = adj[k] <= 0.05
    return res
