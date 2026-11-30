# Per-scenario metrics (analysis_plan.md section 6; D031, D042, D087). Platoon layout: 0-2 replayed leaders
# (L3, L2, L1), 3 ego, 4 and later simulated followers. Standard deviations use ddof 0. Steps from the first
# collision on are excluded and the scenario is flagged.
import numpy as np

from . import constants as C
from . import sim as S

EGO = 3


def gaps(x, lengths):
    # x: (N, T+1), lengths: (N,) -> gap of vehicle i to vehicle i-1, row 0 is +inf
    g = np.full_like(x, np.inf)
    g[1:] = x[:-1] - lengths[:-1, None] - x[1:]
    return g


def scenario_metrics(x, v, lengths, shield_active, shield_infeasible, warmup=C.WARMUP_STEPS):
    x = np.asarray(x, dtype=float)
    v = np.asarray(v, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    g = gaps(x, lengths)
    T1 = x.shape[1]
    bad = np.nonzero((g[EGO:] <= 0).any(axis=0))[0]
    coll = int(bad[0]) if len(bad) else None
    end = coll if coll is not None else T1
    vv = v[:, :end]
    gg = g[:, :end]
    sd = vv.std(axis=1)
    last = v.shape[0] - 1
    out = {'collision': coll is not None, 'collision_step': coll, 'valid_steps': end}
    out['far'] = float(sd[last] / sd[EGO - 1]) if sd[EGO - 1] > 0 else float('nan')
    for i in range(EGO, v.shape[0]):
        out['pair_ratio_%d' % (i - EGO)] = float(sd[i] / sd[i - 1]) if sd[i - 1] > 0 else float('nan')
    out['speed_std'] = float(sd[EGO:].mean())
    out['spacing_std'] = float(gg[EGO:].std(axis=1).mean())
    out['min_gap_ego'] = float(gg[EGO].min())
    closing = vv[EGO:] - vv[EGO - 1:-1]
    mask = closing > 0
    ttc = gg[EGO:][mask] / closing[mask]
    out['ttc_p05'] = float(np.percentile(ttc, 5)) if ttc.size else float('inf')
    sa = np.asarray(shield_active, dtype=bool)[warmup:max(end - 1, warmup)]
    si = np.asarray(shield_infeasible, dtype=bool)[warmup:max(end - 1, warmup)]
    out['shield_share'] = float(sa.mean()) if sa.size else 0.0
    out['infeasible_steps'] = int(si.sum())
    h = S.barrier(gg[EGO, warmup:], vv[EGO, warmup:], vv[EGO - 1, warmup:])
    out['h_negative_steps'] = int((h < 0).sum())
    out['mean_speed'] = float(vv[EGO:].mean())
    spacing = (gg[EGO:] + lengths[EGO - 1:-1, None]).mean()
    out['flow_vph'] = float(3600.0 * out['mean_speed'] / spacing) if spacing > 0 else float('nan')
    return out
