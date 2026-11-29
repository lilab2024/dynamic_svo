# Budget rule from the timing trial (analysis_plan.md section 8.1; D026, D071 to D073).
import math

from . import constants as C

UTILITY_VARIANTS = ('V1', 'V2', 'V3', 'V4', 'V5')


def group(arch):
    return 'llm' if arch in C.LLM_ARCHS else 'light'


def choose_parallel(by_k, mem_cap_mb=C.GPU_MEM_CAP_MB):
    # by_k: {k: {'throughput': aggregate steps per second, 'mem_mb': total reserved memory}}; returns (k, speedup)
    ok = {k: v for k, v in by_k.items() if k in C.PARALLEL_CANDIDATES and v['mem_mb'] <= mem_cap_mb}
    if 1 not in ok:
        raise ValueError('single-job measurement missing or above the memory cap')
    k = max(sorted(ok), key=lambda kk: ok[kk]['throughput'])
    return k, ok[k]['throughput'] / ok[1]['throughput']


def projected_hours(sec_per_step, speedup, seeds, steps):
    # sec_per_step: {(arch, 'V4'): s, (arch, 'V0'): s} for every architecture; speedup: {'light': f, 'llm': f}
    total = 0.0
    for arch in C.TRAIN_DEFAULTS:
        per_seed = sec_per_step[(arch, 'V0')] + len(UTILITY_VARIANTS) * sec_per_step[(arch, 'V4')]
        total += per_seed * steps * seeds / speedup[group(arch)]
    return total / 3600.0


def decide(sec_per_step, speedup, steps=C.TRAIN_STEPS):
    h5 = projected_hours(sec_per_step, speedup, 5, steps)
    if h5 <= C.BUDGET_HOURS_5_SEEDS:
        return {'seeds': 5, 'steps': steps, 'hours': h5, 'rule': 'projection with 5 seeds at or below 72 h'}
    h3 = projected_hours(sec_per_step, speedup, 3, steps)
    if h3 <= C.WALL_CAP_HOURS:
        return {'seeds': 3, 'steps': steps, 'hours': h3, 'rule': '5 seeds above 72 h; 3 seeds within 336 h'}
    per_step_hours = h3 / steps
    s = int(math.floor(C.WALL_CAP_HOURS / per_step_hours / C.STEP_ROUND)) * C.STEP_ROUND
    s = min(s, steps)
    if s < C.MIN_TRAIN_STEPS:
        return {'seeds': 3, 'steps': None, 'hours': per_step_hours * C.MIN_TRAIN_STEPS,
                'rule': 'infeasible: even 2000 steps with 3 seeds exceed 336 h; author decision needed'}
    return {'seeds': 3, 'steps': s, 'hours': per_step_hours * s,
            'rule': '3 seeds above 336 h at %d steps; steps reduced uniformly to %d' % (steps, s)}
