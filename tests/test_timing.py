import pytest

from dynamic_svo import constants as C
from dynamic_svo import timing as TM


def _sps(light, llm, v0_share=0.1):
    out = {}
    for a in C.TRAIN_DEFAULTS:
        s = llm if a in C.LLM_ARCHS else light
        out[(a, 'V4')] = s
        out[(a, 'V0')] = s * v0_share
    return out


def test_constants():
    assert C.TIMING_STEPS == 50 and C.PARALLEL_CANDIDATES == (1, 2, 4, 6, 8) and C.GPU_MEM_CAP_MB == 20480
    assert (C.BUDGET_HOURS_5_SEEDS, C.WALL_CAP_HOURS, C.STEP_ROUND, C.MIN_TRAIN_STEPS) == (72.0, 336.0, 500, 2000)
    assert C.LLM_ARCHS == ('qwen', 'sandra_qwen')
    assert C.LEARNED_ARCHS == ('lstm', 'tcn', 'transformer', 'diffusion', 'vadv2', 'qwen', 'sandra_qwen')
    assert C.DROPPED_ARCHS == ('mamba', 'transformer_attnres')


def test_choose_parallel_respects_memory_cap():
    by_k = {1: {'throughput': 1.0, 'mem_mb': 1000}, 2: {'throughput': 1.8, 'mem_mb': 2000},
            4: {'throughput': 3.0, 'mem_mb': 4000}, 8: {'throughput': 4.0, 'mem_mb': 30000}}
    assert TM.choose_parallel(by_k) == (4, 3.0)
    with pytest.raises(ValueError):
        TM.choose_parallel({2: {'throughput': 1.0, 'mem_mb': 10}})


def test_projected_hours_formula():
    sps = _sps(1.0, 2.0, v0_share=0.0)
    h = TM.projected_hours(sps, {'light': 1.0, 'llm': 1.0}, seeds=1, steps=3600)
    assert h == pytest.approx(5 * 5 * 1.0 + 2 * 5 * 2.0)
    h2 = TM.projected_hours(sps, {'light': 5.0, 'llm': 2.0}, seeds=1, steps=3600)
    assert h2 == pytest.approx(5 * 5 / 5.0 + 2 * 5 * 2.0 / 2.0)


def test_decide_branches():
    fast = TM.decide(_sps(0.01, 0.02), {'light': 1.0, 'llm': 1.0})
    assert fast['seeds'] == 5 and fast['steps'] == 5000 and fast['hours'] <= 72
    mid = TM.decide(_sps(0.5, 1.0), {'light': 1.0, 'llm': 1.0})
    assert mid['seeds'] == 3 and mid['steps'] == 5000 and 72 < TM.projected_hours(_sps(0.5, 1.0), {'light': 1.0, 'llm': 1.0}, 5, 5000)
    slow = TM.decide(_sps(2.5, 6.0), {'light': 1.0, 'llm': 1.0})
    assert slow['seeds'] == 3 and slow['steps'] % 500 == 0 and 2000 <= slow['steps'] < 5000 and slow['hours'] <= 336
    nope = TM.decide(_sps(10.0, 30.0), {'light': 1.0, 'llm': 1.0})
    assert nope['steps'] is None and 'infeasible' in nope['rule']


def test_decision_from_the_timing_trial_f043():
    sps = {('lstm', 'V4'): 1.069, ('lstm', 'V0'): 0.006, ('tcn', 'V4'): 1.136, ('tcn', 'V0'): 0.007,
           ('mamba', 'V4'): 8.116, ('mamba', 'V0'): 0.149, ('transformer', 'V4'): 1.337, ('transformer', 'V0'): 0.013,
           ('transformer_attnres', 'V4'): 1.425, ('transformer_attnres', 'V0'): 0.014, ('diffusion', 'V4'): 1.374,
           ('diffusion', 'V0'): 0.022, ('vadv2', 'V4'): 1.366, ('vadv2', 'V0'): 0.021, ('qwen', 'V4'): 1.791,
           ('qwen', 'V0'): 0.145, ('sandra_qwen', 'V4'): 1.980, ('sandra_qwen', 'V0'): 0.271}
    light = {1: {'throughput': 1 / 1.069, 'mem_mb': 200}, 2: {'throughput': 1.971, 'mem_mb': 400},
             4: {'throughput': 3.393, 'mem_mb': 800}, 6: {'throughput': 3.464, 'mem_mb': 1200},
             8: {'throughput': 3.434, 'mem_mb': 1600}}
    llm = {1: {'throughput': 1 / 1.791, 'mem_mb': 12608}, 2: {'throughput': 0.046, 'mem_mb': 25216}}
    kl, fl = TM.choose_parallel(light)
    kq, fq = TM.choose_parallel(llm)
    assert (kl, kq) == (6, 1) and fq == 1.0
    d = TM.decide(sps, {'light': fl, 'llm': fq})
    assert d['seeds'] == 3 and d['steps'] == 5000 and 100 < d['hours'] < 130
