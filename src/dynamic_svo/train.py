# Training loop (analysis_plan.md sections 3.3, 3.4, 3.6, 3.8; D025, D036, D059): imitation loss on the recorded
# next-step acceleration plus utility weight times the clipped utility loss of a 50-step rollout (none for V0).
import time

import numpy as np
import torch

from . import calibrate as K
from . import constants as C
from . import diffsim as T
from . import features as FT
from . import models as M


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batch(samples, idx, device, dtype):
    b = {k: samples[k][idx].to(device=device, dtype=dtype) for k in ('hist', 'target', 'lead_x', 'lead_v', 'x0', 'v0', 'v_prev0', 'lengths', 'idm')}
    b['idm_dict'] = {n: b['idm'][:, :, i] for i, n in enumerate(K.PARAM_NAMES)}
    return b


def train(samples, arch, variant, seed, steps=C.TRAIN_STEPS, batch=C.TRAIN_BATCH, device='cpu',
          dtype=torch.float32, log=None, log_every=100, hyper=None, model_kwargs=None):
    log = log or (lambda msg: None)
    hp = dict(C.TRAIN_DEFAULTS[arch]) if hyper is None else dict(hyper)
    if hp.get('lr') is None or hp.get('grad_clip') is None:
        raise ValueError('missing default for ' + arch + '; fix it by the recorded pilot first (D036)')
    uw = 0.0 if variant == 'V0' else hp['utility_weight']
    seed_all(seed)
    model = M.build(arch, **(model_kwargs or {}))
    if hasattr(model, 'prepare'):
        model.prepare(samples)
    model = model.to(device=device, dtype=dtype)
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'])
    gen = torch.Generator().manual_seed(seed)
    n = samples['hist'].shape[0]
    hist_log = []
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch,), generator=gen)
        b = _batch(samples, idx, device, dtype)
        pred = model(b['hist'])
        l_imit = ((pred - b['target']) ** 2).mean()
        l_util = torch.zeros((), device=device, dtype=dtype)
        diag = {}
        if uw > 0:
            res = T.rollout(b['lead_x'], b['lead_v'], b['x0'], b['v0'], b['lengths'], FT.HistoryPolicy(model, b['hist']),
                            b['idm_dict'], variant, C.ROLLOUT_STEPS, v_prev0=b['v_prev0'])
            l_util = res['loss'].mean()
            diag = {'clipped_share': float(res['clipped'].float().mean()), 'shield_share': float(res['shield_active'].float().mean()),
                    'phi_mean': float(res['phi'].mean())}
        l_aux = model.aux_loss(b['hist'], b['target']) if hasattr(model, 'aux_loss') else torch.zeros((), device=device, dtype=dtype)
        loss = l_imit + uw * l_util + C.AUX_LOSS_WEIGHT * l_aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), hp['grad_clip']))
        opt.step()
        if not torch.isfinite(loss):
            log('step %d: non-finite loss, run diverged' % step)
            return model, {'diverged': True, 'step': step, 'history': hist_log}
        if step % log_every == 0 or step == 1 or step == steps:
            rec = {'step': step, 'loss': float(loss), 'imit': float(l_imit), 'util': float(l_util), 'aux': float(l_aux), 'grad_norm': gnorm,
                   't': round(time.time() - t0, 3), **diag}
            hist_log.append(rec)
            log('step %d loss %.4f imit %.4f util %.4f grad %.3f %.1f s' % (step, rec['loss'], rec['imit'], rec['util'], gnorm, time.time() - t0))
    sec_per_step = (hist_log[-1]['t'] - hist_log[0]['t']) / (steps - 1) if steps > 1 else None
    peak = torch.cuda.max_memory_reserved() / 2 ** 20 if str(device).startswith('cuda') else None
    return model, {'diverged': False, 'step': steps, 'history': hist_log, 'n_params': M.n_params(model),
                   'elapsed_s': round(time.time() - t0, 1), 'hyper': hp, 'utility_weight_used': uw,
                   'sec_per_step': sec_per_step, 'peak_mem_mb': peak}


def follower_gradient_norm(model, samples, variant, n=16, device='cpu', dtype=torch.float32):
    # R2.3 diagnostic: norm of the gradient of the follower reward term with respect to the model parameters.
    b = _batch(samples, torch.arange(min(n, samples['hist'].shape[0])), device, dtype)
    model.zero_grad(set_to_none=True)
    res = T.rollout(b['lead_x'], b['lead_v'], b['x0'], b['v0'], b['lengths'], FT.HistoryPolicy(model, b['hist']),
                    b['idm_dict'], variant, C.ROLLOUT_STEPS, v_prev0=b['v_prev0'])
    res['r_other_rear'].mean().backward()
    g = [p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None]
    return float(torch.sqrt(sum(g))) if g else 0.0
