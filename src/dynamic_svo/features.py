# Controller inputs (D057, D060): 6 speeds (L3, L2, L1, ego, F1, F2), 5 gaps (L2-L3, L1-L2, ego-L1, F1-ego,
# F2-F1) and the previous ego acceleration, scaled by fixed constants.
import torch

from . import constants as C

EGO = 3


def step_features(v, gap, v_prev, dt=C.SIM_DT_S):
    s = C.FEATURE_SCALE
    a_prev = (v[:, EGO] - v_prev[:, EGO]) / dt
    return torch.cat([v[:, 0:6] / s['speed'], gap[:, 1:6] / s['gap'], (a_prev / s['accel'])[:, None]], dim=1)


class HistoryPolicy:
    # Wraps a model that maps (B, HISTORY_STEPS, N_FEATURES) to (B,) accelerations for use inside a rollout.
    def __init__(self, model, history):
        self.model = model
        self.hist = history

    def __call__(self, obs):
        if obs['step'] > 0:
            f = step_features(obs['v'], obs['gap'], obs['v_prev'])
            self.hist = torch.cat([self.hist[:, 1:], f[:, None, :]], dim=1)
        if hasattr(self.model, 'act'):
            return self.model.act(self.hist, obs['step'])
        return self.model(self.hist)


class EvalPolicy:
    # Evaluation wrapper: builds the input history from the simulated platoon at every step (ego replayed during
    # the warm-up) and lets the model act from step `warmup` on; Qwen models count their reading steps from there.
    def __init__(self, model, batch, warmup=C.WARMUP_STEPS, dtype=None, device=None):
        self.model = model
        self.warmup = warmup
        self.hist = None
        self.batch = batch
        self.dtype = dtype
        self.device = device

    def __call__(self, obs):
        f = step_features(obs['v'], obs['gap'], obs['v_prev'])
        if self.dtype is not None:
            f = f.to(dtype=self.dtype, device=self.device)
        if self.hist is None:
            self.hist = f[:, None, :].repeat(1, C.HISTORY_STEPS, 1)
        else:
            self.hist = torch.cat([self.hist[:, 1:], f[:, None, :]], dim=1)
        k = obs['step'] - self.warmup
        if k < 0:
            return torch.zeros(obs['v'].shape[0], dtype=obs['v'].dtype, device=obs['v'].device)
        if hasattr(self.model, 'act'):
            out = self.model.act(self.hist, k)
        else:
            out = self.model(self.hist)
        return out.to(dtype=obs['v'].dtype, device=obs['v'].device)
