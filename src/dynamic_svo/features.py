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
