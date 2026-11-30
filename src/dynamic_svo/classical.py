# Classical ego controllers in PyTorch for batched evaluation (analysis_plan.md section 3.1; D034, D035, D082).
# Each controller is called with an observation dict at every step and returns a (B,) acceleration command;
# the safety layer is applied by the simulator.
import torch

from . import constants as C

EGO = 3


def _lowlevel(v_cmd, v):
    tau = torch.where(v_cmd - v <= -C.LOWLEVEL_BRAKE_THRESHOLD, torch.full_like(v, C.LOWLEVEL_TAU_BRAKE),
                      torch.full_like(v, C.LOWLEVEL_TAU_ACC))
    return (v_cmd - v) / tau


class RunningMean:
    # Mean over the last AVG_WINDOW_STEPS values; history before the window (inside the usable interval only)
    # is given as a (B, AVG_WINDOW_STEPS) tensor padded with NaN where no data exist (D082).
    def __init__(self, prehistory):
        self.buf = prehistory.clone()

    def push(self, x):
        self.buf = torch.cat([self.buf[:, 1:], x[:, None]], dim=1)

    def mean(self):
        return torch.nanmean(self.buf, dim=1)


def acc_controller():
    def ctrl(obs):
        v = obs['v'][:, EGO]
        vl = obs['v'][:, EGO - 1]
        s = obs['gap'][:, EGO]
        return C.ACC_K1 * (s - C.ACC_S0 - C.ACC_T * v) + C.ACC_K2 * (vl - v)
    return ctrl


def follower_stopper_command(gap, v_ego, v_lead, U):
    dv = torch.clamp(v_lead - v_ego, max=0.0)
    dx = [C.FS_DX0[k] + dv * dv / (2.0 * C.FS_D[k]) for k in range(3)]
    vv = torch.minimum(torch.clamp(v_lead, min=0.0), U)
    r2 = vv * (gap - dx[0]) / (dx[1] - dx[0])
    r3 = vv + (U - vv) * (gap - dx[1]) / (dx[2] - dx[1])
    return torch.where(gap <= dx[0], torch.zeros_like(gap),
                       torch.where(gap <= dx[1], r2, torch.where(gap <= dx[2], r3, U)))


def follower_stopper(lead_prehistory):
    mean = RunningMean(lead_prehistory)

    def ctrl(obs):
        v = obs['v'][:, EGO]
        vl = obs['v'][:, EGO - 1]
        mean.push(vl)
        v_cmd = follower_stopper_command(obs['gap'][:, EGO], v, vl, mean.mean())
        return _lowlevel(v_cmd, v)
    return ctrl


def pi_saturation(ego_prehistory):
    mean = RunningMean(ego_prehistory)
    state = {'v_cmd': None}

    def ctrl(obs):
        v = obs['v'][:, EGO]
        vl = obs['v'][:, EGO - 1]
        gap = obs['gap'][:, EGO]
        mean.push(v)
        U = mean.mean()
        if state['v_cmd'] is None:
            state['v_cmd'] = v.clone()
        v_target = U + C.PI_VCATCH * torch.clamp((gap - C.PI_GL) / (C.PI_GU - C.PI_GL), 0.0, 1.0)
        dxs = torch.clamp(C.PI_HEADWAY * (vl - v), min=C.PI_DXS_MIN)
        alpha = torch.clamp((gap - dxs) / C.PI_GAMMA, 0.0, 1.0)
        beta = 1.0 - 0.5 * alpha
        state['v_cmd'] = beta * (alpha * v_target + (1.0 - alpha) * vl) + (1.0 - beta) * state['v_cmd']
        return _lowlevel(state['v_cmd'], v)
    return ctrl
