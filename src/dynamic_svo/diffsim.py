# Differentiable platoon rollout in PyTorch for training (analysis_plan.md sections 3.4, 4.5, 5; D024, D030, D056).
# Same physics as sim.py: ballistic update, IDM followers clipped to [-9, a], braking-distance shield on the ego.
import torch

from . import constants as C
from . import svo as V


def ballistic_step(x, v, a, dt=C.SIM_DT_S):
    v_new = v + a * dt
    stops = v_new < 0
    neg_a = torch.clamp(-a, min=1e-12)
    dx_stop = torch.where(a < 0, v * v / (2.0 * neg_a), torch.zeros_like(v))
    dx = torch.where(stops, dx_stop, v * dt + 0.5 * a * dt * dt)
    return x + dx, torch.where(stops, torch.zeros_like(v), v_new)


def idm_accel(v, v_lead, gap, p, delta=C.IDM_DELTA):
    s_star = p['s0'] + torch.relu(v * p['T'] + v * (v - v_lead) / (2.0 * torch.sqrt(p['a'] * p['b'])))
    safe = gap > 0
    ratio = torch.where(safe, s_star / torch.where(safe, gap, torch.ones_like(gap)), torch.zeros_like(gap))
    acc = p['a'] * (1.0 - (v / p['v0']) ** delta - ratio ** 2)
    acc = torch.maximum(torch.minimum(acc, p['a']), torch.full_like(acc, C.HUMAN_A_MIN))
    return torch.where(safe, acc, torch.full_like(acc, C.HUMAN_A_MIN))


def safe_gap(v, v_lead):
    return C.S0_SAFE + v * C.TAU_SAFE + v * v / (2.0 * C.B_EGO) - v_lead * v_lead / (2.0 * C.B_LEAD)


def safety_upper_bound(gap, v, v_lead, dt=C.SIM_DT_S):
    vn = v_lead - C.B_LEAD * dt
    lstop = vn < 0
    dx_l = torch.where(lstop, v_lead * v_lead / (2.0 * C.B_LEAD), v_lead * dt - 0.5 * C.B_LEAD * dt * dt)
    vl_n = torch.where(lstop, torch.zeros_like(vn), vn)
    target = (1.0 - C.GAMMA_CBF) * (gap - safe_gap(v, v_lead))
    k0 = gap + dx_l - C.S0_SAFE + vl_n * vl_n / (2.0 * C.B_LEAD) - target
    beta = 0.5 * dt + C.TAU_SAFE
    f0 = k0 - 0.5 * dt * v
    disc = beta * beta + 2.0 * torch.clamp(f0, min=0.0) / C.B_EGO
    a_move = (C.B_EGO * (-beta + torch.sqrt(disc)) - v) / dt
    pos = k0 > 0
    a_stop = torch.where(pos, -(v * v) / (2.0 * torch.where(pos, k0, torch.ones_like(k0))),
                         torch.full_like(k0, -float('inf')))
    a_stop = torch.where((v == 0) & (k0 >= 0), torch.full_like(k0, -float('inf')), a_stop)
    bound = torch.minimum(torch.where(f0 >= 0, a_move, a_stop), torch.full_like(k0, C.A_MAX))
    return bound, bound >= C.A_MIN


def shield(a_cmd, gap, v, v_lead, dt=C.SIM_DT_S):
    bound, feasible = safety_upper_bound(gap, v, v_lead, dt)
    a = torch.clamp(torch.minimum(a_cmd, bound), C.A_MIN, C.A_MAX)
    return a, (a_cmd > bound) & feasible, ~feasible


def rollout(lead_x, lead_v, x0, v0, lengths, policy, idm_params, variant, horizon=C.ROLLOUT_STEPS,
            v_prev0=None, shield_ego=True, dt=C.SIM_DT_S):
    # lead_x, lead_v: (B, 3, >= horizon + 1); x0, v0: (B, 1 + F) ego then followers; lengths: (B, 3 + 1 + F);
    # idm_params: dict of (B, F) tensors; policy(obs) -> (B,) acceleration command at step k.
    if variant not in ('V1', 'V2', 'V3', 'V4', 'V5'):
        raise ValueError('variant ' + str(variant) + ' has no utility term to roll out')
    B = x0.shape[0]
    n_lead = lead_x.shape[1]
    xs = [torch.cat([lead_x[:, :, 0], x0], dim=1)]
    vs = [torch.cat([lead_v[:, :, 0], v0], dim=1)]
    v_prev = vs[0] if v_prev0 is None else v_prev0
    out = {k: [] for k in ('loss', 'u', 'phi', 'r_ego', 'r_other', 'r_other_rear', 'r_other_front', 'clipped',
                           'shield_active', 'shield_infeasible')}
    ego = n_lead
    for k in range(horizon):
        x, v = xs[-1], vs[-1]
        gap = torch.cat([torch.full_like(x[:, :1], float('inf')), x[:, :-1] - lengths[:, :-1] - x[:, 1:]], dim=1)
        obs = {'step': k, 'x': x, 'v': v, 'gap': gap, 'length': lengths, 'v_prev': v_prev, 'ego': ego}
        a_cmd = policy(obs)
        if shield_ego:
            a_e, act, inf = shield(a_cmd, gap[:, ego], v[:, ego], v[:, ego - 1], dt)
        else:
            a_e = a_cmd
            act = torch.zeros(B, dtype=torch.bool)
            inf = torch.zeros(B, dtype=torch.bool)
        a_f = idm_accel(v[:, ego + 1:], v[:, ego:-1], gap[:, ego + 1:], idm_params)
        a_sim = torch.cat([a_e[:, None], a_f], dim=1)
        xn_sim, vn_sim = ballistic_step(x[:, ego:], v[:, ego:], a_sim, dt)
        xn = torch.cat([lead_x[:, :, k + 1], xn_sim], dim=1)
        vn = torch.cat([lead_v[:, :, k + 1], vn_sim], dim=1)
        gapn = torch.cat([torch.full_like(xn[:, :1], float('inf')), xn[:, :-1] - lengths[:, :-1] - xn[:, 1:]], dim=1)
        ph = V.phi(variant, vn, gapn)
        re = V.r_ego(vn[:, ego], V.desired_speed(vn), V.front_spacing(gapn))
        rear, front, ref = V.r_other_terms(vn, v)
        ro = (rear - front) / ref
        u = V.utility(ph, re, ro)
        loss, clipped = V.utility_loss(u)
        for key, val in (('loss', loss), ('u', u), ('phi', ph), ('r_ego', re), ('r_other', ro), ('r_other_rear', rear / ref),
                         ('r_other_front', front / ref), ('clipped', clipped), ('shield_active', act),
                         ('shield_infeasible', inf)):
            out[key].append(val)
        v_prev = v
        xs.append(xn)
        vs.append(vn)
    res = {k: torch.stack(val, dim=1) for k, val in out.items()}
    res['x'] = torch.stack(xs, dim=2)
    res['v'] = torch.stack(vs, dim=2)
    return res


@torch.no_grad()
def simulate(lead_x, lead_v, x0, v0, lengths, policy, idm_params, horizon, shield_ego=True, ego_rec=None,
             warmup=0, v_prev0=None, dt=C.SIM_DT_S):
    # Evaluation run without gradients (analysis_plan.md sections 4 and 6; D081). For k < warmup the ego follows
    # its recording ego_rec = (x_rec, v_rec) of shape (B, >= warmup + 1); the policy is still called every step
    # so that stateful controllers see the history, but its output is used only from step warmup on.
    B = x0.shape[0]
    n_lead = lead_x.shape[1]
    ego = n_lead
    xs = [torch.cat([lead_x[:, :, 0], x0], dim=1)]
    vs = [torch.cat([lead_v[:, :, 0], v0], dim=1)]
    v_prev = vs[0] if v_prev0 is None else v_prev0
    acc, act_l, inf_l = [], [], []
    for k in range(horizon):
        x, v = xs[-1], vs[-1]
        gap = torch.cat([torch.full_like(x[:, :1], float('inf')), x[:, :-1] - lengths[:, :-1] - x[:, 1:]], dim=1)
        obs = {'step': k, 'x': x, 'v': v, 'gap': gap, 'length': lengths, 'v_prev': v_prev, 'ego': ego}
        a_cmd = policy(obs)
        a_f = idm_accel(v[:, ego + 1:], v[:, ego:-1], gap[:, ego + 1:], idm_params)
        xn_f, vn_f = ballistic_step(x[:, ego + 1:], v[:, ego + 1:], a_f, dt)
        if k < warmup:
            xe_n, ve_n = ego_rec[0][:, k + 1], ego_rec[1][:, k + 1]
            a_e = (ve_n - v[:, ego]) / dt
            act = torch.zeros(B, dtype=torch.bool, device=x.device)
            inf = torch.zeros(B, dtype=torch.bool, device=x.device)
        else:
            if shield_ego:
                a_e, act, inf = shield(a_cmd, gap[:, ego], v[:, ego], v[:, ego - 1], dt)
            else:
                a_e = a_cmd
                act = torch.zeros(B, dtype=torch.bool, device=x.device)
                inf = torch.zeros(B, dtype=torch.bool, device=x.device)
            xe_n, ve_n = ballistic_step(x[:, ego], v[:, ego], a_e, dt)
        xn = torch.cat([lead_x[:, :, k + 1], xe_n[:, None], xn_f], dim=1)
        vn = torch.cat([lead_v[:, :, k + 1], ve_n[:, None], vn_f], dim=1)
        acc.append(torch.cat([a_e[:, None], a_f], dim=1))
        act_l.append(act)
        inf_l.append(inf)
        v_prev = v
        xs.append(xn)
        vs.append(vn)
    return {'x': torch.stack(xs, dim=2), 'v': torch.stack(vs, dim=2), 'a': torch.stack(acc, dim=2),
            'shield_active': torch.stack(act_l, dim=1), 'shield_infeasible': torch.stack(inf_l, dim=1)}
