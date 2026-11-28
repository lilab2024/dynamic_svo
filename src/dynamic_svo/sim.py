# Platoon simulator: ballistic update (D040), IDM humans clipped at -9 m/s2 (D041),
# braking-distance discrete-time CBF on the immediate leader gap (D028, D033),
# first collision stops the scenario (D042). analysis_plan.md sections 4 and 5.
import numpy as np

from . import constants as C


def ballistic_step(x, v, a, dt=C.SIM_DT_S):
    x = np.asarray(x, dtype=float)
    v = np.asarray(v, dtype=float)
    a = np.asarray(a, dtype=float)
    v_new = v + a * dt
    stops = v_new < 0
    dx = np.where(stops, np.where(a < 0, v * v / (2.0 * np.maximum(-a, 1e-12)), 0.0), v * dt + 0.5 * a * dt * dt)
    return x + dx, np.where(stops, 0.0, v_new)


def idm_accel(v, v_lead, gap, p, delta=C.IDM_DELTA):
    v = np.asarray(v, dtype=float)
    v_lead = np.asarray(v_lead, dtype=float)
    gap = np.asarray(gap, dtype=float)
    s_star = p['s0'] + np.maximum(0.0, v * p['T'] + v * (v - v_lead) / (2.0 * np.sqrt(p['a'] * p['b'])))
    safe = gap > 0
    ratio = np.where(safe, s_star / np.where(safe, gap, 1.0), 0.0)
    acc = p['a'] * (1.0 - (v / p['v0']) ** delta - ratio ** 2)
    acc = np.clip(acc, C.HUMAN_A_MIN, p['a'])
    return np.where(safe, acc, C.HUMAN_A_MIN)


def safe_gap(v, v_lead):
    v = np.asarray(v, dtype=float)
    v_lead = np.asarray(v_lead, dtype=float)
    return C.S0_SAFE + v * C.TAU_SAFE + v * v / (2.0 * C.B_EGO) - v_lead * v_lead / (2.0 * C.B_LEAD)


def barrier(gap, v, v_lead):
    return np.asarray(gap, dtype=float) - safe_gap(v, v_lead)


def _leader_worst_step(v_lead, dt=C.SIM_DT_S):
    v_lead = np.asarray(v_lead, dtype=float)
    vn = v_lead - C.B_LEAD * dt
    stops = vn < 0
    dx = np.where(stops, v_lead * v_lead / (2.0 * C.B_LEAD), v_lead * dt - 0.5 * C.B_LEAD * dt * dt)
    return dx, np.where(stops, 0.0, vn)


def next_barrier_worst_case(gap, v, v_lead, a, dt=C.SIM_DT_S):
    dx_l, vl_n = _leader_worst_step(v_lead, dt)
    xe, ve = ballistic_step(np.zeros_like(np.asarray(v, dtype=float)), v, a, dt)
    return barrier(np.asarray(gap, dtype=float) + dx_l - xe, ve, vl_n)


def safety_upper_bound(gap, v, v_lead, dt=C.SIM_DT_S):
    # Largest ego acceleration a with h(k+1) >= (1 - gamma) h(k) when the leader brakes at B_LEAD.
    # Returns (bound clipped at A_MAX, feasible flag = bound >= A_MIN).
    gap = np.asarray(gap, dtype=float)
    v = np.asarray(v, dtype=float)
    v_lead = np.asarray(v_lead, dtype=float)
    dx_l, vl_n = _leader_worst_step(v_lead, dt)
    target = (1.0 - C.GAMMA_CBF) * barrier(gap, v, v_lead)
    k0 = gap + dx_l - C.S0_SAFE + vl_n * vl_n / (2.0 * C.B_LEAD) - target
    beta = 0.5 * dt + C.TAU_SAFE
    f0 = k0 - 0.5 * dt * v
    disc = beta * beta + 2.0 * np.maximum(f0, 0.0) / C.B_EGO
    u_star = C.B_EGO * (-beta + np.sqrt(disc))
    a_move = (u_star - v) / dt
    with np.errstate(divide='ignore', invalid='ignore'):
        a_stop = np.where(k0 > 0, -(v * v) / (2.0 * np.where(k0 > 0, k0, 1.0)), -np.inf)
    a_stop = np.where((v == 0) & (k0 >= 0), -np.inf, a_stop)
    bound = np.where(f0 >= 0, a_move, a_stop)
    bound = np.minimum(bound, C.A_MAX)
    return bound, bound >= C.A_MIN


def shield(a_cmd, gap, v, v_lead, dt=C.SIM_DT_S):
    bound, feasible = safety_upper_bound(gap, v, v_lead, dt)
    a_cmd = np.asarray(a_cmd, dtype=float)
    active = a_cmd > bound
    a = np.clip(np.minimum(a_cmd, bound), C.A_MIN, C.A_MAX)
    return a, active & feasible, ~feasible


def idm_controller(p):
    def ctrl(obs):
        i = obs['ego']
        return float(idm_accel(obs['v'][i], obs['v'][i - 1], obs['gap'][i], p))
    return ctrl


def rollout(lead_x, lead_v, x0, v0, lengths, ego_controller, follower_params, shield_ego=True, dt=C.SIM_DT_S):
    lead_x = np.asarray(lead_x, dtype=float)
    lead_v = np.asarray(lead_v, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    n_lead, T = lead_x.shape
    n_sim = len(x0)
    if len(follower_params) != n_sim - 1:
        raise ValueError('need one IDM parameter set per simulated follower')
    n = n_lead + n_sim
    X = np.full((n, T), np.nan)
    V = np.full((n, T), np.nan)
    A = np.full((n, T), np.nan)
    X[:n_lead] = lead_x
    V[:n_lead] = lead_v
    X[n_lead:, 0] = x0
    V[n_lead:, 0] = v0
    act = np.zeros(T - 1, dtype=bool)
    inf = np.zeros(T - 1, dtype=bool)
    ego = n_lead
    collision = None
    steps_run = T
    for k in range(T - 1):
        gap = np.full(n, np.inf)
        gap[1:] = X[:-1, k] - lengths[:-1] - X[1:, k]
        obs = {'step': k, 'ego': ego, 'x': X[:, k], 'v': V[:, k], 'gap': gap, 'length': lengths}
        a_cmd = float(ego_controller(obs))
        if shield_ego:
            a_e, a_act, a_inf = shield(np.array([a_cmd]), gap[ego:ego + 1], V[ego:ego + 1, k], V[ego - 1:ego, k], dt)
            A[ego, k] = a_e[0]
            act[k] = a_act[0]
            inf[k] = a_inf[0]
        else:
            A[ego, k] = a_cmd
        for j, p in enumerate(follower_params):
            i = ego + 1 + j
            A[i, k] = idm_accel(V[i, k], V[i - 1, k], gap[i], p)
        X[n_lead:, k + 1], V[n_lead:, k + 1] = ballistic_step(X[n_lead:, k], V[n_lead:, k], A[n_lead:, k], dt)
        g_next = X[ego - 1:-1, k + 1] - lengths[ego - 1:-1] - X[ego:, k + 1]
        bad = np.nonzero(g_next <= 0)[0]
        if len(bad):
            i = ego + int(bad[0])
            collision = {'step': k + 1, 'pair': (i - 1, i)}
            steps_run = k + 2
            X[n_lead:, k + 2:] = np.nan
            V[n_lead:, k + 2:] = np.nan
            break
    return {'x': X, 'v': V, 'a': A, 'collision': collision, 'steps_run': steps_run,
            'shield_active': act, 'shield_infeasible': inf}
