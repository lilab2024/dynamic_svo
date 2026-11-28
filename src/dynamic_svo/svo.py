# SVO utility terms in PyTorch (analysis_plan.md section 3.2; original manuscript section III with
# inverse-rank weights, 3 front and 2 rear pairs, speed and spacing floors, detached phi: D052 to D056).
# Platoon layout along dim 1: 0, 1, 2 replayed leaders (farthest first), 3 ego, 4 and later followers.
# gap[:, i] is the bumper-to-bumper gap of vehicle i to vehicle i - 1.
import math

import torch

from . import constants as C

EGO = 3
FRONT_PAIRS = (3, 2, 1)  # follower index of each front pair, rank 1, 2, 3
FRONT_LEADS = (2, 1, 0)  # leader of each front pair
REAR_PAIRS = (4, 5)  # follower index of each rear pair, rank 1, 2


def _weights(ranks, like):
    w = torch.tensor([1.0 / r for r in ranks], dtype=like.dtype, device=like.device)
    return w / w.sum()


def front_spacing(gap):
    g = torch.clamp(gap[:, list(FRONT_PAIRS)], min=C.SVO_SPACING_FLOOR)
    return (g * _weights(C.FRONT_PAIR_RANKS, gap)).sum(dim=1)


def rear_spacing(gap):
    g = torch.clamp(gap[:, list(REAR_PAIRS)], min=C.SVO_SPACING_FLOOR)
    return (g * _weights(C.REAR_PAIR_RANKS, gap)).sum(dim=1)


def desired_speed(v):
    return (v[:, list(FRONT_LEADS)] * _weights(C.FRONT_PAIR_RANKS, v)).sum(dim=1)


def _headways(v, gap, pairs):
    g = torch.clamp(gap[:, list(pairs)], min=C.SVO_SPACING_FLOOR)
    return g / torch.clamp(v[:, list(pairs)], min=C.SVO_SPEED_FLOOR)


def phi(variant, v, gap):
    with torch.no_grad():
        B = v.shape[0]
        fixed = {'V1': 0.0, 'V2': math.pi / 4.0, 'V3': math.pi / 2.0}
        if variant in fixed:
            return torch.full((B,), fixed[variant], dtype=v.dtype, device=v.device)
        if variant == 'V4':
            f, r = front_spacing(gap), rear_spacing(gap)
        elif variant == 'V5':
            f = (_headways(v, gap, FRONT_PAIRS) * _weights(C.FRONT_PAIR_RANKS, v)).sum(dim=1)
            r = (_headways(v, gap, REAR_PAIRS) * _weights(C.REAR_PAIR_RANKS, v)).sum(dim=1)
        else:
            raise ValueError('variant ' + str(variant) + ' has no utility term')
        den = f + r
        neutral = torch.full_like(den, C.PHI_NEUTRAL)
        return torch.where(den < C.SVO_SPACING_FLOOR, neutral,
                           (math.pi / 2.0) * f / torch.clamp(den, min=C.SVO_SPACING_FLOOR)).detach()


def r_ego(v_ego, v_des, s_front):
    s_safe = v_ego * C.REWARD_HEADWAY_S
    s_norm = torch.clamp(v_ego, min=C.SVO_SPEED_FLOOR) * C.REWARD_HEADWAY_S
    v_norm = torch.clamp(v_des, min=C.SVO_SPEED_FLOOR)
    return -((v_ego - v_des) / v_norm) ** 2 - (torch.relu(s_safe - s_front) / s_norm) ** 2


def r_other_terms(v_now, v_prev):
    n = max(len(REAR_PAIRS), len(FRONT_LEADS))
    rear = (v_now[:, list(REAR_PAIRS)] - v_prev[:, list(REAR_PAIRS)]).sum(dim=1) / n
    front = torch.relu(v_now[:, EGO:EGO + 1] - v_now[:, list(FRONT_LEADS)]).sum(dim=1) / n
    ref = torch.clamp(v_now[:, list(FRONT_LEADS) + list(REAR_PAIRS)].mean(dim=1), min=C.SVO_SPEED_FLOOR)
    return rear, front, ref


def r_other(v_now, v_prev):
    rear, front, ref = r_other_terms(v_now, v_prev)
    return (rear - front) / ref


def utility(phi_t, re, ro):
    return torch.cos(phi_t) * re + torch.sin(phi_t) * ro


def utility_loss(u):
    raw = -u
    clipped = (raw > C.UTILITY_CLIP) | (raw < -C.UTILITY_CLIP)
    return torch.clamp(raw, -C.UTILITY_CLIP, C.UTILITY_CLIP), clipped
