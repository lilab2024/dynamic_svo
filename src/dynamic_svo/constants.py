# Pre-registered constants (docs/analysis_plan.md, revision 4).
# Decision (D) and fact (F) numbers refer to the private project notes.

RING_LENGTH_M = 260.0  # F014: track circumference at the vehicle center line
RAW_HZ = 30  # F012
SIM_DT_S = 0.1  # D029
DECIMATION = 3  # 30 Hz to 10 Hz

DEV_SET = ('A', 'C', 'E', 'G')  # D016
TEST_SET = ('B', 'D', 'H')  # D016, locked until the frozen test run
UNUSED = ('F',)  # D016

INSTRUCTION = {'A': 'I', 'B': 'I', 'C': 'I', 'D': 'I', 'E': 'I', 'F': 'II', 'G': 'II', 'H': 'II'}  # F014

# D019: half-open usable intervals [start, end) in seconds
USABLE_INTERVAL_S = {
    'A': (30.0, 406.0),
    'C': (30.0, 378.0),
    'E': (30.0, 323.0),
    'G': (30.0, 312.0),
    'B': (30.0, 432.0),
    'D': (30.0, 470.0),
    'H': (30.0, 191.0),
}

# F011: md5 of the raw files expX.csv
DATA_MD5 = {
    'A': 'aecb467e4eb7a9594ff71c0110d1b883',
    'B': 'e1ead0e0226ddae248088116100a44fa',
    'C': '44248b8762c20ef0c63519b61be35766',
    'D': 'ee619b24fe76102c36411f4852b34444',
    'E': '87184d0bd70e78d1fdfe2d8135d19397',
    'F': 'd8c8482f1cd133d809b6244d6cc1ee13',
    'G': '006b4c6438a10b6fe32919d446d472a6',
    'H': 'f7e9116f6eac79799e7078063d37b654',
}

WINDOW_LENGTH_S = 60.0  # D020
WINDOW_STRIDE_S = 30.0  # D020
N_LEADERS_DEFAULT = 3  # D020
N_FOLLOWERS_DEFAULT = 5  # D020

# Safety layer (D028, D033; analysis_plan.md section 5)
A_MIN = -4.5  # m/s2, actuator lower limit of every ego controller
A_MAX = 3.0  # m/s2, actuator upper limit
B_EGO = 4.5  # m/s2, assumed ego braking capability
B_LEAD = 4.5  # m/s2, assumed worst-case leader deceleration
S0_SAFE = 2.0  # m
TAU_SAFE = 0.1  # s, one step
GAMMA_CBF = 0.2

# Simulated human drivers (D018, D021, D033, D041)
IDM_DELTA = 4.0
IDM_BOUNDS = {'v0': (8.0, 25.0), 'T': (0.3, 3.0), 's0': (0.5, 5.0), 'a': (0.3, 4.0), 'b': (0.5, 5.0)}
HUMAN_A_MIN = -9.0  # m/s2, physical emergency braking limit for simulated humans (D041)

# IDM calibration (D021, D033, D046, D049)
CAL_SEGMENT_S = 60.0  # non-overlapping segments from the start of each usable interval; remainder dropped
CAL_SEED = 20261127
CAL_SEED_DIAGNOSTIC = 20261128  # second seed, diagnostic only (D049)
CAL_MAXITER = 1000  # scipy differential_evolution defaults, vectorised population
CAL_POPSIZE = 15
CAL_TOL = 0.0001  # revision 6 (D049); was 0.01

# SVO utility (analysis_plan.md section 3.2; D052 to D055)
VARIANTS = ('V0', 'V1', 'V2', 'V3', 'V4', 'V5')  # D023
FRONT_PAIR_RANKS = (1, 2, 3)  # ego-L1, L1-L2, L2-L3 (D052)
REAR_PAIR_RANKS = (1, 2)  # ego-F1, F1-F2 (D052); weights 1/rank normalised (D053)
SVO_SPEED_FLOOR = 1.0  # m/s, floor of every speed used as a denominator (D054)
SVO_SPACING_FLOOR = 0.1  # m, floor of spacings in the phi ratio (D054)
UTILITY_CLIP = 25.0  # clip of the per-step loss -u (D054)
REWARD_HEADWAY_S = 1.5  # s, desired time headway in the ego reward (original manuscript)
PHI_NEUTRAL = 0.7853981633974483  # pi/4 when the phi denominator falls below the spacing floor
ROLLOUT_STEPS = 50  # D030: 5 s at 0.1 s

# Controller inputs and training (analysis_plan.md sections 3.7 and 3.8; D057 to D061)
HISTORY_STEPS = 30  # 3 s at 0.1 s (D057)
SAMPLE_STRIDE_STEPS = 10  # one training start per second (D058)
TRAIN_FOLLOWERS = 2  # followers simulated in training rollouts; F3 to F5 cannot affect the utility (D058)
TRAIN_STEPS = 5000  # optimiser steps per run (D059)
TRAIN_BATCH = 32  # samples per step (D059)
FEATURE_SCALE = {'speed': 10.0, 'gap': 20.0, 'accel': 3.0}  # fixed input scaling (D060)
N_FEATURES = 12  # 6 speeds, 5 gaps, previous ego acceleration
LLM_REFRESH_STEPS = 10  # Qwen backbones read the scene every 1 s in training and evaluation (D061)
# Original defaults (new_phi_constants.py): learning rate, utility weight, gradient clip, imitation weight 1.0
TRAIN_DEFAULTS = {
    'lstm': {'lr': 5.0e-4, 'utility_weight': 0.10, 'grad_clip': 1.0},
    'tcn': {'lr': 6.0e-4, 'utility_weight': 0.20, 'grad_clip': 0.5},
    'mamba': {'lr': 3.0e-4, 'utility_weight': 0.30, 'grad_clip': 0.5},
    'transformer': {'lr': 4.0e-4, 'utility_weight': 0.10, 'grad_clip': 0.5},
    'transformer_attnres': {'lr': 4.0e-4, 'utility_weight': 0.10, 'grad_clip': 0.5},
    'diffusion': {'lr': 3.0e-4, 'utility_weight': 0.15, 'grad_clip': 0.5},
    'qwen': {'lr': 1.5e-4, 'utility_weight': 0.10, 'grad_clip': 0.5},
    'vadv2': {'lr': 4.0e-4, 'utility_weight': 0.15, 'grad_clip': 0.5},  # lr and clip from transformer (D065)
    'sandra_qwen': {'lr': 1.5e-4, 'utility_weight': 0.10, 'grad_clip': 0.5},  # lr and clip from qwen (D065)
}

# Calibrated IDM parameters used by simulations (D050, F034)
IDM_PARAMS_RUN = 'calibrate_aa838f46_s20261127'
IDM_PARAMS_RUN_DIAGNOSTIC = 'calibrate_aa838f46_s20261128'
IDM_PARAMS_MD5 = {
    'calibrate_aa838f46_s20261127': 'af4672e5a261befea35b5e58a3a36f35',
    'calibrate_aa838f46_s20261128': 'b9d2d2dba273ecd0b8c3a5ab93092095',
}

# Diffusion and VADv2 (D066, D067)
DIFFUSION_STEPS = 20  # DDPM noise schedule for the auxiliary denoising loss; inference uses the prior head only
DIFFUSION_BETA = (1.0e-4, 0.02)  # linear schedule
VADV2_VOCAB = 32  # quantiles of the development imitation targets at levels (i + 0.5) / 32
AUX_LOSS_WEIGHT = 1.0  # weight of the denoising loss (Diffusion) and of the vocabulary cross-entropy (VADv2)

# Qwen backbone (D027, D033, D069, F039); folder under the user home, outside Drive and the repository
QWEN_REPO = 'Qwen/Qwen2.5-0.5B-Instruct'
QWEN_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
QWEN_DIR_PARTS = ('models', 'Qwen2.5-0.5B-Instruct', '7ae557604adf67be50417f59c2c2f167def9a775')
QWEN_FILES_MD5 = {
    'config.json': 'a62ac05c757ee79795b920ce02a7fd04',
    'model.safetensors': '26d4db719571b321952bf4920e319dcc',
    'LICENSE': '0b19e609b901d29b7a3b908e80e81314',
}
QWEN_HIDDEN = 896
QWEN_LAYERS = 24
SANDRA_DECISIONS = (-3.0, -1.0, 0.0, 1.0, 2.0)  # hard brake, brake, keep, accelerate, hard accelerate in m/s2 (D070)

# Timing trial and budget rule (D026, D071 to D073; analysis_plan.md section 8.1)
TIMING_STEPS = 50  # steps per timing run; only time and memory are recorded
PARALLEL_CANDIDATES = (1, 2, 4, 6, 8)  # concurrent jobs on the one GPU
GPU_MEM_CAP_MB = 20480  # total reserved memory allowed for concurrent jobs
BUDGET_HOURS_5_SEEDS = 72.0  # projected GPU wall-clock hours at or below which 5 seeds are used
WALL_CAP_HOURS = 336.0  # 14 days: ceiling for 3 seeds; above it the training steps are reduced uniformly
STEP_ROUND = 500
MIN_TRAIN_STEPS = 2000
LLM_ARCHS = ('qwen', 'sandra_qwen')

# Architectures in the formal study (D075; D022 revised after the timing trial F043, before any evaluation)
LEARNED_ARCHS = ('lstm', 'tcn', 'transformer', 'diffusion', 'vadv2', 'qwen', 'sandra_qwen')
DROPPED_ARCHS = ('mamba', 'transformer_attnres')  # code kept, not trained in the study

# Evaluation (analysis_plan.md sections 3.1, 4.4, 6; D034, D035, D081, D082)
WARMUP_STEPS = 30  # first 3 s of every window: ego follows its recording, then the controller takes over (D081)
AVG_WINDOW_STEPS = 380  # 38 s averaging window of the Stern controllers, data inside the usable interval only (D082)
ACC_K1 = 0.23  # 1/s2 (Milanes and Shladover 2014)
ACC_K2 = 0.07  # 1/s
ACC_T = 1.5  # s
ACC_S0 = 2.0  # m
FS_DX0 = (4.5, 5.25, 6.0)  # m (Stern et al. 2018)
FS_D = (1.5, 1.0, 0.5)  # m/s2
PI_GL = 7.0  # m
PI_GU = 30.0  # m
PI_VCATCH = 1.0  # m/s
PI_GAMMA = 2.0  # m
PI_HEADWAY = 2.0  # s, safety distance max(2 s x dv, 4 m)
PI_DXS_MIN = 4.0  # m
LOWLEVEL_TAU_ACC = 0.73  # s, rise time 1.6 s / 2.2
LOWLEVEL_TAU_BRAKE = 0.36  # s, rise time 0.8 s / 2.2
LOWLEVEL_BRAKE_THRESHOLD = 0.25  # m/s

