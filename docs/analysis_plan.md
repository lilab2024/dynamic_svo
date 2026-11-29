# Analysis plan (pre-registration) - dynamic_svo

Status: all sections are fixed except the items marked as open (revision 15). Every other section is filled in during stage 3 and committed before any result it governs is computed. Every revision is a separate commit that states which results had been seen before the revision. Decision numbers refer to _private/notes/decisions.md.

## 1. Research questions and hypotheses

All hypotheses are tested on the locked test set (section 2.2) with the primary endpoint FAR (section 6.1), paired by scenario (D037).

H1 (primary). For each learned architecture, V4 (dynamic phi, spacing-ratio rule) has a lower FAR than the all-human baseline.

H2. For each learned architecture, V4 has a lower FAR than each of the independently trained V0, V1, V2 and V3.

H3 (two-sided). For each learned architecture, V5 (dynamic phi, time-headway-ratio rule) differs in FAR from each of V0 to V3 and from V4.

H4 (descriptive). The number of the seven architectures for which H2 is supported.

H5 (two-sided, descriptive). Differences in FAR between V4 of each learned architecture and each of the four classical controllers, with confidence intervals and no direction stated in advance.

Safety and efficiency (sections 6.4 and 6.5) are reported for every controller; statements such as no safety cost or an efficiency loss of a given size are made only where the confidence intervals support them.

## 2. Data, development set and locked test set

2.1 Source (D014). Only the raw files expA.csv to expH.csv of the Arizona ring experiments (Wu et al., TR-C 2019; data doi 10.15695/vudata.cee.2). Every run verifies the md5 of each file used against the values recorded in F011 and stops on a mismatch.

2.2 Split (D016). Development set: experiments A, C, E, G. Locked test set: experiments B, D, H. Experiment F is not used (only about 59 s before the intervention of vehicle 20). Both sets contain instruction I and instruction II runs and 19 to 22 vehicles. No analysis reads B, D or H before the frozen test run of stage 6; this includes calibration, tuning, model selection and plotting.

2.3 Usable time (D019). For every experiment the first 30 s (start from rest) and the last 10 s (stop) are excluded. G is further cut at 312 s and H at 191 s, where the driver of vehicle 20 was instructed to change speed. Usable intervals: A [30, 406) s; C [30, 378) s; E [30, 323) s; G [30, 312) s; B [30, 432) s; D [30, 470) s; H [30, 191) s.

2.4 Geometry. The ring is 260 m at the vehicle center line (F014). The recorded cam_leader_gap equals cam_distance(leader) - cam_distance(self) - length(leader) without wrapping (F013); for the one vehicle per experiment whose gap is negative, 260 m is added. Positions on the ring are cam_distance modulo 260 m.

2.5 Signals. Camera signals (cam_distance, cam_velocity, cam_acceleration, gaps) are used. OBD signals are not used for control or calibration.

## 3. Controllers and matched variants

3.1 Controllers (D022). Learned controllers: LSTM, TCN, Transformer, Diffusion, VADv2, Qwen, SanDRA-Qwen. Mamba and TransformerAttnRes of the original manuscript are not trained (D075): TransformerAttnRes differs from Transformer only in the depth-wise residual connections, and Mamba runs about 7 times slower than the other small networks in the available plain PyTorch implementation because the official kernels are not available on Windows (F043); this was decided from timing and structure only, before any evaluation. Classical controllers: the calibrated IDM of the ego driver (all-human baseline, section 4.4), a constant time-gap ACC, and FollowerStopper (Stern et al. 2018). Classical parameters (D034). ACC: a = k1 (s - s0 - T v) + k2 (v_l - v) with k1 = 0.23 s^-2 and k2 = 0.07 s^-1 (Milanes and Shladover 2014), T = 1.5 s, s0 = 2.0 m. FollowerStopper (Stern et al. 2018): boundaries dx_k = dx0_k + (dv_-)^2 / (2 d_k) with dx0 = 4.5, 5.25, 6.0 m and d = 1.5, 1.0, 0.5 m/s2; the desired speed U is the mean speed of the immediate leader over the previous 38 s (D035). PI with saturation (Stern et al. 2018): U is the mean ego speed over the previous 38 s, g_l = 7 m, g_u = 30 m, v_catch = 1 m/s, gamma = 2 m, safety distance max(2 s times dv, 4 m). Both Stern controllers output a commanded speed that is turned into an acceleration by first-order tracking with time constant 0.73 s, or 0.36 s when the commanded speed is at least 0.25 m/s below the current speed; the constants are the reported rise times (1.6 s and 0.8 s) divided by 2.2. Every classical ego controller passes through the safety layer of section 5.

3.2 Variants (D023). Every learned architecture is trained separately for each variant: V0 imitation only (no utility term); V1 fixed phi = 0; V2 fixed phi = pi/4; V3 fixed phi = pi/2; V4 dynamic phi = (pi/2) s_front / (s_front + s_rear) from weighted spacings (original rule); V5 dynamic phi = (pi/2) h_front / (h_front + h_rear) with time headways h = spacing / speed (alternative rule, answers R2.1). Neighbour sets and weights (D052, D053): front pairs ego-L1, L1-L2, L2-L3 and rear pairs ego-F1, F1-F2, weighted by 1/rank (1, 1/2, 1/3 and 1, 1/2) and normalised; the desired speed is the same weighting of the speeds of L1, L2, L3. Rewards (original manuscript section III): R_ego = -((v - v_des) / max(v_des, 1))^2 - (max(0, 1.5 v - s_front) / (1.5 max(v, 1)))^2; R_other = (sum over F1, F2 of the speed change in one step - sum over L1, L2, L3 of max(0, v - v_lead)) / 3, divided by max(mean speed of L1, L2, L3, F1, F2, 1). Safeguards (D054): every speed used as a denominator is floored at 1.0 m/s, every spacing in the phi ratio at 0.1 m, phi = pi/4 if the ratio denominator falls below 0.1 m, the per-step loss -u is clipped to [-25, 25] and the share of clipped steps is reported. phi is computed from the state and treated as a given weight: no gradient flows through phi (D055).

3.3 Unified training interface (D025). Every learned architecture outputs a continuous ego acceleration through a differentiable head. All variants of all architectures use the same objective: lambda_imit times the imitation loss plus lambda_u times the negative mean utility accumulated over the multi-step rollout (section 3.4); V0 uses lambda_u = 0. Architecture-specific auxiliary losses are kept but are identical across V0 to V5 within an architecture. Diffusion applies the utility to the acceleration of its prior head; VADv2 applies it to the probability-weighted mean acceleration over its vocabulary; Qwen and SanDRA-Qwen keep the language-model backbone frozen and train only the output head, and their text decisions do not drive the vehicle. The same safety layer (section 5) is used for every controller in training and evaluation. Within an architecture all variants get the same number of optimiser steps and the same hyperparameters.

3.4 Rollout (D024). Training uses a multi-step differentiable rollout in PyTorch: replayed leaders, the ego under the controller and IDM followers are stepped forward together so that the follower response to the ego action contributes a gradient. The rollout horizon is 5 s, i.e. 50 steps of 0.1 s (D030). Rewards are evaluated on the state after each step; the utility loss is the mean of the clipped per-step losses over the rollout. A diagnostic reports the gradient norm of the follower-related reward term (answers R2.3); with a one-step rollout this gradient is exactly zero, with the 50-step rollout it is not (D056).

3.5 Language-model backbone (D027). Qwen and SanDRA-Qwen use one small instruction-tuned Qwen model of about 0.5 billion parameters, downloaded once and pinned by repository id and commit; the repository id is Qwen/Qwen2.5-0.5B-Instruct (D033); pinned at commit 7ae557604adf67be50417f59c2c2f167def9a775 (licence apache-2.0); only config.json, model.safetensors and LICENSE are downloaded, to a local folder outside Drive and outside the repository, and verified by size and sha256 against the hub and by md5 (F039, D069). The backbone reads the scene every 10 steps (1 s) and its output is held in between, while the output head acts every step; the same rule holds in training and evaluation (D061).

3.6 Hyperparameters and checkpoints (D036). Hyperparameters are the defaults of the original code (for example Qwen learning rate 1.5e-4, utility weight 0.10, gradient clip 0.5); there is no tuning. Each architecture is trained for a fixed number of optimiser steps and the last checkpoint is used. Settings without an original default are fixed once by a small pilot on development data, recorded, and kept identical across V0 to V5. VADv2 and SanDRA-Qwen have no original learning rate and gradient clip; they take those of Transformer (their encoder) and Qwen (their backbone), 4e-4 and 0.5 and 1.5e-4 and 0.5 (D065).

3.7 Inputs and architectures (D057, D060). Input per step: speeds of L3, L2, L1, ego, F1, F2, the gaps L2-L3, L1-L2, ego-L1, F1-ego, F2-F1 and the previous ego acceleration (speed difference over one step), scaled by the fixed constants 10 m/s, 20 m and 3 m/s2 (no statistics of the data are used). History: the last 30 steps (3 s). Sizes: LSTM 2 layers of 64; TCN 4 blocks of 64 channels with dilations 1, 2, 4, 8; Mamba pure PyTorch, 2 layers of width 64; Transformer 2 layers, width 64, 4 heads; TransformerAttnRes as Transformer with depth-wise attention residuals; Diffusion with the Transformer encoder, a prior head whose output is the action in training and evaluation (as infer_mode prior_only of the original code) and a denoiser trained with a 20-step DDPM noise-prediction loss of weight 1.0 as an auxiliary loss (D067); VADv2 with the Transformer encoder and a vocabulary of 32 accelerations at the quantile levels (i + 0.5) / 32 of the development imitation targets, using the probability-weighted mean acceleration in training and inference and an auxiliary cross-entropy of weight 1.0 towards the vocabulary entry nearest to the target (D066); Qwen with a trainable projection of the history to 30 input vectors, the frozen backbone and a trainable head; SanDRA-Qwen as Qwen with a head over 5 decisions (hard brake, brake, keep, accelerate, hard accelerate) with fixed accelerations -3, -1, 0, 1 and 2 m/s2, the action being the probability-weighted mean, and an auxiliary cross-entropy of weight 1.0 towards the decision nearest to the target (D070). For both Qwen branches the head reads the held scene vector and the latest input step; the backbone runs in 32-bit precision and only the trainable parts are saved with a run.

3.8 Training samples and loop (D058, D059). Samples: development experiments only; every vehicle with three distinct leaders and two distinct followers takes the ego role; one start per second inside the usable interval with 3 s of recorded history before and 5 s of recorded leaders after it. Imitation target: recorded ego speed difference over the next step divided by 0.1 s. Training rollouts simulate two followers, which is exactly equivalent for the utility because the third to fifth followers cannot influence the first two; evaluation simulates five. Each run: Adam, 5000 optimiser steps of 32 samples, the last checkpoint is used.

## 4. Simulation environment and surrounding-vehicle model

4.1 Scenario (D017, D020). A scenario is a 60 s window of one experiment inside its usable interval, with one recorded vehicle chosen as the ego position. The 3 vehicles directly ahead of the ego in the leader chain are replayed from the recorded data; the ego is driven by the controller under test; the 5 vehicles directly behind the ego are simulated. Simulated vehicles start from their recorded state at the window start. Windows start every 30 s and must lie fully inside the usable interval; every vehicle takes the ego position in turn.

4.2 Sensitivity (D020). Number of replayed leaders in {1, 3}; number of simulated followers in {2, 5, 10}. The default is 3 leaders and 5 followers.

4.3 Surrounding-vehicle model (D018, D021). Simulated human vehicles follow the Intelligent Driver Model with one parameter set per driver and instruction type (I or II). Each vehicle number has one driver in all experiments (F014). Parameters are calibrated on the usable development data only, by minimising the root mean square spacing error of a single-vehicle simulation driven by the recorded leader trajectory. Driver 07 has no instruction II development data (G has no vehicle 07) and uses its instruction I parameters for instruction II. Calibration (D033): IDM exponent fixed at 4; bounds v0 in [8, 25] m/s, T in [0.3, 3.0] s, s0 in [0.5, 5.0] m, a in [0.3, 4.0] m/s2, b in [0.5, 5.0] m/s2; optimiser scipy differential evolution with a fixed seed; the usable development data are cut into 60 s segments and every segment starts from the recorded state. Convergence tolerance 0.0001 with at most 1000 generations (revision 6, D049). The parameters used in all simulations come from seed 20261127; a second calibration with seed 20261128 is a diagnostic only and is reported, never used. Runs: calibrate_aa838f46_s20261127 (parameters used) and calibrate_aa838f46_s20261128 (diagnostic) (D050).

4.4 Baselines (D017). All-human baseline: the ego position is driven by its own calibrated IDM under the identical scenario, leaders and followers (answers R2.5). The recorded trajectory is reported as a reference, not as the main baseline.

4.5 Integration (D029). All simulations and rollouts use a step of 0.1 s; recorded data are taken at every third frame (30 Hz to 10 Hz). State update (D040): ballistic, x(k+1) = x + v dt + a dt^2 / 2 and v(k+1) = v + a dt; when the speed would become negative within the step, the vehicle stops inside the step (displacement v^2 / (2 |a|), speed 0) (Treiber and Kanagaraj 2015). Replayed leaders take their recorded positions and speeds; all simulated vehicles are updated simultaneously from the state at step k.

4.6 Simulated human accelerations (D041). IDM output is clipped to [-9.0, a] m/s2; -9.0 m/s2 represents emergency braking on dry asphalt and a is the IDM maximum acceleration. A non-positive gap gives -9.0 m/s2.

4.7 Collisions (D042). A collision is a non-positive gap between any two consecutive vehicles of which at least the follower is simulated. The scenario stops at the first collision and is marked; metrics are computed up to that step and flagged; any collision fails the safety gate of section 7.2 for the controller concerned.

4.8 Human-model sensitivity (D050). The primary comparisons (FAR of every variant against the all-human baseline, and V4 and V5 against V0 to V3) are evaluated a second time with the simulated humans and the all-human baseline using the diagnostic-seed parameter set, on the development set and at the frozen test run. This is a robustness check only; the decision rules of section 7 use the main parameter set.

## 5. Safety layer and its assumptions

5.1 Constraint (D028). The safety layer acts on the bumper-to-bumper gap s between the ego and its immediate leader, not on any weighted spacing. With ego speed v and leader speed v_l the braking-distance safe gap is d = s0 + v tau + v^2 / (2 b_e) - v_l^2 / (2 b_l), and the barrier is h = s - d. If the ego can brake at least as hard as the leader and h stays non-negative, the ego can stop behind a leader that brakes at its maximum deceleration.

5.2 Enforcement. A discrete-time control barrier condition h(k+1) >= (1 - gamma) h(k) is imposed with the leader assumed to brake at b_l during the step; it yields an upper bound on the ego acceleration. The commanded acceleration is clipped to this bound and to the actuator limits. If the bound lies below the lower actuator limit, the lower limit is applied and the step is counted as infeasible.

5.3 Constants (D033). Actuator limits [-4.5, 3.0] m/s2; b_e = b_l = 4.5 m/s2; s0 = 2.0 m; tau = 0.1 s (one step); gamma = 0.2.

5.4 Scope and proof. The same layer is applied to every ego controller (learned and classical) in training and evaluation; the all-human baseline ego is not shielded. The bound is computed in closed form for the ballistic update of section 4.5, with a separate branch when the ego stops within the step. The exact discrete-time form and its proof, with the assumptions (initial safety h(0) >= 0, leader deceleration at most b_l, achievable ego deceleration, step size, feasibility), are derived and unit-tested before any controller run; any correction is a new revision of this plan.

5.5 Reporting. Interventions (steps where the bound is active), infeasible steps, collisions, and the minimum gap and number of steps with h < 0 for every vehicle pair.

## 6. Metrics and their definitions

6.1 Primary endpoint (D031). Finite-horizon amplification ratio FAR = standard deviation of the speed of the last simulated follower divided by the standard deviation of the speed of the immediate replayed leader of the ego, computed over the whole 60 s window, compared with the all-human baseline in the same scenario (paired difference). FAR below 1 means attenuation over the window only; it is not called string stability.

6.2 Pairwise propagation. The same ratio for every consecutive pair from the immediate leader to the last follower.

6.3 Stability. Speed standard deviation and spacing standard deviation of the simulated vehicles.

6.4 Safety. Minimum gap to the immediate leader, 5th percentile of time to collision over closing vehicle pairs, collisions, safety-layer interventions and infeasible steps (section 5.5).

6.5 Efficiency. Mean speed and flow of the simulated vehicles, reported as relative change against the all-human baseline in the same scenario.

## 7. Selection, tie-breaking and decision rules (fixed before results)

7.1 Support (D037). A hypothesis is supported when the 95 percent cluster-bootstrap confidence interval of the paired difference on the test set, Holm-adjusted within its family (section 8.2), excludes 0 in the stated direction.

7.2 Safety gate. Every controller and variant is reported. Results enter performance statements only if there is no collision between any vehicle pair in any test scenario. Infeasible safety-layer steps are always reported.

7.3 Seeds. For each scenario the metric is first averaged over the seeds of a variant; the bootstrap then resamples scenario clusters.

7.4 Failed runs. A training run that diverges (for example a NaN loss) is recorded as failed and is not replaced by a new seed; the variant is evaluated on its remaining seeds and the number of failures is reported. A run stopped by a technical fault (an exception, a lost process or a power cut, with no divergence) is restarted with the same seed under a new run id, at most three attempts in total; all attempts are reported (D078).

7.5 Frozen test run. The test set is run once, after all code and configuration have been committed.

## 8. Seeds, budgets and uncertainty reporting

8.1 Seed rule (D026). All learned architectures and variants use the same number of training seeds. Before the formal runs a timing trial (no metric output) projects the total GPU time of all formal training runs; if the projection is at most 72 GPU-hours, 5 seeds are used, otherwise 3. The projection and the resulting seed count are committed before the formal runs start. GPU time is the wall-clock time during which the one GPU runs the jobs; several jobs may share it (D071). Timing trial (D072): every architecture runs V4 and V0 for 50 steps alone, and LSTM and Qwen run V4 with 1, 2, 4, 6 and 8 concurrent jobs; only seconds per step and reserved GPU memory are recorded. For each group (Qwen-family and all others) the number of concurrent jobs is the candidate with the highest aggregate throughput whose total reserved memory is at most 20 GB, and the speed-up is its throughput relative to one job. Projection: sum over architectures of (seconds per step of V0 plus 5 times that of V4) times steps times seeds divided by the group speed-up. If the projection with 3 seeds exceeds 336 h (14 days), the number of training steps of every run is reduced uniformly to the largest multiple of 500 that fits, with at least 2000 steps; if even 2000 steps do not fit, the author decides before any formal run (D073). Result (F043, D076): small networks run 6 concurrent jobs with a speed-up of 3.70; Qwen-family jobs run one at a time (two jobs need 25.2 GB); projection 192.9 h with 5 seeds and 115.7 h with 3 seeds at 5000 steps; the formal study therefore uses 3 seeds (0, 1, 2) and 5000 steps.

8.2 Uncertainty (D032). All comparisons are paired by scenario. 95 percent confidence intervals come from a bootstrap that resamples clusters of (experiment, window). Comparison families: every variant against the all-human baseline; V4 and V5 against V0 to V3 with Holm correction. Variation across seeds is reported separately. The bootstrap uses 10000 resamples with seed 20261127. Holm families are formed within each architecture: 8 comparisons, V4 and V5 each against V0, V1, V2 and V3 (D038). Consistency across architectures is described by H4.

8.3 Execution (D078). The 126 formal training runs (7 architectures x 6 variants x seeds 0, 1, 2, 5000 steps) run from a git worktree checked out at one fixed commit outside Drive, so that later commits cannot change them. Small networks run first with up to 6 concurrent jobs, then the Qwen-family runs one at a time, each only when at least 15 GB of GPU memory is free. A run refused before it starts (dirty tree, wrong fingerprint) stops the whole schedule.

## 9. Mapping of reviewer comments to analyses

R1.1 lane influence: single-lane ring; discussed as a limitation. R1.2 platoon size and ego position: sections 4.1 and 4.2. R1.3 Figure 2: manuscript edit. R1.4 choice of scenario and data, environment details: sections 2 and 4. R1.5 limitations and R1.6 real-vehicle challenges: discussion section of the manuscript. R2.1 mapping justification and alternatives: section 3.2 (V5). R2.2 independently trained no-SVO, fixed-SVO and dynamic-SVO variants with matched budgets and seeds: sections 3.2, 3.3, 3.6 and 8. R2.3 follower-reward gradient: section 3.4. R2.4 safety derivation and pairwise reporting: section 5. R2.5 simulated all-human baseline, more trajectories, driver characteristics and uncertainty: sections 2.2, 4.1, 4.3, 4.4, 4.8 and 8.2. R2.6 string-stability wording, efficiency and safety margins: section 6. R2.7 implementation details and unified protocol: section 3.3 and an implementation table in the manuscript. R2.8 inconsistencies: section 6.1 and manuscript edits. R3.1 abstract, R3.2 framing of the experimental validation, R3.3 language: manuscript edits. Editor: methodological rationale (sections 2 to 5), reproducibility (public repository with lock file), discussion of results (manuscript).

## 10. Revision log

- Revision 1 (2026-11-27): sections 2 and 4 fixed (D016 to D021). Results seen before this revision: none; only read-only data structure checks (F011 to F014) and no controller, calibration or simulation output.
- Revision 2 (2026-11-27): section 3 and section 8.1 fixed (D022 to D027). Results seen before this revision: none.
- Revision 3 (2026-11-27): sections 3.4, 3.5, 4.3, 4.5, 5, 6 and 8.2 fixed (D028 to D033). Results seen before this revision: none.
- Revision 4 (2026-11-27): sections 1, 3.1 (classical parameters), 3.6, 7, 8.2 and 9 fixed (D034 to D038). Results seen before this revision: none.
- Revision 5 (2026-11-27): sections 4.5 (state update), 4.6, 4.7 and 5.4 fixed (D040 to D042). Results seen before this revision: none; F020 is a data integrity check and F021 a sandbox feasibility check of the safety layer, neither involves a controller or a metric.
- Revision 6 (2026-11-28): section 4.3 convergence tolerance lowered from 0.01 to 0.0001 and a second-seed diagnostic added (D049). Results seen before this revision: the IDM calibration run calibrate_d18e15ff with tolerance 0.01 (F027): 8 to 39 generations per driver, comfortable deceleration b at its lower bound for 11 of 22 instruction I drivers, gap RMSE medians 1.73 m (I) and 1.23 m (II). No controller, baseline or metric result has been computed. The run calibrate_d18e15ff is kept and not used.
- Revision 7 (2026-11-28): sections 4.3 (runs used) and 4.8 (human-model sensitivity) added, section 9 updated (D050). Results seen before this revision: the calibration runs of F027 and F029 only; no controller, baseline or metric result.
- Revision 8 (2026-11-28): sections 3.2 (neighbour sets, weights, rewards, safeguards, detached phi) and 3.4 fixed (D052 to D056). Results seen before this revision: the calibration runs of F027 and F029 only; no controller, baseline or metric result.
- Revision 9 (2026-11-28): sections 3.5 (backbone refresh), 3.7 and 3.8 fixed (D057 to D061). Results seen before this revision: the calibration runs of F027 and F029 only; no controller, baseline or metric result.
- Revision 10 (2026-11-28): sections 3.6 (defaults of VADv2 and SanDRA-Qwen) and 3.7 (Diffusion and VADv2) fixed (D065 to D067). Correction: revision 9 stated 5 refinement steps at inference for Diffusion, which does not match the original code (prior only). Results seen before this revision: the calibration runs of F027 and F029 and the timing pilot F036 (training loss and time only); no controller evaluation, baseline or metric result.
- Revision 11 (2026-11-28): section 3.5 backbone commit pinned (D069). Results seen before this revision: as for revision 10, plus the download check F039; no controller evaluation, baseline or metric result.
- Revision 12 (2026-11-28): section 3.7 SanDRA-Qwen decisions and auxiliary loss, Qwen head inputs fixed (D070). Results seen before this revision: as for revision 11; no controller evaluation, baseline or metric result.
- Revision 13 (2026-11-28): section 8.1 GPU time definition, timing trial and 14-day ceiling fixed (D071 to D073). Results seen before this revision: as for revision 12, including the single-job LSTM timing of F036 (about 1.1 s per step); no controller evaluation, baseline or metric result.
- Revision 14 (2026-11-28): sections 1 (H4), 3.1 (seven architectures) and 8.1 (seed count) fixed (D075, D076). Results seen before this revision: the timing trial F043 (seconds per step, reserved memory and training loss only); no controller evaluation, baseline or metric result.
- Revision 15 (2026-11-28): sections 7.4 (technical faults) and 8.3 (execution) fixed (D078). Results seen before this revision: as for revision 14; no controller evaluation, baseline or metric result.
