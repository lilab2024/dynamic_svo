# Analysis plan (pre-registration) - dynamic_svo

Status: sections 2 to 6 and 8 are fixed except the items marked as open (revision 3). Every other section is filled in during stage 3 and committed before any result it governs is computed. Every revision is a separate commit that states which results had been seen before the revision. Decision numbers refer to _private/notes/decisions.md.

## 1. Research questions and hypotheses

To be fixed in a later revision.

## 2. Data, development set and locked test set

2.1 Source (D014). Only the raw files expA.csv to expH.csv of the Arizona ring experiments (Wu et al., TR-C 2019; data doi 10.15695/vudata.cee.2). Every run verifies the md5 of each file used against the values recorded in F011 and stops on a mismatch.

2.2 Split (D016). Development set: experiments A, C, E, G. Locked test set: experiments B, D, H. Experiment F is not used (only about 59 s before the intervention of vehicle 20). Both sets contain instruction I and instruction II runs and 19 to 22 vehicles. No analysis reads B, D or H before the frozen test run of stage 6; this includes calibration, tuning, model selection and plotting.

2.3 Usable time (D019). For every experiment the first 30 s (start from rest) and the last 10 s (stop) are excluded. G is further cut at 312 s and H at 191 s, where the driver of vehicle 20 was instructed to change speed. Usable intervals: A [30, 406) s; C [30, 378) s; E [30, 323) s; G [30, 312) s; B [30, 432) s; D [30, 470) s; H [30, 191) s.

2.4 Geometry. The ring is 260 m at the vehicle center line (F014). The recorded cam_leader_gap equals cam_distance(leader) - cam_distance(self) - length(leader) without wrapping (F013); for the one vehicle per experiment whose gap is negative, 260 m is added. Positions on the ring are cam_distance modulo 260 m.

2.5 Signals. Camera signals (cam_distance, cam_velocity, cam_acceleration, gaps) are used. OBD signals are not used for control or calibration.

## 3. Controllers and matched variants

3.1 Controllers (D022). Learned controllers: LSTM, TCN, Mamba, Transformer, TransformerAttnRes, Diffusion, VADv2, Qwen, SanDRA-Qwen (the nine architectures of the original manuscript). Classical controllers: the calibrated IDM of the ego driver (all-human baseline, section 4.4), a constant time-gap ACC, and FollowerStopper (Stern et al. 2018). Parameters of the classical controllers are fixed in a later revision.

3.2 Variants (D023). Every learned architecture is trained separately for each variant: V0 imitation only (no utility term); V1 fixed phi = 0; V2 fixed phi = pi/4; V3 fixed phi = pi/2; V4 dynamic phi = (pi/2) s_front / (s_front + s_rear) from weighted spacings (original rule); V5 dynamic phi = (pi/2) h_front / (h_front + h_rear) with time headways h = spacing / speed (alternative rule, answers R2.1). Exact reward formulas, neighbour weights and numerical safeguards (speed floors, denominators) are fixed in a later revision.

3.3 Unified training interface (D025). Every learned architecture outputs a continuous ego acceleration through a differentiable head. All variants of all architectures use the same objective: lambda_imit times the imitation loss plus lambda_u times the negative mean utility accumulated over the multi-step rollout (section 3.4); V0 uses lambda_u = 0. Architecture-specific auxiliary losses are kept but are identical across V0 to V5 within an architecture. Diffusion applies the utility to the acceleration of its prior head; VADv2 applies it to the probability-weighted mean acceleration over its vocabulary; Qwen and SanDRA-Qwen keep the language-model backbone frozen and train only the output head, and their text decisions do not drive the vehicle. The same safety layer (section 5) is used for every controller in training and evaluation. Within an architecture all variants get the same number of optimiser steps and the same hyperparameters.

3.4 Rollout (D024). Training uses a multi-step differentiable rollout in PyTorch: replayed leaders, the ego under the controller and IDM followers are stepped forward together so that the follower response to the ego action contributes a gradient. The rollout horizon is 5 s, i.e. 50 steps of 0.1 s (D030). A diagnostic reports the gradient norm of the follower-related reward term (answers R2.3).

3.5 Language-model backbone (D027). Qwen and SanDRA-Qwen use one small instruction-tuned Qwen model of about 0.5 billion parameters, downloaded once and pinned by repository id and commit; the repository id is Qwen/Qwen2.5-0.5B-Instruct (D033); its commit is looked up read-only and fixed in a later revision before any Qwen training.

## 4. Simulation environment and surrounding-vehicle model

4.1 Scenario (D017, D020). A scenario is a 60 s window of one experiment inside its usable interval, with one recorded vehicle chosen as the ego position. The 3 vehicles directly ahead of the ego in the leader chain are replayed from the recorded data; the ego is driven by the controller under test; the 5 vehicles directly behind the ego are simulated. Simulated vehicles start from their recorded state at the window start. Windows start every 30 s and must lie fully inside the usable interval; every vehicle takes the ego position in turn.

4.2 Sensitivity (D020). Number of replayed leaders in {1, 3}; number of simulated followers in {2, 5, 10}. The default is 3 leaders and 5 followers.

4.3 Surrounding-vehicle model (D018, D021). Simulated human vehicles follow the Intelligent Driver Model with one parameter set per driver and instruction type (I or II). Each vehicle number has one driver in all experiments (F014). Parameters are calibrated on the usable development data only, by minimising the root mean square spacing error of a single-vehicle simulation driven by the recorded leader trajectory. Driver 07 has no instruction II development data (G has no vehicle 07) and uses its instruction I parameters for instruction II. Calibration (D033): IDM exponent fixed at 4; bounds v0 in [8, 25] m/s, T in [0.3, 3.0] s, s0 in [0.5, 5.0] m, a in [0.3, 4.0] m/s2, b in [0.5, 5.0] m/s2; optimiser scipy differential evolution with a fixed seed; the usable development data are cut into 60 s segments and every segment starts from the recorded state.

4.4 Baselines (D017). All-human baseline: the ego position is driven by its own calibrated IDM under the identical scenario, leaders and followers (answers R2.5). The recorded trajectory is reported as a reference, not as the main baseline.

4.5 Integration (D029). All simulations and rollouts use a step of 0.1 s; recorded data are taken at every third frame (30 Hz to 10 Hz). The state update scheme is fixed together with the simulator unit tests in a later revision.

## 5. Safety layer and its assumptions

5.1 Constraint (D028). The safety layer acts on the bumper-to-bumper gap s between the ego and its immediate leader, not on any weighted spacing. With ego speed v and leader speed v_l the braking-distance safe gap is d = s0 + v tau + v^2 / (2 b_e) - v_l^2 / (2 b_l), and the barrier is h = s - d. If the ego can brake at least as hard as the leader and h stays non-negative, the ego can stop behind a leader that brakes at its maximum deceleration.

5.2 Enforcement. A discrete-time control barrier condition h(k+1) >= (1 - gamma) h(k) is imposed with the leader assumed to brake at b_l during the step; it yields an upper bound on the ego acceleration. The commanded acceleration is clipped to this bound and to the actuator limits. If the bound lies below the lower actuator limit, the lower limit is applied and the step is counted as infeasible.

5.3 Constants (D033). Actuator limits [-4.5, 3.0] m/s2; b_e = b_l = 4.5 m/s2; s0 = 2.0 m; tau = 0.1 s (one step); gamma = 0.2.

5.4 Scope and proof. The same layer is applied to every ego controller (learned and classical) in training and evaluation; the all-human baseline ego is not shielded. The exact discrete-time form and its proof, with the assumptions (initial safety h(0) >= 0, leader deceleration at most b_l, achievable ego deceleration, step size, feasibility), are derived and unit-tested before any controller run; any correction is a new revision of this plan.

5.5 Reporting. Interventions (steps where the bound is active), infeasible steps, collisions, and the minimum gap and number of steps with h < 0 for every vehicle pair.

## 6. Metrics and their definitions

6.1 Primary endpoint (D031). Finite-horizon amplification ratio FAR = standard deviation of the speed of the last simulated follower divided by the standard deviation of the speed of the immediate replayed leader of the ego, computed over the whole 60 s window, compared with the all-human baseline in the same scenario (paired difference). FAR below 1 means attenuation over the window only; it is not called string stability.

6.2 Pairwise propagation. The same ratio for every consecutive pair from the immediate leader to the last follower.

6.3 Stability. Speed standard deviation and spacing standard deviation of the simulated vehicles.

6.4 Safety. Minimum gap to the immediate leader, 5th percentile of time to collision over closing vehicle pairs, collisions, safety-layer interventions and infeasible steps (section 5.5).

6.5 Efficiency. Mean speed and flow of the simulated vehicles, reported as relative change against the all-human baseline in the same scenario.

## 7. Selection, tie-breaking and decision rules (fixed before results)

To be fixed in a later revision.

## 8. Seeds, budgets and uncertainty reporting

8.1 Seed rule (D026). All learned architectures and variants use the same number of training seeds. Before the formal runs a timing trial (no metric output) projects the total GPU time of all formal training runs; if the projection is at most 72 GPU-hours, 5 seeds are used, otherwise 3. The projection and the resulting seed count are committed before the formal runs start.

8.2 Uncertainty (D032). All comparisons are paired by scenario. 95 percent confidence intervals come from a bootstrap that resamples clusters of (experiment, window). Comparison families: every variant against the all-human baseline; V4 and V5 against V0 to V3 with Holm correction. Variation across seeds is reported separately. Resample count and bootstrap seed are fixed in a later revision.

## 9. Mapping of reviewer comments to analyses

To be fixed in a later revision.

## 10. Revision log

- Revision 1 (2026-11-27): sections 2 and 4 fixed (D016 to D021). Results seen before this revision: none; only read-only data structure checks (F011 to F014) and no controller, calibration or simulation output.
- Revision 2 (2026-11-27): section 3 and section 8.1 fixed (D022 to D027). Results seen before this revision: none.
- Revision 3 (2026-11-27): sections 3.4, 3.5, 4.3, 4.5, 5, 6 and 8.2 fixed (D028 to D033). Results seen before this revision: none.
