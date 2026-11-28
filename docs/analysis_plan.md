# Analysis plan (pre-registration) - dynamic_svo

Status: sections 2 and 4 are fixed; section 3 and part of section 8 are fixed (revision 2). Every other section is filled in during stage 3 and committed before any result it governs is computed. Every revision is a separate commit that states which results had been seen before the revision. Decision numbers refer to _private/notes/decisions.md.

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

3.4 Rollout (D024). Training uses a multi-step differentiable rollout in PyTorch: replayed leaders, the ego under the controller and IDM followers are stepped forward together so that the follower response to the ego action contributes a gradient. The rollout horizon and integration step are fixed in a later revision. A diagnostic reports the gradient norm of the follower-related reward term (answers R2.3).

3.5 Language-model backbone (D027). Qwen and SanDRA-Qwen use one small instruction-tuned Qwen model of about 0.5 billion parameters, downloaded once and pinned by repository id and commit; the exact id and commit are fixed in a later revision before any Qwen training.

## 4. Simulation environment and surrounding-vehicle model

4.1 Scenario (D017, D020). A scenario is a 60 s window of one experiment inside its usable interval, with one recorded vehicle chosen as the ego position. The 3 vehicles directly ahead of the ego in the leader chain are replayed from the recorded data; the ego is driven by the controller under test; the 5 vehicles directly behind the ego are simulated. Simulated vehicles start from their recorded state at the window start. Windows start every 30 s and must lie fully inside the usable interval; every vehicle takes the ego position in turn.

4.2 Sensitivity (D020). Number of replayed leaders in {1, 3}; number of simulated followers in {2, 5, 10}. The default is 3 leaders and 5 followers.

4.3 Surrounding-vehicle model (D018, D021). Simulated human vehicles follow the Intelligent Driver Model with one parameter set per driver and instruction type (I or II). Each vehicle number has one driver in all experiments (F014). Parameters are calibrated on the usable development data only, by minimising the root mean square spacing error of a single-vehicle simulation driven by the recorded leader trajectory. Driver 07 has no instruction II development data (G has no vehicle 07) and uses its instruction I parameters for instruction II. Parameter bounds, optimiser, calibration segment length and integration step are fixed in a later revision before any calibration is run.

4.4 Baselines (D017). All-human baseline: the ego position is driven by its own calibrated IDM under the identical scenario, leaders and followers (answers R2.5). The recorded trajectory is reported as a reference, not as the main baseline.

## 5. Safety layer and its assumptions

To be fixed in a later revision.

## 6. Metrics and their definitions

To be fixed in a later revision.

## 7. Selection, tie-breaking and decision rules (fixed before results)

To be fixed in a later revision.

## 8. Seeds, budgets and uncertainty reporting

8.1 Seed rule (D026). All learned architectures and variants use the same number of training seeds. Before the formal runs a timing trial (no metric output) projects the total GPU time of all formal training runs; if the projection is at most 72 GPU-hours, 5 seeds are used, otherwise 3. The projection and the resulting seed count are committed before the formal runs start.

8.2 Uncertainty reporting is fixed in a later revision.

## 9. Mapping of reviewer comments to analyses

To be fixed in a later revision.

## 10. Revision log

- Revision 1 (2026-11-27): sections 2 and 4 fixed (D016 to D021). Results seen before this revision: none; only read-only data structure checks (F011 to F014) and no controller, calibration or simulation output.
- Revision 2 (2026-11-27): section 3 and section 8.1 fixed (D022 to D027). Results seen before this revision: none.
