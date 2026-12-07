# dynamic_svo

Code of the study *DynSVODrive: State-Conditioned Social Adaptation for Human–Autonomous Vehicle Collaboration in Mixed Traffic*.

An automated vehicle (AV) in a platoon of human drivers computes its social value orientation (SVO) angle at every step from the locally observed ratio of front to rear spacing (variant V4) or time headway (V5). Seven learned controller architectures (LSTM, TCN, Transformer, Diffusion, VADv2, Qwen, SanDRA-Qwen) are each trained independently without a social term (V0), with fixed angles 0, π/4 and π/2 (V1–V3) and with the two state-conditioned rules, over three seeds. All controllers pass through a discrete-time control barrier function on the gap to the immediate leader, and they are compared with a simulated all-human platoon and three classical controllers (ACC, FollowerStopper, PI with saturation) in a calibrated closed-loop simulation of the Arizona ring-road experiments.

The hypotheses, metrics, decision rules and statistical analysis were fixed in advance in [`docs/analysis_plan.md`](docs/analysis_plan.md).

## Repository layout

| Path | Content |
|---|---|
| `src/dynamic_svo/` | data loading and checks, IDM calibration, SVO utility, differentiable rollout and evaluation simulator, safety layer, controllers, training, evaluation, metrics, statistics, summaries, tables and figures of the paper |
| `scripts/dynamic_svo_run.py` | command-line entry point for all tasks |
| `tests/` | unit tests (`pytest`) |
| `docs/analysis_plan.md` | pre-registered analysis plan |
| `requirements-lock.txt` | exact package versions used for the study (Python 3.11, PyTorch 2.7.1 with CUDA 12.6) |

## Installation

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .[test]
pytest
```

## Data

The study uses the raw camera trajectories `expA.csv` to `expH.csv` of the Arizona ring-road experiments (Wu et al., Transportation Research Part C, 2019; data DOI 10.15695/vudata.cee.2). Place the files in one folder and pass it as `--data-dir`. The md5 of every file used in the study is listed in `constants.DATA_MD5`. Experiments A, C, E and G form the development set and B, D and H the locked test set; experiment F is not used. The code refuses to read the test set unless `--split test --i-confirm-frozen-test-run` is given.

## Reproducing the study

All tasks write a run folder under `--results-root` with `provenance.json` (commit, settings, data md5), `run.log` and `finished.json`; a task refuses to run from a working tree with uncommitted changes and never overwrites a run folder. See `python scripts/dynamic_svo_run.py --help` for all options.

1. Calibrate the human-driver models (development set): `python scripts/dynamic_svo_run.py calibrate --data-dir DATA --results-root RESULTS --run-id calibrate_<id>_s20261127 --seed 20261127`; the second calibration of the sensitivity analysis uses seed 20261128.
2. Train all 126 runs (7 architectures × 6 variants × 3 seeds): `python scripts/dynamic_svo_run.py study --data-dir DATA --results-root RESULTS --study-id study_<commit>`. Single runs use the task `train` with `--arch`, `--variant` and `--seed`.
3. Evaluate on the development set: `python scripts/dynamic_svo_run.py evaluate --data-dir DATA --results-root RESULTS --run-id <id> --split dev --targets human_idm,acc,follower_stopper,pi_saturation,<training run ids> --idm-run <calibration run>`.
4. Summarise: `python scripts/dynamic_svo_run.py summarize --data-dir DATA --results-root RESULTS --run-id <id> --eval-runs <evaluation run ids>`.
5. The locked test set is evaluated once with `--split test --i-confirm-frozen-test-run`.
6. Tables and figures of the paper: `python -m dynamic_svo.paper_tables`, `paper_settings_tables`, `paper_supplement`, `paper_figures` and `paper_trajectory` (each with `--help`).

## Commits used in the paper

| Commit | Use |
|---|---|
| `d73c337c` | training of the 126 controllers |
| `baf05225` | development and sensitivity evaluations |
| `771e717e` | corrected summaries (only `summary.py` changed) and the single evaluation of the locked test set |
| later commits | generation of the tables and figures of the paper; no analysis code changed |

The Qwen controllers use the frozen model `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775`, which is not part of this repository.
