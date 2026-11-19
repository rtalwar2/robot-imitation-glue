# Report: force-conditioned wiping, sim pilot

> Template. The worker replaces every `{{…}}`. Leave nothing out: write `not run` or `n/a`, with the reason.
> Every number names its source file (`otter:path`) and the commit of `~/robot-imitation-glue-plugs`.
> Plan: [[wipe-force-conditioning-pilot]]. List any deviation from the plan in §8.

- **Date range:** 2026-11-17 – 2026-11-18
- **Code:** `otter:~/robot-imitation-glue-plugs/wipe_force_sim/` @ df60475 (Gate A: 90a175a)
- **Answers in one line each:**
  - Q1 (follows the command?): **partly.** The order is right for all 4 models: Spearman ρ = 1.00 of mean load vs command over the 6 setpoints, slope 0.82 (control) and 0.93 (instrumented) with perfect F/T. But the size is not: the tracking error is 1.3–3.1 N against the expert's p90 of 0.39–1.02 N. With perfect F/T 23 and 29 of 240 rollouts succeed, and 0 with imperfect F/T, where the load also sits above a 3–5 N command (4.8–5.9 N) (`results/analysis/summary.json`).
  - Q2 (instrumented better or more F/T-driven?): **more F/T-driven with perfect F/T, not clearly better.** F/T swap 14.0× vs 7.4× the run-to-run spread, command swap 20.4× vs 11.1×, force reflex +0.57 vs +0.33 mm/N. Success 29 vs 23 / 240 (discordant 19 vs 13, McNemar p = 0.38). The tracking error is lower only at 3 N (−0.21 N [−0.40, −0.03]); the other setpoints' CIs include 0. With imperfect F/T both arms barely use F/T (2.5× / 1.2×). There the instrumented arm is worse at 9 N (+0.91 N [+0.29, +1.53]) and 16 N (+1.68 N [+0.62, +2.77]), and its load prediction reads 1.1–2.4 N low at 3–11 N (`results/analysis/summary.json`, `results/swap/*.json`).
  - Q3 (descriptive: per-rollout spread and paired arm difference): the per-rollout sd of the tracking error, 0.5–2.3 N (perfect F/T) and 1.5–2.8 N (imperfect), is larger than the paired arm differences (|mean| ≤ 0.62 N perfect, ≤ 1.68 N imperfect). With perfect F/T, |d| ≤ 0.35, so ≥ 66 paired rollouts per setpoint would be needed for 80% power. 1 seed, indicative only (§5d).
  - Gate A (expert holds all setpoints?): **yes**, after retuning the PI gains: at 3 N the tracking error is 0.30 ± 0.06 N (p90 0.39 N), there is 1 lift-off step in 18 runs, coverage is 100% and there are no aborts. With the old gains, 3 N lifted off in 8 of 18 runs (`results/gate_a/summary.json`, `results/gate_a_old_gains/summary.json`).

## 1. Changes from the fixed-band sim
Code copied from `otter:~/robot-imitation-glue/wipe_sim_experiment/` (untouched) into `wipe_force_sim/`; `peg_env` helpers are inlined.

| What                                              | Old                    | New                           | Why |
| ------------------------------------------------- | ---------------------- | ----------------------------- | --- |
| Expert force target                               | 10–14 N                | the episode's setpoint (`WipeExpert(..., setpoint)`) | conditioning (PLAN §3) |
| `CONTACT_LOAD` / `CONTACT_N` / coverage threshold | 2.0 / 1.0 / band 8–16 N | 1.0 / 0.5 / 0.5 N (`wipe_expert.CONTACT_LOAD`, `metrics.CONTACT_N`, `wipe_env.COVER_LOAD`) | 2 N is too close to 3 N; coverage below the lowest setpoint minus its fluctuation (PLAN §4) |
| PI gains                                          | 5e-5 m/N, 4e-4 m/(N·s) | 1e-4 m/N, 4e-3 m/(N·s) | The old loop was slow and integral-dominated (time constant 1–3 s), and at 3 N it lifted off in 8/18 Gate A runs. Tuned on scenes 1000·m + 50..51, not the Gate A scenes. KP 1.2e-3 is unstable; KP 4e-4 tracked as well but its press chattered step to step (16 N: 1.6 vs 0.7 mm second-difference sd) |
| Abort rule / glitch rule                          | 30 N / 2·load + 10 N with a 40 N floor | 30 N (unchanged) / \|F_wrist\| > 2·load + 10 N, **no 40 N floor** | The floor let a 30 N wrist spike at a 3 N setpoint pass. Over all 108 Gate A runs \|F_wrist\|/load ≤ 1.48 and \|F\| − 2·load ≤ 0, so the rule never fires on legitimate contact (`results/gate_a/summary.json` → `glitch_check`) |
| Command input                                     | none                   | last value of `observation.state` (28), the setpoint in N, constant per episode, MIN_MAX over the train range 3–11 N (lerobot dataset stats) | PLAN §2a. *Implemented at collection (step 4)* |
| Other                                             |                        | (1) Wrist camera: the plug hand-eye pose (`camera_pose_left_wrist.json`) in the wiping tool frame, at (−0.1, −6.2, +12.8) cm from the fingertips (old (3.4, −6.0, 12.5) cm), 320 × 180, fx = fy = 232.75 px. (2) **Expert approach fix:** the executed approach target stays ≥ 1 cm above the surface (`APPROACH_MIN_GAP`); see §8. (3) Tracking metrics shared by expert and policy (`metrics.py`). (4) Imperfect F/T model (`ft_error_model.py`, `ft_noise.py`) | PLAN §2a, §3 |

## 2. Gate A: expert check
Source: `otter:~/robot-imitation-glue-plugs/wipe_force_sim/results/gate_a/summary.json` (per run: `expert_runs.jsonl`, made by `gate_a.py`). 6 setpoints × 6 materials × 3 scenes. Scene k of material m = seed 1000·m + k (k = 0..2), the same scene at every setpoint.
The tracking error is the mean |load − setpoint| over the contact span: from the first to the last step with load ≥ 0.5 N, with lift-offs inside the span included (`metrics.py`, the same definition as for the policies). A lift-off is a step inside the span with load < 0.5 N; the table gives runs with ≥ 1 such step, with the total number of steps in brackets. The load sd is taken from the first step at ≥ 90% of the setpoint to the end of the span (no initial ramp), as the mean over runs.

| Setpoint (N) | Role    | Tracking error mean ± sd (N) | Tracking error p90 (N) = success reference | Coverage (%) | Lift-offs | Aborts | Load sd in contact (N) |
| ------------ | ------- | ---------------------------- | ------------------------------------------ | ------------ | --------- | ------ | ---------------------- |
| 3            | train   | 0.296 ± 0.062 | **0.388** | 100 (min 100) | 1/18 (1 step) | 0 | 0.41 |
| 5            | interp. | 0.373 ± 0.059 | **0.461** | 100 | 0/18 | 0 | 0.47 |
| 7            | train   | 0.458 ± 0.058 | **0.534** | 100 | 0/18 | 0 | 0.59 |
| 9            | interp. | 0.561 ± 0.072 | **0.643** | 100 | 0/18 | 0 | 0.77 |
| 11           | train   | 0.643 ± 0.077 | **0.737** | 100 | 0/18 | 0 | 0.88 |
| 16           | extrap. | 0.877 ± 0.146 | **1.020** | 100 | 0/18 | 0 | 1.15 |

No glitches, and every run finished its snake (median 271 steps = 27 s, max 324). Mean achieved load is 2.97 / 4.93 / 6.88 / 8.83 / 10.79 / 15.69 N, i.e. 1–2% below the setpoint.
**For reference, the old gains and contact load** (`results/gate_a_old_gains/summary.json`): tracking error 1.04 / 1.22 / 1.44 / 1.66 / 1.88 / 2.81 N. At 3 N there were lift-offs in 8/18 runs (109 steps), and at 16 N 1 abort and 2 physics glitches. With the old expert, 3 N would have failed the plan's test (lift-off in > 2 of 18).

Per material (tracking error mean, N, at 3 / 16 N; source `summary.json` → `per_material_setpoint`):

| Material | 3 N | 16 N (worst setpoint) | Lift-off runs (all setpoints) |
|---|---|---|---|
| foam (train) | 0.28 | 1.00 | 0 |
| rubber (train) | 0.26 | 0.87 | 0 |
| cork (train) | 0.25 | 0.89 | 0 |
| wood (train) | 0.32 | 0.89 | 0 |
| felt (test) | 0.32 | 1.00 | 0 |
| glass (test) | 0.34 | 0.61 | 1 (3 N, seed 5002, 1 step) |

18 rollouts per setpoint = 6 materials × 3 scenes. The p90 column is the success reference for the policies (plan §4).
**Note for the gate:** the expert's load fluctuation is much smaller than PLAN §4/§5 assumed. The steady sd is 0.4 N at 3 N, rising to 1.2 N at 16 N, not about 2 N independent of setpoint. The ~2 N was a property of the old, slow PI loop (old gains: 1.3–1.6 N steady sd here). So the p90 references are tight: 0.39 N at 3 N. See the proposal below.
Decision taken at the gate (by Raman, 2026-11-17): **go.** Keep the pre-registered success rule as planned (tracking error ≤ the expert's p90 at that setpoint, the values above): "if the expert can do it, the policy should also be able to do it"; the ~2 N of the plan is the old controller. No lenient secondary rule. The setpoints (3/5/7/9/11/16 N) and the fitted F/T model (incl. drift) stay as proposed (no objection raised).
![[expert_tracking_per_setpoint.png]]
*Expert, per setpoint: tracking error, one dot per rollout (coloured by material), black = mean ± sd, red = p90 (the success reference); grey crosses = the old gains on the same scenes.*

Wrist view check: ![[wrist_view_sim_vs_real_plug.png]]
*Top: the sim wrist camera at the new pose (hover start, mid-wipe at 7 N), and the old wiping camera at the same pose. Bottom: real plug wrist frames (`datasets/plugs_light_umi_rel_seat`, episode 0). In both, the gripper sits bottom-centre and the camera looks along the tool axis. The old camera put it left of centre at 4:3. Script: `report_figures/scripts/wrist_view_plot.py`.*

**F/T error model** (fitted on `otter:~/robot-imitation-glue/datasets/bottle_experiment/eval/eval_bottle_*`: 22 datasets, 344 rollouts, 21 615 free-air frames: 318 rollouts with a pre-contact segment, 29 with a post-lift-off segment; `results/ft_error_model/ft_error_model.json`, script `ft_error_model.py`). Values per axis in the UR TCP frame, force in N and torque in N·m:
- **Residual bias** (the per-episode zeroing residual, drawn per episode): sd 1.23 / 1.08 / 1.80 N (Fx/Fy/Fz) and 0.15 / 0.17 / 0.19 N·m. For comparison, the first-frame observation over all rollouts has sd 1.5 / 1.2 / 1.9 N and a range of −7.3 to +5.9 N.
- **Drift** (from the 26 rollouts with free air both before and after contact): Fz 0.093 ± 0.086 N/s (Fx 0.004 ± 0.047, Fy 0.021 ± 0.055 N/s). That is about 2.5 N over a 27 s wipe. It may partly be hysteresis after the contact rather than a drift in time; the data cannot tell the two apart.
- **Noise:** sd 0.52 / 0.52 / 0.51 N and 0.04 / 0.03 / 0.10 N·m, AR(1) with lag-1 autocorrelation 0.30 / 0.37 / 0.47 at 10 Hz.
- **Orientation dependence:** a world-frame force w = (0.47, −1.24, −1.32) N (|w| 1.87 N, 45° from vertical; a payload or cable error). It explains 69% of the within-episode free-air variance. The torque uses a lever arm r = (−2.6, 4.9, 13.9) cm, with torque = r × force (a free 3 × 3 fit was ill-conditioned).
- **Lag:** not identifiable, because the bottle has no reference force. Not modelled.
- **Left out** (as PLAN §3): errors under load (scale, cross-talk).
- **In the sim** (`ft_noise.py`): the sensor is zeroed at a vertical home pose (tool pointing down, start yaw), as the rig zeroes at home, and the plate tilts up to 30°. The error is added to `observation.state` F/T only, seeded per episode; the load cell stays exact. Mismatch: the real per-episode Fz offset is bimodal (around −4 and −1 N), while the model draws it from a normal.
![[ft_error_model_real_vs_sim.png]]
*(a) Free-air |F| error of 5 real bottle rollouts (solid) vs the model along the same orientations (dashed). (b) Per-episode free-air offsets, real vs model. (c) The model in the wiping sim: an expert run at 3 N on glass, wrist Fz perfect vs imperfect, with the load cell.*
![[expert_force_vs_setpoint.png]]
*Left: achieved mean load vs setpoint, one dot per expert run. Right: the load at every setpoint on one scene (wood, seed 3000).*

## 3. Dataset (Gate B)
Source: `otter:~/robot-imitation-glue-plugs/datasets/wipe_force_sim/wipe_force_100` (control, perfect F/T) and its copies `_c` (instrumented), `_imp` (imperfect F/T), `_imp_c` (both); built by `collect.py` and `make_variants.py`. Summary: `results/gate_b/dataset_summary.json`.
- **Episodes kept / collected:** 100 / 101 (27,139 frames, ~27 s each). **Glitched: 1** (seed 20062, foam, 11 N): a load of −58 N on the very first step, i.e. the scene spawned with the cloth inside the plate. The expert never wiped (coverage 0); the glitch rule dropped it and the slot was re-run with a new scene (`collect_log.json`). No aborts, no lift-offs, coverage 100% in all 100 kept demos.
- **Per setpoint × material counts** (balanced by construction, not random):

| Setpoint | foam | rubber | cork | wood | total | demo tracking error mean / p90 (N) | mean load (N) |
|---|---|---|---|---|---|---|---|
| 3 N | 9 | 9 | 8 | 8 | 34 | 0.297 / 0.366 | 2.97 |
| 7 N | 9 | 8 | 8 | 8 | 33 | 0.464 / 0.532 | 6.88 |
| 11 N | 9 | 8 | 8 | 8 | 33 | 0.648 / 0.736 | 10.79 |

  The demos track like the Gate A expert (Gate A p90 at 3/7/11 N: 0.39/0.53/0.74 N).
- **Normalisation ranges** (`results/norm_check.json`, MIN_MAX from `meta/stats.json`):
  - Wrist force in `observation.state`, perfect: fx −12.4…20.7, fy −20.5…2.7, fz 0…13.5 N. Imperfect: fx −13.9…20.0, fy −20.8…9.1, fz −7.8…18.3 N.
  - Command: 3…11 N, so 3/5/7/9/11/16 N normalise to −1/−0.5/0/0.5/1/**2.25**. 16 N lies outside [−1, 1], as expected for extrapolation.
  - Relative action position: −0.11…0.06, −0.09…0.03, −0.11…0.08 m (rot6d reference = `observation.eef_pose`). Load target (instrumented): 0…13.45 N.
  - **Not stretched by outliers.** The largest |state| value is 20.8 N (lateral friction at 11 N on rubber/foam, friction up to 1.0). The one glitched episode (−58 N) is not in the data.
- **Input check** (`results/input_check/input_check.json`, `input_check.py`): 20,715 contact frames (load > 0.5 N); 20 held-out episodes; ridge / MLP R² of the load from:

| Input (t and t−1) | load: ridge / MLP | load − command: ridge / MLP |
|---|---|---|
| perfect F/T | 1.000 / 1.000 | 0.155 / 0.825 |
| imperfect F/T | 0.676 / 0.753 | 0.091 / −0.587 |
| image | 0.181 / 0.275 | 0.203 / 0.458 |
| pose + goal | 0.523 / 0.725 | 0.272 / 0.646 |
| command | 0.907 / 0.907 | 0.006 / 0.006 |
| state, perfect F/T | 1.000 / 0.999 | 1.000 / 0.992 |
| state, imperfect F/T | 0.943 / 0.971 | 0.385 / 0.682 |
| state, imperfect F/T + image | 0.945 / 0.848 | 0.414 / 0.649 |

  - The load itself is mostly the command (R² 0.91), because the expert tracks it. The informative target is the **deviation from the command** (sd 1.0 N on contact frames).
  - Perfect F/T: the tool-frame fz equals the load cell (ridge R² 1.000), so for the perfect arms the load-cell target is a copy of an input, as PLAN §8 expected.
  - Imperfect F/T: the error model adds sd 1.6 / 1.7 / 2.4 N (fx / fy / fz) on contact frames. With it, the full state explains the deviation with MLP R² 0.68, barely more than pose + goal alone (0.65; the bumps sit at fixed positions per scene relative to the corners). So with imperfect F/T the load cell carries information the inputs largely lack: the case the instrumented arm is meant to test.
  - Figure `report_figures/dataset_ft_vs_load.png`: wrist fx, fy, fz vs the load cell, perfect and imperfect.
- **Demo videos** (one per training setpoint, same scene: wood, seed 30003, not a training scene; made with `demo_videos.py`, side by side with the load traces): `otter:~/robot-imitation-glue-plugs/wipe_force_sim/videos/demos_same_scene.mp4`. Videos stay on otter (Atlas keeps no videos); embed a still instead:
![[demo_keyframes_per_setpoint.png]]
*One demo per training setpoint (3, 7, 11 N) on the same scene: 4 keyframes each (approach, first contact, mid-wipe, end of contact; wrist view inset top right) plus the load trace with the setpoint line.*
![[dataset_load_per_setpoint.png]]
*The 100 demos: load on contact frames per training setpoint (left) and each demo's tracking error (right).*
## 4. Training
| Run | Arm                         | Demos | Seed | Steps | GPULab job | Final loss | Checkpoint path |
| --- | --------------------------- | ----- | ---- | ----- | ---------- | ---------- | --------------- |
| `wf_100` | control, perfect F/T | 100 | 2025 | 200K | `467c2e3c` | 0.000 (log rounds to 3 decimals; 0.025 at 1K; `results/training/wf_100_log.txt`) | `/project_ghent/wipe_force_sim/outputs/wf_100/checkpoints/200000/pretrained_model` |
| `wf_c_100` | instrumented, perfect F/T | 100 | 2025 | 200K | `bc2c0413` (retrained from scratch: 1c81acc4's node gpulab13A lost its GPU at step ~105K, CUDA unspecified launch failure; resuming from 100K (486b42cb) failed on a fork bug, see §8; fc46f1a8 before it cancelled after ~20 min: on the CPU-starved 4090 node at ~1 step/s, ~37 h projected) | 0.001 (incl. the load dim; 0.033 at 1K; `results/training/wf_c_100_log.txt`) | `/project_ghent/wipe_force_sim/outputs/wf_c_100/checkpoints/200000/pretrained_model` |
| `wf_imp_100` | control, imperfect F/T | 100 | 2025 | 200K | `b8d8230e` | 0.000 (0.025 at 1K; `results/training/wf_imp_100_log.txt`) | `/project_ghent/wipe_force_sim/outputs/wf_imp_100/checkpoints/200000/pretrained_model` |
| `wf_imp_c_100` | instrumented, imperfect F/T | 100 | 2025 | 200K | `4378cb41` (9cc1995d and 47504a84 failed: image pull error on node gpulab12A, PRO 4500) | 0.001 (incl. the load dim; `results/training/wf_imp_c_100_log.txt`) | `/project_ghent/wipe_force_sim/outputs/wf_imp_c_100/checkpoints/200000/pretrained_model` |

Configs: `configs/<run>.json` (`make_configs.py`), from `bottle_generic_100.json`: policy `diffusion` (upstream v0.6.1 of the plugs fork; the audio fields dropped), ResNet-18, AdamW lr 1e-4, batch 32, horizon 16 / 2 obs steps / 8 executed, crop 162 × 288 of 180 × 320, MIN_MAX state and action, UMI relative actions with `relative_actions_reference_key = observation.eef_pose` (rot6d). The 4 configs differ only in the dataset and the action width (asserted in `make_configs.py`). Submitted with `submit_gpulab.sh` (image `mt-lerobot:py312-cu128`, entry point `/project_ghent/plugs/start_plugs_training.sh`, fork copy checked identical to the local `lerobot/` by md5 of the diffusion, relative-action, dataset and train files). A local 30-step smoke run and a 1-rollout eval / swap test with it ran without errors.

## 5. Results: force tracking
Source: `results/eval/{wf_100,wf_c_100,wf_imp_100,wf_imp_c_100}.jsonl` (`eval.py`), aggregated by `analyze.py` into `results/analysis/summary.json` (all numbers below) and `per_split.json`. 20 rollouts per setpoint and split (train materials foam / rubber / cork / wood, test felt / glass); scenes paired across arms and setpoints. Timeout 55 s. Rollouts flagged as physics glitches are failures but are left out of the force statistics (§8); train scene #18 (wood) glitched for every model at every setpoint, so most cells have n = 39.

**5a. Tracking error per setpoint (mean |load − setpoint| over contact steps, N, [95% bootstrap CI over scenes]), both material splits pooled; per split and per material in `results/analysis/per_split.json`**
| Setpoint | Role | Ctrl, perfect | Instr, perfect | Instr − ctrl, perfect [CI] | Ctrl, imperfect | Instr, imperfect | Instr − ctrl, imperfect [CI] |
|---|---|---|---|---|---|---|---|
| 3 | train | 1.50 [1.23, 1.78] | 1.28 [1.04, 1.56] | −0.21 [−0.40, −0.03] | 3.48 [2.82, 4.24] | 3.17 [2.70, 3.69] | −0.31 [−0.83, +0.19] |
| 5 | interp. | 1.71 [1.40, 2.04] | 1.75 [1.60, 1.92] | +0.04 [−0.30, +0.35] | 3.12 [2.49, 3.79] | 3.52 [2.98, 4.10] | +0.40 [−0.18, +0.97] |
| 7 | train | 1.74 [1.30, 2.25] | 1.51 [1.12, 2.02] | −0.22 [−0.73, +0.26] | 3.31 [2.69, 4.02] | 3.50 [3.04, 3.99] | +0.19 [−0.48, +0.82] |
| 9 | interp. | 1.73 [1.35, 2.24] | 1.49 [1.20, 1.81] | −0.24 [−0.83, +0.23] | 3.32 [2.78, 3.89] | 4.23 [3.58, 4.91] | +0.91 [+0.29, +1.53] |
| 11 | train | 1.53 [1.25, 1.85] | 2.15 [1.51, 2.96] | +0.62 [−0.00, +1.44] | 3.88 [3.18, 4.66] | 3.85 [3.17, 4.64] | −0.02 [−0.61, +0.58] |
| 16 | extrap. | 3.10 [2.50, 3.79] | 2.65 [2.30, 3.01] | −0.26 [−0.94, +0.35] | 4.34 [3.63, 5.07] | 6.00 [5.08, 6.89] | +1.68 [+0.62, +2.77] |

For reference, the expert demos: mean tracking error 0.30 / 0.46 / 0.65 N at 3 / 7 / 11 N (`results/gate_b/dataset_summary.json`). Per split (`per_split.json`): the unseen test materials (felt, glass) are not harder for 3 of the 4 models (control perfect test 1.35–3.02 vs train 1.53–3.19 N). The exception is the instrumented imperfect model, which is higher on test at 4 of 6 setpoints (e.g. 16 N 6.89 vs 5.06 N).

**5b. Coverage, success (vs the expert's p90 reference), aborts** (per setpoint × arm, counts out of 40). Each cell: success / coverage ≥ 90% / force aborts (> 30 N) / glitches / timeouts.
| Setpoint | Expert p90 (N) | Ctrl, perfect | Instr, perfect | Ctrl, imperfect | Instr, imperfect |
|---|---|---|---|---|---|
| 3 | 0.388 | 0 / 33 / 0 / 1 / 10 | 4 / 32 / 1 / 1 / 15 | 0 / 33 / 0 / 1 / 7 | 0 / 31 / 0 / 1 / 14 |
| 5 | 0.461 | 0 / 35 / 0 / 1 / 10 | 0 / 36 / 1 / 1 / 12 | 0 / 34 / 0 / 1 / 5 | 0 / 30 / 0 / 1 / 10 |
| 7 | 0.534 | 6 / 35 / 0 / 1 / 8 | 6 / 36 / 0 / 1 / 12 | 0 / 38 / 0 / 1 / 7 | 0 / 37 / 0 / 1 / 12 |
| 9 | 0.643 | 6 / 37 / 0 / 1 / 12 | 9 / 37 / 0 / 1 / 12 | 0 / 39 / 0 / 1 / 7 | 0 / 37 / 0 / 1 / 11 |
| 11 | 0.737 | 11 / 38 / 0 / 1 / 8 | 9 / 35 / 0 / 1 / 11 | 0 / 35 / 1 / 1 / 9 | 0 / 36 / 1 / 1 / 12 |
| 16 | 1.020 | 0 / 35 / 1 / 1 / 13 | 1 / 35 / 0 / 4 / 15 | 0 / 35 / 2 / 1 / 7 | 0 / 31 / 7 / 3 / 19 |
| **total / 240** | | **23** | **29** | **0** | **0** |

Coverage is not the bottleneck (≥ 90% in 30–39 of 40 rollouts per cell); the tracking-error rule is. All successes are at 7–11 N, apart from 4 + 1 of the instrumented perfect-F/T arm at 3 N and 16 N. The instrumented imperfect arm aborts 7 / 40 times at 16 N.
McNemar on success, pooled over setpoints: perfect F/T discordant 13 (control only) vs 19 (instrumented only), p = 0.38; imperfect F/T 0 vs 0, p = 1.

**5c. Ordering:** mean achieved contact load per setpoint (N, over the non-glitch rollouts); Spearman ρ over the 6 setpoints; least-squares slope of per-rollout mean load vs command (all 6 setpoints, and the 3 training setpoints only).
| Model | Mean load at 3 / 5 / 7 / 9 / 11 / 16 N | ρ | Slope (all) | Slope (3, 7, 11 N) |
|---|---|---|---|---|
| control, perfect | 2.9, 4.2, 6.5, 8.3, 10.3, 13.2 | 1.00 | 0.82 (intercept +0.61) | 0.92 |
| instrumented, perfect | 2.8, 3.6, 6.4, 8.1, 10.1, 14.4 | 1.00 | 0.93 (intercept −0.36) | 0.91 |
| control, imperfect | 5.4, 5.9, 7.9, 9.0, 10.4, 14.4 | 1.00 | 0.71 (intercept +2.80) | 0.62 |
| instrumented, imperfect | 4.8, 5.3, 7.5, 10.2, 11.2, 16.9 | 1.00 | 0.96 (intercept +1.14) | 0.80 |

With perfect F/T the means sit on the diagonal from 3 to 11 N (incl. the unseen 5 and 9 N) and undershoot the extrapolated 16 N (13.2 / 14.4 N). With imperfect F/T the low setpoints are compressed: 3 N gives ~5 N.
![[achieved_vs_commanded.png]]
*Achieved mean contact force vs commanded, 4 models; diagonal = perfect tracking; interpolation and extrapolation setpoints marked. Glitch rollouts left out.*

![[tracking_error_per_setpoint.png]]
*Tracking error per setpoint and model (mean, 95% bootstrap CI, log scale) against the expert's p90 (black bars), the success reference.*

**Key video (the one video in Atlas):** ![[rollouts_4models_3N.mp4]]
*The same scene at 3 N, the hardest setpoint, 2 × 2 grid of the 4 models (control / instrumented × perfect / imperfect F/T), with each model's load trace and the setpoint line under its view. `otter:~/robot-imitation-glue-plugs/wipe_force_sim/videos/rollouts_4models_3N.mp4`, 0.6 MB, 55 s at 10 fps. Scene train #0 (foam). Tracking errors in this run: 3.74 / 2.39 / 7.43 / 4.01 N (control perfect / instrumented perfect / control imperfect / instrumented imperfect).*

**Other rollout videos (on otter):** the same scene for all 4 models at 9 N (interpolation) and 16 N (extrapolation): `otter:~/robot-imitation-glue-plugs/wipe_force_sim/videos/rollouts_4models_{9N,16N}.mp4`. The worst-tracking rollout per model: `videos/worst_{wf_100,wf_c_100,wf_imp_100,wf_imp_c_100}.mp4`. Demos for comparison: `videos/demos_same_scene.mp4`. All are made by `rollout_videos.py` with the eval seeds. They are re-runs, not bit-identical to the eval rows, because GPU inference is nondeterministic (§8). `wf_c_100`'s "worst" scene (train #10, 11 N) was a no-contact timeout in the eval but tracked well (0.74 N) in the re-run.
![[rollout_load_traces.png]]
*Load over time for those rollouts: 4 models on the same scene (train #0, foam), with the setpoint line; bottom: each model's worst rollout (`report_figures/scripts/rollout_traces_plot.py`, from `results/video_traces.json`).*

The traces show where the tracking error comes from. Every model overshoots on first contact, by far more than the expert: at 3 N the load peaks at 7–21 N. The median peak / setpoint over the 3 N rollouts is 2.3 / 1.9 / 2.8 / 3.1 (control perfect, instrumented perfect, control imperfect, instrumented imperfect; `summary.json`, `peak_ratio_median`). After that the load oscillates between strokes and often lifts off: 9–26 of 40 rollouts per cell have lift-off steps. The steady part of a stroke is often close to the setpoint (e.g. 9 N, perfect F/T, after 35 s). The worst rollouts are force aborts (> 30 N) on train scene #19 (wood).

**5d. Spread and arm difference (Q3, descriptive)**
| Setpoint | F/T | sd of tracking error across rollouts, ctrl / instr (N) | Paired diff instr − ctrl, mean ± sd (N) | Effect size (mean / sd of diff) | Paired rollouts for 80% power (α = 0.05) |
|---|---|---|---|---|---|
| 3 | perfect | 0.89 / 0.86 | −0.21 ± 0.61 | −0.35 | 66 |
| 3 | imperfect | 2.31 / 1.63 | −0.31 ± 1.66 | −0.18 | 229 |
| 5 | perfect | 1.01 / 0.51 | +0.04 ± 1.05 | +0.04 | 5148 |
| 5 | imperfect | 2.10 / 1.82 | +0.40 ± 1.89 | +0.21 | 176 |
| 7 | perfect | 1.54 / 1.47 | −0.22 ± 1.57 | −0.14 | 383 |
| 7 | imperfect | 2.15 / 1.55 | +0.19 ± 2.12 | +0.09 | 992 |
| 9 | perfect | 1.47 / 0.98 | −0.24 ± 1.74 | −0.14 | 400 |
| 9 | imperfect | 1.79 / 2.17 | +0.91 ± 2.03 | +0.45 | 40 |
| 11 | perfect | 0.98 / 2.34 | +0.62 ± 2.38 | +0.26 | 116 |
| 11 | imperfect | 2.40 / 2.37 | −0.02 ± 1.92 | −0.01 | 60637 |
| 16 | perfect | 2.06 / 1.10 | −0.26 ± 2.02 | −0.13 | 466 |
| 16 | imperfect | 2.33 / 2.83 | +1.68 ± 3.38 | +0.50 | 32 |

Negative = the instrumented arm tracks better. With perfect F/T the arm effect changes sign across setpoints and is small next to the rollout spread (|d| ≤ 0.35). The two largest effects (imperfect F/T, 9 and 16 N, d ≈ 0.45–0.50) favour the control arm. Source: `results/analysis/summary.json` (`q3`).

![[tracking_error_spread_and_paired_diff.png]]
*Left: per-rollout tracking error, one dot per rollout, per setpoint × model. Right: paired instrumented − control differences per scene, with mean and 95% CI. 1 seed: rollout variation only, not seed variation; indicative, not a plan for the real experiment.*

## 6. Results: input use (swap test)
Source: `results/swap/{wf_100,wf_c_100,wf_imp_100,wf_imp_c_100}.json` (`force_sensitivity.py`), each model on its own F/T version of the dataset. 200 random contact frames of the 100-demo set (contact = load > 0.5 N, `metrics.CONTACT_N`). Cell: mean displacement of the predicted chunk positions when that input is swapped with another contact frame's, × the run-to-run spread (same input, other diffusion noise), and in mm. The command swap uses one of the other two training setpoints.

| Run | pose | F/T | corners | image | command |
|---|---|---|---|---|---|
| control, perfect | 4.5× (0.77 mm) | 7.4× (1.26 mm) | 11.7× (1.99 mm) | 101.9× (17.27 mm) | 11.1× (1.88 mm) |
| instrumented, perfect | 11.3× (1.82 mm) | 14.0× (2.25 mm) | 15.4× (2.48 mm) | 93.1× (15.02 mm) | 20.4× (3.29 mm) |
| control, imperfect | 4.3× (0.81 mm) | 1.2× (0.22 mm) | 10.2× (1.93 mm) | 92.6× (17.49 mm) | 1.9× (0.35 mm) |
| instrumented, imperfect | 10.6× (1.75 mm) | 2.5× (0.41 mm) | 14.7× (2.42 mm) | 95.2× (15.68 mm) | 3.4× (0.56 mm) |

Run-to-run spread 0.16–0.19 mm.

Reference (fixed-band sim, 200 demos): F/T swap instrumented 14.5–21.3× vs control 2.1–2.5×.
Force response (mm/N, + = backs off when pressed harder): control perfect +0.33, instrumented perfect +0.57, control imperfect +0.015, instrumented imperfect +0.020.

The image dominates for every model (~100×), as in the fixed-band sim. With perfect F/T the instrumented arm roughly doubles the use of F/T, the command and the pose. The perfect-F/T control already uses F/T (7.4×) far more than the fixed-band control did (2.1–2.5×): a force command makes F/T useful even without the instrumentation target. With imperfect F/T neither arm uses F/T or the command much (≤ 3.4×), and the reflex is ~0. Yet both still order their load by the command (5c), so the command must act through a channel the per-frame swap does not catch (e.g. the approach depth before contact, or a small per-chunk effect that accumulates in closed loop). Not tested.
![[ft_swap_4models.png]]

## 7. What this means for the real wiping experiment
- Trackable force range and setpoints to use: with a good F/T signal the policy keeps the order over 3–11 N, including unseen setpoints in between, but with a 1.3–2 N error, about 3–4× the expert's. So 2 N steps (3 / 5 N) are only just separated (means 2.9 vs 4.2 N, sd ~1 N). Use setpoints ≥ 4 N apart inside the trained range (e.g. 3, 7, 11 N) and do not extrapolate (16 N reaches 13–14 N). If the real F/T has offsets and drift like the error model, low setpoints are not reachable: 3 N gives ~5 N. Zeroing or drift handling before the trial matters more than the arm.
- Primary metric and the effect size seen: the mean tracking error per rollout (plus the mean load for ordering), not the success rule. Success against the expert's p90 is near the floor for every arm (0–29 / 240), so it has little resolution. The arm effect on tracking error is small and inconsistent in sign (perfect F/T |d| ≤ 0.35, ≥ 66 paired rollouts per setpoint for 80% power). A real experiment of feasible size will not detect an arm difference in tracking accuracy. F/T use (swap test) does separate the arms (14× vs 7×), so it is the more sensitive outcome if the question is *whether* the policy uses the force (see 5d; indicative only)
- Conditioning design to carry over: the scalar command appended to the state (normalised like the other state dims) is enough for the policy to order the force by command, including in between training setpoints, with 3 training setpoints and ~33 demos each. Collect demos at ≥ 3 setpoints spanning the range to be tested. The instrumented load target is cheap (one extra action dim) and makes the policy more F/T-driven, but it did not improve tracking here, and with a biased F/T its prediction inherits the bias (reads 1.1–2.4 N low).
- What the sim could *not* tell us: the real F/T noise, lag and drift (the error model has no lag, §8); real cloth and sponge dynamics and the real arm's compliance and control rate; variation across training seeds (1 seed per arm); and why the imperfect-F/T policies still order by command while ignoring the command at contact (§6). The sim also has one scene (train #18, wood) that is physically unstable for every model.

## 8. Deviations from the plan, problems, open questions
- **Glitch rollouts left out of the force statistics** (decided after seeing the evaluation). Train scene #18 (wood, seed 100018) is physically unstable in MuJoCo for every model ("Nan, Inf or huge value in QACC"): it glitched at all 6 setpoints for all 4 models. The only other glitches are 3 (`wf_c_100`) and 2 (`wf_imp_c_100`) rollouts at 16 N, i.e. at high force for the instrumented arm. In `wf_c_100` this scene gave one-step loads of 15,636 N (3 N) and 788 N (5 N), which made that model's mean load at 3 N 425 N and its paired difference +391 N. Glitched rollouts still count as failures for success. Their tracking error and load are not used (`analyze.py`; a pair is dropped if either side glitched). The numbers with them are in `results/analysis_with_glitches/summary.json`; they differ materially only for `wf_c_100` at 3 and 5 N. Glitches per model: 6 / 9 / 6 / 8 (`summary.json`, `glitches`).
- **Evaluation is not bit-reproducible.** Re-running a rollout with the same scene, F/T-error and policy-noise seeds gives a trajectory that starts the same but diverges (same-scene tracking errors differ by 0.0–4.6 N from the eval rows; `results/video_traces.json` vs `results/eval/`). The cause is nondeterministic GPU inference amplified by the closed loop. Each eval rollout is still a valid sample, and the statistics are over 40 scenes. Arm comparisons are paired by scene, not by identical noise.
- **`wf_c_100` evaluated in 2 parallel processes** (train and test split into separate files, concatenated into `results/eval/wf_c_100.jsonl`). Same seeds; the rollouts are independent of each other, so this changes nothing beyond the nondeterminism above.
- **The success rule has almost no resolution here** (decided at Gate A to stay strict). The expert's p90 is 0.39–1.02 N and the policies' errors are 1.3–6 N, so success is 0–29 / 240. The tracking error and its CIs (§5a) carry the comparison.
- **Training loss** is logged to 3 decimals, so the final losses read 0.000 / 0.001; the log lines are kept in `results/training/<run>_log.txt`.
- **`wf_c_100` retrained from scratch.** Its first run (1c81acc4) died at step ~105K when node gpulab13A lost its GPU (CUDA unspecified launch failure). Resuming from the 100K checkpoint (486b42cb) failed: on resume, `lerobot_train.py` (plugs fork) overrides a processor step named `relative_actions_processor`, but a checkpoint with SE3 (rot6d) relative actions saves `se3_relative_actions_processor`, so `--resume=true` is broken for these configs. The submodule was not patched; the run was restarted (bc2c0413), same config and seed, on 5090 / H200 / PRO 6000 only. The faulted run is kept at `/project_ghent/wipe_force_sim/outputs/wf_c_100_gpufault_105k`.
- **Expert approach bug, fixed** (also present in the fixed-band sim). The expert computes its label from the measured pose, and the measured pose already contains the DART noise. The OU noise therefore integrates during the approach, and on a tilted plate the cloth could hit the plate before the descent: in a tuning run (glass, seed 5000, 24° tilt) it touched for 6 steps at up to 5 N. The executed approach target is now kept ≥ 1 cm above the bumpy surface (`wipe_expert.APPROACH_MIN_GAP`). The clean labels are unchanged.
- **PI gains retuned beyond the plan's expectation.** With KP 1e-4 and KI 4e-3, the expert's fluctuation is 0.4–1.2 N, not the ~2 N of PLAN §4/§5. The 2 N steps between setpoints are now 2–5× the fluctuation. The p90 success references are 0.39–1.02 N (§2).
- **Metric definitions made explicit** (`metrics.py`, fixed before any policy runs). The contact span runs from the first to the last step with load ≥ 0.5 N; dips inside it count as lift-offs and stay in the tracking error. The steady load sd excludes the initial ramp.
- **Glitch rule:** the 40 N floor is dropped (§1).
- **F/T model choices:** (1) the sim zeroes the sensor at a vertical home pose; the plan did not say where. (2) The torque orientation term uses a lever arm, because a free fit was ill-conditioned. (3) Drift is fitted from free air before vs after contact, so it may include hysteresis after the contact. (4) Lag is not modelled because it cannot be identified.
- Gate A reuses the old `check_expert.py` scene seeds (1000·m + k). The gains were tuned on other seeds (1000·m + 50..51).
- `MUJOCO_LOG.TXT` has 2 "simulation is unstable" warnings. Both come from the old-gains reference run at 16 N (the glitches above), none from the new expert.

- **Python environment:** steps 4+ run in the plugs venv (`~/robot-imitation-glue-plugs/.venv/bin/python` with `PYTHONPATH=~/tools/peg_sim_pylib` for MuJoCo), not `imitation_button_py312`. That env imports the lerobot of `~/robot-imitation-glue`, whose relative-action code has no rot6d reference pose; the plugs fork (the one training uses) has it.
- **Wrist images stored as video** (AV1, as the plug datasets), not PNG as in the fixed-band sim: 41 MB per dataset instead of GBs to upload. Decoded frames differ from the raw render by 0.6% mean absolute pixel value (checked on one frame); the policies see raw renders at evaluation.
- **Demo video script:** `demo_videos.py` + `videos.py` instead of the old `make_video.py` (which needs the old policy runner); same content, plus the load traces.
- **Input check target added:** besides the load, the load − command deviation (the command alone gives load R² 0.91, which hides what F/T adds).

## 9. Files
| What | Path |
|---|---|
| Code | `otter:~/robot-imitation-glue-plugs/wipe_force_sim/` (`wipe_env.py`, `wipe_expert.py`, `metrics.py`, `gate_a.py`, `ft_error_model.py`, `ft_noise.py`, `policy_obs.py`, `collect.py`, `make_variants.py`, `norm_check.py`, `input_check.py`, `dataset_summary.py`, `demo_videos.py`, `videos.py`, `make_configs.py`, `submit_gpulab.sh`, `policy_runner.py`, `eval.py`, `force_sensitivity.py`, `analyze.py`, `rollout_videos.py`) |
| Gate A | `results/gate_a/` (final expert), `results/gate_a_old_gains/` (old constants, reference), `results/gate_a_kp4e-4/` (KP 4e-4, superseded by KP 1e-4) |
| F/T error model | `results/ft_error_model/ft_error_model.json`, `fit_details.json` |
| Dataset | `otter:~/robot-imitation-glue-plugs/datasets/wipe_force_sim/wipe_force_100{,_c,_imp,_imp_c}`; `collect_log.json` in the base; `results/gate_b/dataset_summary.json`, `results/norm_check.json`, `results/input_check/input_check.json` |
| Checkpoints | `otter:~/robot-imitation-glue-plugs/outputs/train/wipe_force_sim/<run>/checkpoints/200000/pretrained_model` (downloaded) and `/project_ghent/wipe_force_sim/outputs/<run>/` (incl. the 50K / 100K checkpoints); runs `wf_100`, `wf_c_100`, `wf_imp_100`, `wf_imp_c_100`. Configs `configs/<run>.json`; training logs `results/training/<run>_log.txt` |
| Eval results | `results/eval/<run>.jsonl` (`eval.py`, one row per rollout incl. the load trace), `results/swap/<run>.json` (`force_sensitivity.py`), `results/analysis/{summary,per_split}.json` (`analyze.py`), `results/analysis_with_glitches/`, `results/video_traces.json` (`rollout_videos.py`); eval logs in `logs/` |
| Figures + scripts | `report_figures/*.png`, `report_figures/scripts/` (`gate_a_plots.py`, `ft_error_model_plot.py`, `wrist_view_plot.py`, `gate_b_plots.py`, `rollout_traces_plot.py`; the §5–§6 figures by `analyze.py`) |

## 10. Closed-loop command switch
Follow-up to §6 (Raman's go, 2026-11-18; brief `~/atlas_scratch/wipe_force_switch_brief.md`). The swap test is open loop, one chunk, contact frames only, and there the imperfect-F/T models barely react to the command (1.9× / 3.4×). Yet in closed loop all 4 models order their load by the command (§5c). Question: does the command act *during* contact, or is the force set at the approach / first contact and then held?

### 10a. Design (fixed before any switch rollout ran)
- **Models:** all 4, each with its own F/T variant (`--imperfect-ft` for the imp models). Checkpoints as §9.
- **Conditions,** per model, on the same 40 eval scenes (train seeds 100000–100019, test 200000–200019; `eval.SEED_BASE`), all run in the same batch (eval is not bit-reproducible, so the §5 rows are not reused as controls):
  `3→11` (start 3 N, switch to 11 N), `11→3`, and no-switch controls `3` and `11`. F/T-error seed = scene seed; diffusion-noise seed = seed·100 + starting setpoint (as `eval.py`), so a switch rollout and its old-setpoint control share all seeds.
- **Switch moment:** 100 control steps (10 s) after first contact (first step with load ≥ `metrics.CONTACT_N` = 0.5 N). From then on only `PolicyObservation.command` changes. Chosen from `results/eval/*.jsonl` at 3 and 11 N: first contact at step 36–112 (p10–p90), contact span 193–228 steps (p5–p50) and ≥ 125 steps in ≥ 95% of rollouts, so the switch lands mid-wipe and leaves ≥ ~70 steps after the analysis-window start in most rollouts. The policy re-plans only when its 8-step action queue is empty, so the new command reaches the actions 0–0.8 s after the switch.
- **Window:** from switch + 3 s (first contact + 130 steps) to the end of that rollout's own contact span (last step with load ≥ 0.5 N), in every rollout including the controls (aligned to each rollout's own first contact). A scene is dropped from a model × direction if any of its 3 rollouts (switch, old control, new control) has < 10 window steps or no contact; counted.
- **Primary metric:** switch fraction per scene = (mean load in window of the switch rollout − same of the old-setpoint control) / (new-setpoint control − old-setpoint control). 1 = follows the new command fully, 0 = keeps the old force. Mean and 95% bootstrap CI over scenes (10,000 resamples, seed 0, as `analyze.py`) per model × direction. Robustness (also fixed now): the ratio of the scene means (Σ numerator / Σ denominator) with its bootstrap CI, which does not blow up when a scene's denominator is small; and the median of the per-scene fractions.
- **Glitches:** as §8: a scene is out of the force statistics if any of its 3 rollouts glitched (`env.glitch`). Results reported with this rule (primary) and with glitched rollouts included.
- **Secondary:** (1) time from the switch until the load (1 s moving average) has covered 50% of the step between the paired controls' window means; censored at the contact end, count reported. (2) Tool height above the plate (tool frame origin − plate top, along the plate normal): its change from the 1 s before the switch to the window, switch rollout minus old control, in mm. (3) Tracking error against the time-varying setpoint (old before the switch, new from the switch on) over the contact span, next to the controls' tracking errors.
- **Interpretation rule:** mean fraction ≥ 0.7 and CI lower bound > 0.3 → the command is used during contact; mean ≤ 0.3 and CI upper bound < 0.7 → force set at approach / first contact and held; otherwise partial (or inconclusive, if the CI spans both). Judged per model × direction.

### 10b. Results
Source: `results/switch/summary.json` (`switch_analyze.py`, primary = glitch scenes out) from `results/switch/<run>.jsonl` (`switch_eval.py`, 160 rollouts per model: 40 scenes × 4 conditions). Figure: `report_figures/command_switch.png` (`report_figures/scripts/command_switch_plot.py`).

| Model | Direction | n scenes | Switch fraction, mean [95% CI] | Median | Ratio of means [CI] | Window load: switch / old ctrl / new ctrl (N) | t50, median [IQR] (censored) | Δ tool height vs old ctrl (mm) [CI] | Reading |
|---|---|---|---|---|---|---|---|---|---|
| ctrl, perfect | 3→11 | 37 | 0.98 [0.90, 1.05] | 0.98 | 0.96 [0.89, 1.03] | 9.76 / 2.97 / 10.04 | 1.2 s [0.7, 1.5] (0) | −3.3 [−4.4, −2.2] | used during contact |
| ctrl, perfect | 11→3 | 36 | 0.99 [0.95, 1.03] | 0.99 | 0.98 [0.94, 1.01] | 3.15 / 10.02 / 2.98 | 1.4 s [1.0, 1.5] (0) | +4.1 [3.1, 5.2] | used during contact |
| instr, perfect | 3→11 | 36 | 1.04 [0.97, 1.12] | 1.00 | 1.02 [0.95, 1.09] | 9.88 / 2.56 / 9.75 | 1.05 s [0.8, 1.3] (0) | −4.8 [−5.8, −3.8] | used during contact |
| instr, perfect | 11→3 | 35 | 0.98 [0.96, 1.00] | 0.98 | 0.97 [0.96, 0.99] | 2.75 / 9.78 / 2.56 | 1.4 s [1.05, 1.5] (0) | +3.9 [3.1, 4.6] | used during contact |
| ctrl, imperfect | 3→11 | 33 | 0.65 [0.39, 0.94] | 0.62 | 0.75 [0.61, 0.97] | 7.96 / 4.85 / 9.01 | 2.0 s [0.0, 4.1] (1) | −1.6 [−2.7, −0.5] | partial |
| ctrl, imperfect | 11→3 | 34 | 0.63 [0.26, 1.08] | 0.46 | 0.56 [0.39, 0.77] | 6.73 / 9.16 / 4.84 | 6.5 s [3.5, 10.0] (6) | +0.7 [−0.4, 1.6] | inconclusive |
| instr, imperfect | 3→11 | 34 | 0.78 [0.57, 1.09] | 0.59 | 0.64 [0.54, 0.75] | 8.44 / 4.42 / 10.74 | 2.6 s [0.25, 4.5] (3) | −2.7 [−3.6, −1.9] | used during contact (rule); see below |
| instr, imperfect | 11→3 | 34 | 0.49 [0.39, 0.59] | 0.49 | 0.49 [0.41, 0.58] | 7.64 / 10.74 / 4.42 | 8.2 s [4.5, 10.8] (7) | +1.6 [0.8, 2.4] | partial |

Tracking error against the time-varying setpoint (`te_switch_mean`) vs the no-switch controls at 3 / 11 N (`te_control_*N_mean`): ctrl perfect 2.20 (3→11), 1.46 (11→3) vs 1.48 / 1.55 N; instr perfect 1.84, 1.16 vs 1.15 / 1.74 N; ctrl imperfect 4.03, 4.19 vs 3.51 / 4.04 N; instr imperfect 4.32, 4.83 vs 3.19 / 3.77 N.

Scenes left out (`dropped`): 3–6 per model × direction, all for "no window" (the contact ended < 1 s after switch + 3 s, or no contact). Train #18 (the §8 glitch scene) is among them in every model, so the glitch rule removed only one additional scene (`wf_imp_100` 3→11, test #15). With glitched rollouts included (`with_glitches`) the means are unchanged except `wf_imp_100` 3→11: n = 34, 0.79 [0.44, 1.21]. Glitched rollouts: 4 / 4 / 6 / 4 of 160 (`n_glitch_rollouts`).

**Interpretation (rule of 10a).**
- **Perfect F/T: the command is used during contact.** Both arms follow the new command fully and quickly: the fraction is 0.98–1.04 with every CI inside [0.90, 1.12], and half the step is covered in 1.05–1.4 s. That is 0.8 s of queued actions plus a few re-plans. The tool moves 3–5 mm along the plate normal to do it, as far as the depth difference between the two controls (4.1–4.7 mm, `height_new_minus_old_mm_mean`). There is no arm difference.
- **Imperfect F/T: partial, and asymmetric.** The command does act during contact, but slowly. After the switch the load drifts towards the new level at about 0.3–0.5 N/s (figure) and has covered only about half to three quarters of the step when contact ends. Going up (3→11) it gets further (ratio of means 0.64–0.75) than going down (11→3; 0.49–0.56, with 6–7 of 34 scenes never reaching 50%). The tool moves 1.6–2.7 mm up the step and 0.7–1.6 mm down it, against ~1.4–4.1 mm between the controls. For `wf_imp_c_100` 3→11 the per-scene mean (0.78) passes the "used" rule, but the median (0.59) and the ratio of means (0.64 [0.54, 0.75]) do not. I read it as partial, like the other three imperfect cells.
- **Answer to §6's open question.** For the imperfect-F/T models the force is neither fully set at first contact nor tracked in contact. The command keeps pushing the load slowly during the wipe (a small per-chunk effect that accumulates in closed loop), on top of a level largely set at the approach and first contact. This fits the small but non-zero command swap (1.9× / 3.4×, §6). With perfect F/T the command is a fast, closed-loop setpoint.

**Deviations from 10a:** none in the design. Notes:
- `t50` is 0 s for 0–14 scenes per cell (`t50_zero`). In these scenes the switch rollout's load was already past 50% of the step at the switch: the pairs diverge before the switch (non-reproducible eval, §8), and the step is small for the imperfect models. This makes the imperfect models' t50 IQRs start at 0.
- The background wait for this batch hung (its `pgrep -f` pattern matched itself). That had no effect on the rollouts.

Files: `switch_eval.py`, `switch_analyze.py`, `results/switch/`, `logs/switch_<run>.log`, `report_figures/command_switch.png`, `report_figures/scripts/command_switch_plot.py`.

## 11. Test A: F/T offset dose-response (closed loop)
Follow-up (Raman's go, 2026-11-18; brief `~/atlas_scratch/wipe_force_AB_brief.md`, design advised by a second-opinion review). The swap test (§6) shows that the instrumented models are more sensitive to every state input, but it is open loop, unsigned and swaps in inconsistent frames. Tests A and B ask whether this has a practical effect in closed loop. Both use only the perfect-F/T pair, `wf_100` vs `wf_c_100`, because the imperfect pair is at the floor and barely uses F/T.

### 11a. Design (fixed before any A rollout ran)
- **Manipulation:** a constant offset added to the wrist fz in the policy observation only (`ft_offset_eval.OffsetObservation`, `observation.state` index 11), on every control step of the episode, so in both of the policy's observation steps. Offsets: −2, −1, 0, +1, +2 N. In contact fz ≈ +load (the plate pushes the cloth up the tool axis), so +1 N means the sensor reads 1 N *more* press than there is. Unchanged: the physics, the load cell, the 30 N abort (on the true load) and the metrics.
- **Scenes and seeds:** setpoints 3 / 7 / 11 N, on the same 40 eval scenes with `eval.py`'s seeds (scene, F/T error, policy noise = seed·100 + setpoint), paired by scene. The 0 N offset is the control and runs in the same batch; it is also test B's no-step reference.
- **Primary metric:** signed bias = mean load over the contact span (`metrics.mean_load`) − setpoint, per rollout. Per model × setpoint: the least-squares slope of bias vs offset over the 5 offsets, per scene, then the mean and 95% bootstrap CI over scenes (10,000 resamples, seed 0). The arm difference in slope (instr − ctrl) is paired by scene, with CI. Also reported: the same pooled over the 3 setpoints (per-scene mean slope).
- **Scene exclusion:** a scene is out of a model × setpoint if any of its 5 rollouts has no contact. Glitch rule as in §8: also out if any of its 5 rollouts glitched (primary). Results with glitched rollouts included are also reported, with counts.
- **Secondary, per offset:** tracking error, coverage, aborts and lift-off steps.
- **Pre-registered reading:**
  - Slope 0: F/T is ignored in closed loop.
  - Slope −1: the policy fully regulates the *measured* force (a reading 1 N too high makes it press 1 N less).
  - If the higher reliance matters, the instrumented slope is clearly more negative (instr − ctrl CI below 0). If it does not, the slopes are equal.
  - Either way, slope × offset is the load bias to expect from a real sensor offset.

### 11b. Results
Source: `results/ft_offset/summary.json` (`ab_analyze.py`; `primary` = glitch scenes out, `with_glitches`) from `results/ft_offset/<run>_<sp>N.jsonl` (`ft_offset_eval.py`, 200 rollouts per model × setpoint: 40 scenes × 5 offsets). Figure: `report_figures/ft_offset_dose_response.png` (`report_figures/scripts/ft_offset_plot.py`).

**Slope of the signed bias (mean load − setpoint) vs the fz offset** (per scene, then mean [95% CI] over scenes; `per_model.<run>.<sp>N.slope`, `arm_difference.<sp>.instr_minus_ctrl_slope`):

| Setpoint | ctrl `wf_100` (n) | instr `wf_c_100` (n) | instr − ctrl, paired (n) |
|---|---|---|---|
| 3 N | −0.64 [−0.69, −0.59] (37) | −0.78 [−0.84, −0.73] (35) | **−0.15 [−0.21, −0.08]** (34) |
| 7 N | −0.87 [−0.94, −0.78] (32) | −0.89 [−0.94, −0.85] (36) | −0.03 [−0.11, +0.05] (31) |
| 11 N | −0.83 [−0.91, −0.73] (37) | −0.83 [−0.91, −0.75] (35) | −0.01 [−0.15, +0.13] (34) |
| pooled (per-scene mean slope) | | | −0.05 [−0.10, +0.01] (31) |

**Per offset** (−2 / −1 / 0 / +1 / +2 N; `per_offset`): signed bias, mean over the scenes used.
- ctrl: 3 N +1.14 / +0.60 / +0.00 / −0.76 / −1.38; 7 N +1.15 / +0.16 / −0.60 / −1.58 / −2.30; 11 N +0.72 / +0.21 / −0.70 / −1.55 / −2.53 N.
- instr: 3 N +1.38 / +0.66 / −0.28 / −1.05 / −1.69; 7 N +1.11 / +0.19 / −0.62 / −1.61 / −2.45; 11 N +0.46 / −0.09 / −0.82 / −1.89 / −2.78 N.
- The tracking error is lowest at offset 0 in every cell: ctrl 1.47 / 1.50 / 1.50 N and instr 1.15 / 1.26 / 1.58 N at 3 / 7 / 11 N, rising to 2.0–3.0 N at ±2 N.
- Coverage stays at 0.95–1.00, except at 3 N with +2 N (ctrl 0.87, instr 0.90). There the policy presses ~1.4–1.7 N less, so it nears lift-off. Lift-off steps per rollout at 3 N go from 55 / 64 (offset 0) to 105 / 108 (+2 N), ctrl / instr.
- Force aborts: 0–1 of 40 per cell (1 in total for ctrl, 7 for instr), with no trend in the offset.

**Scenes and glitches.** Out per model × setpoint: 3–8 scenes, for an incomplete span or no contact in at least one of the 5 rollouts (`dropped`). Glitched rollouts: 15 of 600 per model (`n_glitch_rollouts`). All 15 are train #18, the §8 scene, which glitches in every rollout of both models and is already out as incomplete. So the glitch rule removes no further scene, and `with_glitches` is identical to `primary`.

**Interpretation (rule of 11a).**
- **Both perfect-F/T policies regulate the *measured* force in closed loop.** The slopes are −0.64 to −0.89, much closer to −1 than to 0. A reading 1 N too high makes the policy press 0.6–0.9 N less. A real sensor offset b therefore biases the load by about −0.8·b for either arm.
- **The arms are about equally sensitive.** The instrumented slope is clearly more negative only at 3 N (−0.15 [−0.21, −0.08]). At 7 and 11 N, and pooled, the difference is 0 within ±0.15. So the much larger open-loop F/T swap sensitivity of the instrumented model (14.0× vs 7.4×, §6) becomes at most a ~20% larger closed-loop response to a sensor offset, and only at the lowest setpoint.
- The 0-offset bias is −0.6 to −0.8 N at 7 and 11 N for both arms. This is the systematic under-pressing behind part of §5's tracking error. Shifting the fz reading by about −0.7 N would cancel it.

**Deviations from 11a:** none in the design or analysis. Notes:
- The first launch of the batch oversubscribed the CPU (85 threads per process, load 65 on 30 cores). The batch was stopped and resumed with the thread count capped at 2 (`OMP/MKL/OPENBLAS_NUM_THREADS=2`). Completed rows were kept and only the missing ones re-run (the same seeds; per-row determinism is as in §8).
- The dotted line in the figure is the 0-offset bias level (slope 0), not the setpoint.

## 12. Test B: mid-wipe plate-height step
### 12a. Design (fixed before any B rollout ran)
- **Manipulation:** at the §10 moment (first contact + 100 control steps = 10 s), the plate spring's reference position (`model.qpos_spring` of the plate's slide joint, i.e. the spring's anchor) moves by +1.5 mm (towards the tool, more press) or −1.5 mm along the plate normal, and stays there for the rest of the episode (`height_step_eval.py`).
  - The plate is not teleported: it moves under its own spring and damper.
  - The goal corners (the localisation of the plate at its original rest pose), the bumps and everything else stay as they were. The anchor is reset to 0 before every episode.
  - The policy's pose input is relative motion and carries no absolute height, so only F/T (and weakly the image) can signal the step.
  - Expected load jump with the tool held still: 1.5 mm × the series stiffness of the plate spring and the pad, i.e. ~1.5 N (foam) to ~4 N (glass).
- **Expert check (recoverability):** the scripted expert gets the same step on the same 40 scenes at 3 / 7 / 11 N, with its own no-step reference run in the same batch. The expert is deterministic: CPU only, DART noise seeded by the scene seed.
  - Smoke test (train #0 foam, test #0 glass, 7 N): an initial jump of +1.4 / +2.9 N, back to the reference level within ~0.3 s.
- **Policies:** `wf_100` and `wf_c_100`, at setpoints 3 / 7 / 11 N, ±1.5 mm, on the same 40 scenes and seeds as A. The no-step reference is A's 0 N-offset rollout of the same scene and setpoint, aligned at its own first contact + 100 steps.
- **Metrics per scene:** d(t) = load(step rollout) − load(reference), aligned at the step (`ab_analyze.py`).
  - err3: the mean of d over the 3 s after the step (signed).
  - Recovery time: from the initial jump (the extreme of the 3-step trailing mean of d in the step's direction within 1 s) until the smoothed d is back to ≤ 50% of it. Censored at the contact end; only counted when the jump is in the step's direction.
  - Residual: the mean load from step + 3 s to the contact end, minus the same window of the reference.
  - Pre: the mean of d over the 3 s *before* the step. This is the divergence of the pair without any step, i.e. the noise floor, since eval is not bit-reproducible.
  - Each metric is reported as mean and 95% bootstrap CI over scenes. The arm difference (instr − ctrl) is paired by scene.
- **Scene exclusion:** a scene is out if either rollout lacks the step moment or 3 s after it within contact. Glitch rule as in §8 (primary), plus the numbers with glitches included and the counts.
- **Pre-registered reading:**
  - If F/T reliance helps, the instrumented model recovers faster or more: smaller |err3|, smaller |residual| and a shorter recovery time (instr − ctrl CIs on the favourable side). This would be the mirror of A: more F/T feedback means better disturbance rejection *and* more sensitivity to sensor bias.
  - If the arms do not differ, the extra sensitivity seen in §6 has no practical effect on disturbance rejection.
  - A residual near the full jump means the policy does not compensate at all; near 0 means it compensates fully.

### 12b. Results
Source: `results/height_step/summary.json` (`ab_analyze.py`; `primary` = glitch scenes out, `with_glitches`), from `results/height_step/{wf_100,wf_c_100,expert_train,expert_test}.jsonl` (`height_step_eval.py`: 240 rollouts per policy, i.e. 40 scenes × 3 setpoints × ±1.5 mm, plus the expert's 360 including its no-step reference). The policy references are the 0 N-offset rows of `results/ft_offset/`. Figure: `report_figures/height_step.png` (`report_figures/scripts/height_step_plot.py`). Recovery is the median over scenes (`recovery_s_median`), with 0 censored scenes in every cell. Δ is the paired instr − ctrl difference, mean [95% CI] over scenes (`arm_difference`).

| Setpoint, step | Expert: jump / err3 / recovery / residual | ctrl: jump / err3 [CI] / recovery / residual [CI] (n) | instr: jump / err3 [CI] / recovery / residual [CI] (n) | Δ err3 | Δ recovery (s) | Δ residual |
|---|---|---|---|---|---|---|
| 3 N, +1.5 mm | +1.16 / +0.12 / 0.2 s / +0.00 | +1.86 / +0.96 [0.81, 1.11] / 1.0 s / +0.04 [−0.14, 0.19] (37) | +1.77 / +0.58 [0.49, 0.69] / 0.5 s / +0.10 [−0.08, 0.34] (36) | **−0.37 [−0.56, −0.17]** | **−0.71 [−0.94, −0.51]** | +0.07 [−0.18, 0.37] |
| 3 N, −1.5 mm | −1.15 / −0.13 / 0.2 s / +0.00 | −1.62 / −1.09 [−1.24, −0.95] / 1.4 s / −0.27 [−0.46, −0.08] (36) | −1.66 / −0.63 [−0.81, −0.48] / 0.6 s / +0.03 [−0.10, 0.20] (36) | **+0.42 [0.26, 0.56]** | **−0.72 [−1.10, −0.29]** | **+0.32 [0.04, 0.67]** |
| 7 N, +1.5 mm | +1.19 / +0.13 / 0.2 s / −0.00 | +2.11 / +0.64 [0.54, 0.75] / 0.6 s / +0.08 [−0.07, 0.25] (35) | +1.98 / +0.37 [0.26, 0.47] / 0.4 s / +0.02 [−0.13, 0.19] (37) | **−0.25 [−0.38, −0.12]** | **−0.32 [−0.61, −0.13]** | −0.10 [−0.34, 0.14] |
| 7 N, −1.5 mm | −1.22 / −0.13 / 0.2 s / −0.00 | −1.92 / −0.70 [−0.81, −0.58] / 0.9 s / +0.08 [−0.10, 0.31] (37) | −2.23 / −0.53 [−0.68, −0.40] / 0.5 s / −0.15 [−0.36, 0.06] (37) | +0.17 [−0.02, 0.35] | **−0.32 [−0.51, −0.13]** | −0.24 [−0.55, 0.04] |
| 11 N, +1.5 mm | +1.26 / +0.13 / 0.2 s / −0.00 | +1.89 / +0.38 [0.25, 0.49] / 0.5 s / −0.09 [−0.50, 0.29] (39) | +1.75 / +0.37 [0.28, 0.46] / 0.4 s / −0.01 [−0.35, 0.35] (37) | −0.02 [−0.15, 0.15] | **−0.17 [−0.32, −0.05]** | +0.04 [−0.47, 0.57] |
| 11 N, −1.5 mm | −1.24 / −0.13 / 0.2 s / −0.00 | −2.13 / −0.58 [−0.73, −0.47] / 0.5 s / +0.03 [−0.25, 0.31] (39) | −2.30 / −0.43 [−0.59, −0.28] / 0.5 s / −0.25 [−0.72, 0.20] (37) | +0.15 [−0.01, 0.32] | +0.01 [−0.09, 0.11] | −0.28 [−0.86, 0.30] |

Sign: for a +1.5 mm step a negative Δ err3 favours instr; for −1.5 mm a positive one does. Bold = CI excludes 0 (uncorrected). The n of the paired differences is 34–37.

- **Noise floor.** The mean of d over the 3 s before the step (`pre`) is −0.01 to +0.05 N for the policies and exactly 0 for the expert, which is deterministic. That is negligible next to the jumps of 1.6–2.3 N.
- **Jump.** Measured as the extreme of the 3-step mean within 1 s, it is 1.2 N for the expert, which is already pushing back within a step, and 1.6–2.3 N for the policies. All in-direction jumps count (`n_jump_in_direction` = n in every cell but one; instr, 11 N, +1.5 mm: 36 of 37).
- **Scenes and glitches.** Out: 1 scene for the expert and 1–5 per policy cell, for too short a contact after the step (`dropped.too_short`). Glitched rollouts: 6 of 240 per policy, and 9 of 360 for the expert including its reference rows (`n_glitch_rollouts` counts step rows only: 6). All are train #18, which is already out as too short, so `with_glitches` is identical to `primary`.

**Interpretation (rule of 12a).**
- **The step is recoverable, and both policies recover.** The expert is back within 0.2 s (err3 ±0.13 N, residual 0). Both policies also compensate fully: the residual from +3 s is 0 within its CI in 11 of 12 policy cells. The exception is ctrl at 3 N −1.5 mm, which is still −0.27 N low. But the policies are 2–7× slower than the expert: the median recovery is 0.4–1.4 s, against 0.2 s. That is of the order of the 0.8 s of queued actions per chunk (n_action_steps = 8, see §13).
- **The instrumented model rejects the disturbance faster.** Recovery is shorter in 5 of 6 cells (−0.17 to −0.72 s; the sixth, 11 N −1.5 mm, is +0.01 [−0.09, 0.11]). err3 is smaller at 3 N (both directions) and at 7 N +1.5 mm, with the other three cells' CIs including 0 on the favourable side. The advantage is largest at 3 N, where ctrl takes 1.0–1.4 s and instr 0.5–0.6 s, and it shrinks with the setpoint.
- **Together with test A:** the instrumented model's extra F/T reliance has a practical effect in closed loop. It rejects a real disturbance faster, at the cost of a ~20% stronger response to a sensor offset, and that cost appears only at 3 N (§11b). Only the perfect-F/T pair was tested, with 1 seed per arm, so whether this holds with a real sensor is open: the imperfect pair barely uses F/T (§6, §10).

**Deviations from 12a:** none. As in A, the batch was stopped once and resumed with the thread cap, keeping the completed rows. The expert's reference rows are its own no-step rollouts (deterministic, hence `pre` = 0); the policy references are A's 0-offset rows, as designed.

## 13. Re-planning every step (n_action_steps = 1)
Follow-up (Raman's go, 2026-11-18; brief `~/atlas_scratch/wipe_force_nas1_brief.md`). The policies track 3–9× worse than the expert's p90. The expert corrects its press every control step (0.1 s). The policies execute 8 of their 16 predicted actions open loop (`n_action_steps` 8), so they can react to force only every 0.8 s. Two questions: does re-planning every step reduce the tracking error, and does it change the instrumented vs control comparison? A more F/T-reliant policy may gain more from reading F/T 8× as often. With imperfect F/T it may instead pass more sensor noise into its actions.

### 13a. Design (fixed before any nas1 rollout ran)
- **Models:** the same 4 checkpoints (200K) as §5, with no retraining. The only change is `n_action_steps` = 1 at inference (`eval.py --n-action-steps 1` → `PolicyRunner(n_action_steps=1)`, which sets `config.n_action_steps`; the action queue and the chunk slice both read it). Horizon 16, `n_obs_steps` 2 and 10 inference steps are unchanged. The default stays 8, so `eval.py` without the flag behaves as before; rows now also record `n_action_steps`. With relative actions, the chunk's reference pose is now the current pose at every step.
- **Protocol:** identical to §5: 6 setpoints × 40 scenes, the same scene / F/T-error / policy-noise seeds, `--imperfect-ft` for the imp models, the same success rule and the same glitch handling (§8). Run names `wf_100_nas1` etc. → `results/eval/<run>_nas1.jsonl`. `analyze.py --suffix _nas1 --out results/analysis_nas1` → `results/analysis_nas1/summary.json`, the same format as `results/analysis/summary.json` (base run names as keys).
- **Comparisons:**
  1. Per model, nas1 − nas8 tracking error paired by scene, per setpoint and pooled, with mean and 95% bootstrap CI (`nas1_compare.py` → `results/analysis_nas1/nas1_vs_nas8.json`).
  2. The instr − ctrl paired difference at nas1, perfect and imperfect, as in §5a/§5d (`summary.json`, `pairs`).
  3. Success counts, with McNemar for nas1 vs nas8 per model and for instr vs ctrl at nas1.
  4. Lift-offs, first-contact peak ratio, aborts and glitches, because a diffusion policy that re-plans every step can switch modes between chunks (jitter).
- **Reading:**
  - A large drop in error means open-loop chunking explains much of the gap to the expert.
  - Little change means the gap comes from what the policy cannot know (the hidden bump feed-forward, the expert's integral term).
  - nas1 vs nas8 differences include the run-to-run noise (§8), so everything is paired by scene.
- **Figures:**
  - `report_figures/tracking_error_per_setpoint_nas1.png`: the same as `tracking_error_per_setpoint.png`, on the same y range (widened only if nas1 needs it).
  - `tracking_error_per_setpoint_vs_base_nas1.png`: nas8 faded with nas1 overlaid.
  - `paired_diff_imperfect_nas1.png` and `paired_diff_perfect_nas1.png`, made with `report_figures/scripts/paired_diff_imperfect.py` (copied from `~/atlas_scratch/`, plus an optional `perfect` argument).
- **Runtime:** measured first. One nas1 rollout (7 N, full 55 s timeout) took ~80 s while A/B were running, ~3× a nas8 rollout. A/B already used 68% of the GPU, so nas1 runs after A/B, not alongside them.

### 13b. Results
Sources:
- Rollouts: `results/eval/{wf_100,wf_c_100,wf_imp_100,wf_imp_c_100}_nas1.jsonl` (`eval.py --n-action-steps 1`, 240 rollouts per model, every row `n_action_steps` = 1). Run as 8 processes (model × split, merged train then test).
- Analysis: `results/analysis_nas1/summary.json` and `per_split.json` (`analyze.py --suffix _nas1`), and `results/analysis_nas1/nas1_vs_nas8.json` (`nas1_compare.py`). The nas8 numbers are §5's (`results/eval/<run>.jsonl`, `results/analysis/summary.json`).
- Figures: `report_figures/tracking_error_per_setpoint_nas1.png`, `tracking_error_per_setpoint_vs_base_nas1.png`, `paired_diff_imperfect_nas1.png`, `paired_diff_perfect_nas1.png`, plus `achieved_vs_commanded_nas1.png` and `tracking_error_spread_and_paired_diff_nas1.png` from `analyze.py`.

**1. Tracking error, nas1 − nas8, paired by scene** (N, mean [95% CI]; `nas1_vs_nas8.json`, `diff_mean` / `diff_ci`; glitched pairs dropped):

| Model | 3 N | 5 N | 7 N | 9 N | 11 N | 16 N | pooled (nas8 → nas1) |
|---|---|---|---|---|---|---|---|
| ctrl, perfect | **−0.40 [−0.75, −0.04]** | −0.13 [−0.62, 0.38] | +0.36 [−0.26, 1.02] | +0.43 [−0.31, 1.22] | **+1.45 [0.60, 2.44]** | +0.66 [−0.50, 2.02] | **+0.37 [0.05, 0.71]** (1.92 → 2.29, n = 221) |
| instr, perfect | **−0.39 [−0.67, −0.12]** | +0.20 [−0.08, 0.53] | −0.18 [−0.63, 0.16] | +0.51 [−0.07, 1.21] | +0.09 [−1.05, 1.22] | −0.25 [−1.14, 0.92] | −0.01 [−0.29, 0.29] (1.79 → 1.78, n = 226) |
| ctrl, imperfect | **−1.50 [−2.17, −0.92]** | **−0.93 [−1.55, −0.36]** | −0.61 [−1.37, 0.15] | −0.06 [−0.74, 0.68] | −0.18 [−1.08, 0.66] | +0.77 [−0.10, 1.64] | **−0.47 [−0.78, −0.16]** (3.58 → 3.10, n = 205) |
| instr, imperfect | **−0.96 [−1.36, −0.57]** | **−1.04 [−1.56, −0.53]** | −0.43 [−1.04, 0.23] | +0.50 [−0.13, 1.14] | +0.24 [−0.67, 1.13] | **+2.20 [0.74, 3.67]** | +0.06 [−0.30, 0.43] (4.05 → 4.11, n = 223) |

- Re-planning every step does **not** close the gap to the expert. Every model stays at 2–10× the expert's p90 at every setpoint (figure).
- The error falls only at the low setpoints. At 3 N it drops for all 4 models (−0.4 N perfect, −1.0 to −1.5 N imperfect), and at 5 N for the imperfect pair.
- **Imperfect pair, low setpoints:** most of that gain is the removal of their over-press. The mean load at 3 N drops from 5.44 to 3.62 N (ctrl) and from 4.82 to 3.78 N (instr) (`ordering.mean_load_per_setpoint`).
- **High setpoints:** the error rises or stays the same.
  - The perfect pair presses less (ctrl at 11 N: 10.26 → 9.37 N).
  - `wf_imp_c_100` loses its high-force range: its mean load is 9.54 N at 11 N and 8.65 N at 16 N (nas8: 11.18 / 16.86 N). The ordering breaks for it: Spearman ρ 0.77 and slope 0.44, against 1.00 / 0.96 at nas8. The other 3 models keep ρ = 1.00, with slopes 0.80 / 0.94 / 0.72.

**2. Instr − ctrl at nas1** (`summary.json`, `pairs`; figures `paired_diff_{perfect,imperfect}_nas1.png`), with nas8 (§5) in brackets:
- **Perfect F/T:**

  | | 3 N | 5 N | 7 N | 9 N | 11 N | 16 N |
  |---|---|---|---|---|---|---|
  | nas1 | −0.20 [−0.50, 0.10] | +0.37 [−0.12, 0.82] | **−0.82 [−1.50, −0.22]** | −0.24 [−0.95, 0.45] | −0.73 [−1.77, 0.28] | **−1.48 [−2.50, −0.49]** |
  | nas8 | −0.21 | +0.04 | −0.22 | −0.24 | +0.62 | −0.26 |

  The instrumented arm is better at 7 and 16 N, with the CIs excluding 0 (uncorrected). This is mostly because the control gets worse at nas1 (comparison 1), not because the instrumented arm improves.
- **Imperfect F/T:**

  | | 3 N | 5 N | 7 N | 9 N | 11 N | 16 N |
  |---|---|---|---|---|---|---|
  | nas1 | +0.21 [−0.15, 0.61] | +0.24 [−0.07, 0.60] | +0.10 [−0.33, 0.57] | **+1.43 [0.81, 2.06]** | +0.51 [−0.28, 1.44] | **+3.31 [2.19, 4.51]** |
  | nas8 | −0.31 | +0.40 | +0.19 | +0.91 | −0.02 | +1.68 |

  The same two setpoints as at nas8 come out worse for the instrumented arm, and at nas1 by more.

**3. Success** (`nas1_vs_nas8.json`, `mcnemar` / `nas1`; `summary.json`, `pairs.*.mcnemar`):
- **Perfect pair:** success roughly halves. ctrl 23 → 11 of 240 (nas8-only 20, nas1-only 8, McNemar p = 0.036). instr 29 → 10 (25 vs 6, p = 0.0009). At nas1, instr vs ctrl is 10 vs 11 (discordant 7 vs 8, p = 1.0).
- **Imperfect pair:** 0 at both nas1 and nas8.
- **Why success falls:** the rule needs coverage ≥ 90%, and coverage falls (ctrl 0.93 → 0.85, instr 0.93 → 0.86) as lift-offs rise. Only at 3 N does success not fall (0 → 2 ctrl, 4 → 2 instr).

**4. Side effects** (`nas1_vs_nas8.json`, `nas8` / `nas1`, all 240 rollouts per model). Each cell is nas8 → nas1.

| Model | Rollouts with any lift-off | Lift-off steps per rollout | First-contact peak / setpoint (median) | Aborts | Glitches | No contact |
|---|---|---|---|---|---|---|
| ctrl, perfect | 100 → 179 | 34.8 → 57.9 | 1.36 → 1.13 | 1 → 2 | 6 → 19 | 11 → 26 |
| instr, perfect | 115 → 163 | 34.9 → 42.4 | 1.31 → 1.16 | 2 → 0 | 9 → 11 | 11 → 18 |
| ctrl, imperfect | 89 → 209 | 28.2 → 67.7 | 1.55 → 1.46 | 3 → 2 | 6 → 35 | 6 → 9 |
| instr, imperfect | 108 → 200 | 38.2 → 61.9 | 1.70 → 1.70 | 8 → 2 | 8 → 15 | 7 → 15 |

- **Lift-offs:** nas1 roughly doubles the rollouts with a lift-off for every model. This is the jitter the design anticipated: per-step re-sampling switches the predicted press between steps, and the tool loses contact more often.
- **First-contact overshoot:** smaller for 3 of 4 models, since they can now brake within one step.
- **Aborts:** at most 2 per model.
- **Glitches:** they rise, most for `wf_imp_100`. Excluding train #18 (6 per model in both runs), 49 of the 56 nas1 glitches have a load below −1 N, and 47 a load beyond ±100 N, the same MuJoCo blow-up as §8's (`results/eval/*_nas1.jsonl`, `loads`). The other 7 are the wrist rule. So they are real physics instabilities, which the jerkier tool motion triggers more often, not the rule firing on jitter.
- **Effect on the comparisons:** as in §8, glitched rollouts count as failures and their pairs drop out of the force statistics. That is why the pooled n in comparison 1 is 205–226 of 240.

**Interpretation (rule of 13a).**
- **Open-loop chunking does not explain the gap to the expert.** Re-planning every step lowers the error only at 3–5 N, and mostly for the imperfect pair, which then over-presses less there. Elsewhere it changes nothing or makes things worse.
- The cost is jitter: twice as many rollouts lift off, coverage and success fall (perfect pair 23 / 29 → 11 / 10 of 240), and glitches become more frequent. So the gap comes mostly from what the policy does not model (the expert's per-step integral correction and bump feed-forward, §13a), not from reading F/T too rarely.
- **Arm comparison:** re-planning does not help the instrumented arm's tracking error. At nas1 it is better than the control at 7 and 16 N only because the control degrades more. With imperfect F/T the instrumented arm is worse at 9 and 16 N at both nas1 and nas8, and loses its high-force range at nas1.
- **Practical setting:** n_action_steps = 8 stays the better choice for these checkpoints. Test B's recovery times (§12b) are not re-measured here.

**Deviations from 13a:**
- None in the design.
- Runtime: the 8 processes together took 6.2 h (19:14–01:26) on the GPU at 100%, longer than the ~2–3 h estimate.
- The per-split part files were merged into `results/eval/<run>_nas1.jsonl` and then deleted. They had 120 rows each, with no duplicate (split, setpoint, rollout).
