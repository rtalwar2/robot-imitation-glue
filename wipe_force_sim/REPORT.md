# Report: force-conditioned wiping, sim pilot

> Template. The worker replaces every `{{…}}`. Leave nothing out: write `not run` or `n/a`, with the reason.
> Every number names its source file (`otter:path`) and the commit of `~/robot-imitation-glue-plugs`.
> Plan: [[wipe-force-conditioning-pilot]]. List any deviation from the plan in §8.

- **Date range:** 2026-11-17 – {{end}}
- **Code:** `otter:~/robot-imitation-glue-plugs/wipe_force_sim/` @ {{commit}} (Gate A: 90a175a)
- **Answers in one line each:**
  - Q1 (follows the command?): {{yes / partly / no + key number}}
  - Q2 (instrumented better or more F/T-driven?): {{…}}
  - Q3 (descriptive: per-rollout spread and paired arm difference): {{…}}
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
Source: {{path}}.
- Episodes kept / collected: {{…}}. Glitched: {{n and why}}.
- Per setpoint × material counts: {{table}}
- Normalisation ranges (state F/T, command, action, load target): {{…}}. Any range stretched by outliers? {{…}}
- Input check, R² of the load from: perfect F/T {{…}}, imperfect F/T {{…}}, image {{…}}, pose+goal {{…}}, command {{…}}
- **Demo videos** (one per training setpoint, same scene; made with `make_video.py`): {{otter paths to the .mp4 files}}. Videos stay on otter (Atlas keeps no videos); embed a still instead:
![[demo_keyframes_per_setpoint.png]]
*One demo per training setpoint (3, 7, 11 N) on the same scene: 4 keyframes each (approach, first contact, mid-wipe over a bump, end) plus the load trace with the setpoint line.*
## 4. Training
| Run | Arm                         | Demos | Seed | Steps | GPULab job | Final loss | Checkpoint path |
| --- | --------------------------- | ----- | ---- | ----- | ---------- | ---------- | --------------- |
|     | control, perfect F/T        | 100   | 2025 | 200K  |            |            |                 |
|     | instrumented, perfect F/T   | 100   | 2025 | 200K  |            |            |                 |
|     | control, imperfect F/T      | 100   | 2025 | 200K  |            |            |                 |
|     | instrumented, imperfect F/T | 100   | 2025 | 200K  |            |            |                 |

## 5. Results: force tracking
Source: {{eval jsonl paths}}. 20 rollouts per setpoint and split; scenes paired across arms.

**5a. Tracking error per setpoint (mean |load − setpoint| over contact steps, N, [95% bootstrap CI over scenes]), both material splits pooled; per split in {{appendix file}}**
| Setpoint | Role | Ctrl, perfect | Instr, perfect | Instr − ctrl, perfect [CI] | Ctrl, imperfect | Instr, imperfect | Instr − ctrl, imperfect [CI] |
|---|---|---|---|---|---|---|---|
| 3 | train | | | | | | |
| 5 | interp. | | | | | | |
| 7 | train | | | | | | |
| 9 | interp. | | | | | | |
| 11 | train | | | | | | |
| 16 | extrap. | | | | | | |

**5b. Coverage, success (vs the expert's p90 reference), aborts** (per setpoint × arm, counts out of n): {{table}}
McNemar on success, pooled over setpoints: discordant {{a}} vs {{b}}, p = {{…}}

**5c. Ordering:** mean achieved force vs command; Spearman ρ and slope per model: {{4 rows}}
![[achieved_vs_commanded.png]]
*Achieved mean contact force vs commanded, 4 models; diagonal = perfect tracking; interpolation and extrapolation setpoints marked.*

![[tracking_error_per_setpoint.png]]

**Key video (the one video in Atlas):** ![[rollouts_4models_3N.mp4]]
*The same scene at 3 N, the hardest setpoint, 2 × 2 grid of the 4 models (control / instrumented × perfect / imperfect F/T), with each model's load trace and the setpoint line under its view. mp4, ≤ 5 MB.*

**Other rollout videos (on otter):** the same scene for all 4 models at 9 N (interpolation) and 16 N (extrapolation), plus the worst-tracking rollout per model: {{otter paths}}.
![[rollout_load_traces.png]]
*Load over time for those rollouts: 4 models on the same scene, with the setpoint line.*

**5d. Spread and arm difference (Q3, descriptive)**
| Setpoint | F/T | sd of tracking error across rollouts, ctrl / instr (N) | Paired diff instr − ctrl, mean ± sd (N) | Effect size (mean / sd of diff) | Paired rollouts for 80% power (α = 0.05) |
|---|---|---|---|---|---|
| {{each setpoint}} | perfect / imperfect | | | | |

![[tracking_error_spread_and_paired_diff.png]]
*Left: per-rollout tracking error, one dot per rollout, per setpoint × model. Right: paired instrumented − control differences per scene, with mean and 95% CI. 1 seed: rollout variation only, not seed variation; indicative, not a plan for the real experiment.*

## 6. Results: input use (swap test)
Source: {{path}}. Contact frames of the 100-demo set (contact = {{threshold}}), × run-to-run noise.

| Run | pose | F/T | corners | image | command |
|---|---|---|---|---|---|
| control, perfect | | | | | |
| instrumented, perfect | | | | | |
| control, imperfect | | | | | |
| instrumented, imperfect | | | | | |

Reference (fixed-band sim, 200 demos): F/T swap instrumented 14.5–21.3× vs control 2.1–2.5×.
Force response (mm/N, + = backs off when pressed harder): {{4 values}}
![[ft_swap_4models.png]]

## 7. What this means for the real wiping experiment
- Trackable force range and setpoints to use: {{…}}
- Primary metric and the effect size seen: {{…}} (see 5d; indicative only)
- Conditioning design to carry over: {{…}}
- What the sim could *not* tell us: {{…}}

## 8. Deviations from the plan, problems, open questions
- **Expert approach bug, fixed** (also present in the fixed-band sim). The expert computes its label from the measured pose, and the measured pose already contains the DART noise. The OU noise therefore integrates during the approach, and on a tilted plate the cloth could hit the plate before the descent: in a tuning run (glass, seed 5000, 24° tilt) it touched for 6 steps at up to 5 N. The executed approach target is now kept ≥ 1 cm above the bumpy surface (`wipe_expert.APPROACH_MIN_GAP`). The clean labels are unchanged.
- **PI gains retuned beyond the plan's expectation.** With KP 1e-4 and KI 4e-3, the expert's fluctuation is 0.4–1.2 N, not the ~2 N of PLAN §4/§5. The 2 N steps between setpoints are now 2–5× the fluctuation. The p90 success references are 0.39–1.02 N (§2).
- **Metric definitions made explicit** (`metrics.py`, fixed before any policy runs). The contact span runs from the first to the last step with load ≥ 0.5 N; dips inside it count as lift-offs and stay in the tracking error. The steady load sd excludes the initial ramp.
- **Glitch rule:** the 40 N floor is dropped (§1).
- **F/T model choices:** (1) the sim zeroes the sensor at a vertical home pose; the plan did not say where. (2) The torque orientation term uses a lever arm, because a free fit was ill-conditioned. (3) Drift is fitted from free air before vs after contact, so it may include hysteresis after the contact. (4) Lag is not modelled because it cannot be identified.
- Gate A reuses the old `check_expert.py` scene seeds (1000·m + k). The gains were tuned on other seeds (1000·m + 50..51).
- `MUJOCO_LOG.TXT` has 2 "simulation is unstable" warnings. Both come from the old-gains reference run at 16 N (the glitches above), none from the new expert.

## 9. Files
| What | Path |
|---|---|
| Code | `otter:~/robot-imitation-glue-plugs/wipe_force_sim/` (`wipe_env.py`, `wipe_expert.py`, `metrics.py`, `gate_a.py`, `ft_error_model.py`, `ft_noise.py`) |
| Gate A | `results/gate_a/` (final expert), `results/gate_a_old_gains/` (old constants, reference), `results/gate_a_kp4e-4/` (KP 4e-4, superseded by KP 1e-4) |
| F/T error model | `results/ft_error_model/ft_error_model.json`, `fit_details.json` |
| Dataset | |
| Checkpoints | |
| Eval results | |
| Figures + scripts | `report_figures/*.png`, `report_figures/scripts/` (`gate_a_plots.py`, `ft_error_model_plot.py`, `wrist_view_plot.py`) |
