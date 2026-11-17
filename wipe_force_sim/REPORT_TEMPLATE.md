# Report: force-conditioned wiping, sim pilot

> Template. The worker replaces every `{{…}}`. Leave nothing out: write `not run` or `n/a`, with the reason.
> Every number names its source file (`otter:path`) and the commit of `~/robot-imitation-glue-plugs`.
> Plan: [[wipe-force-conditioning-pilot]]. List any deviation from the plan in §8.

- **Date range:** {{start}} – {{end}}
- **Code:** `otter:~/robot-imitation-glue-plugs/wipe_force_sim/` @ {{commit}}
- **Answers in one line each:**
  - Q1 (follows the command?): {{yes / partly / no + key number}}
  - Q2 (instrumented better or more F/T-driven?): {{…}}
  - Q3 (descriptive: per-rollout spread and paired arm difference): {{…}}
  - Gate A (expert holds all setpoints?): {{…}}

## 1. Changes from the fixed-band sim
| What                                              | Old                    | New                           | Why |
| ------------------------------------------------- | ---------------------- | ----------------------------- | --- |
| Expert force target                               | 10–14 N                | {{…}}                         |     |
| `CONTACT_LOAD` / `CONTACT_N` / coverage threshold | 2.0 / 1.0 / {{…}} N    | {{…}}                         |     |
| PI gains                                          | 5e-5 m/N, 4e-4 m/(N·s) | {{…}}                         |     |
| Abort rule / glitch rule                          | 30 N / 2·load + 10 N   | {{…}}                         |     |
| Command input                                     | none                   | {{key, shape, normalisation}} |     |
| Other                                             |                        | {{…}}                         |     |

## 2. Gate A: expert check
Source: {{path}}. 6 setpoints × 6 materials × 3 scenes.

| Setpoint (N) | Role    | Tracking error mean ± sd (N) | Tracking error p90 (N) = success reference | Coverage (%) | Lift-offs | Aborts | Load sd in contact (N) |
| ------------ | ------- | ---------------------------- | ------------------------------------------ | ------------ | --------- | ------ | ---------------------- |
| 3            | train   |                              |                                            |              |           |        |                        |
| 5            | interp. |                              |                                            |              |           |        |                        |
| 7            | train   |                              |                                            |              |           |        |                        |
| 9            | interp. |                              |                                            |              |           |        |                        |
| 11           | train   |                              |                                            |              |           |        |                        |
| 16           | extrap. |                              |                                            |              |           |        |                        |

Per material (worst setpoint): {{table or n/a}}
18 rollouts per setpoint = 6 materials × 3 scenes. The p90 column is the success reference for the policies (plan §4).
Decision taken at the gate (by Raman): {{…}}
![[expert_tracking_per_setpoint.png]]
*Expert, per setpoint: tracking error, one dot per rollout, with mean ± sd and the p90 reference marked.*

Wrist view check: ![[wrist_view_sim_vs_real_plug.png]]
**F/T error model** (fitted on {{bottle data path}}): residual bias {{…}}, drift {{…}}, noise sd {{…}}, lag {{…}}.
![[ft_error_model_real_vs_sim.png]]
![[expert_force_vs_setpoint.png]]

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
- {{…}}

## 9. Files
| What | Path |
|---|---|
| Code | |
| Dataset | |
| Checkpoints | |
| Eval results | |
| Figures + scripts | |
