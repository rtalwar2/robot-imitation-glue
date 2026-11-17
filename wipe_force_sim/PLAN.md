# Plan: force-conditioned wiping, sim pilot

- **Status:** AGREED v4 (2026-11-17). Worker started 2026-11-17 in tmux on otter (`wipe_force_pilot`); its copy lives at `otter:~/robot-imitation-glue-plugs/wipe_force_sim/PLAN.md`.
- **Owner:** Raman. **Worker:** a Claude session in tmux on otter, in `~/robot-imitation-glue-plugs`.
- **Feeds:** the real wiping experiment ([[2026-11-17-francis]], F-2026-11-17-05 and -07). This is a *preliminary* sim experiment: hand-built, not calibrated on real demos, so it is not part of the real2sim2real paper.
- **Report:** the worker fills a copy of `wipe-force-conditioning-pilot-report.md` (template in this folder) at `otter:~/robot-imitation-glue-plugs/wipe_force_sim/REPORT.md`, and nothing else counts as a result. Gate reports go into the same file, section by section. Videos stay on otter and are linked by path, except one key video for Atlas (≤ 5 MB mp4: the 4 models side by side on the same scene at 3 N, with load traces). The report embeds stills and load traces for the rest.

## 1. Why, and what it decides
Real wiping will condition the policy on the force the user wants: a light touch for a painting, more force for a dried stain. Before building the rig, the pilot answers:

| #   | Question                                                                                                                                                                                         | Decides                                                                                                                                      |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Q1  | Can a Diffusion Policy trained on 100 demos follow a commanded force: hit the trained setpoints, keep their order, and interpolate to held-out setpoints?                                        | Go / redesign of the conditioning before the real campaign                                                                                   |
| Q2  | Does the instrumented arm (load-cell auxiliary target) track force better than the control, per setpoint (trained, interpolated, extrapolated)? And does it use F/T more (swap test, as in the fixed-band sim)?       | Whether force tracking is the task-quality outcome for the RA-L paper                                                                        |
| Q3  | (Descriptive) How large are the per-rollout spread of tracking error and the paired arm difference, per setpoint and F/T version? Computed from the Q1/Q2 evaluation, no extra runs; one figure. | Nothing for the real experiment: the sim's spread does not transfer, and 1 seed omits seed-to-seed variation. Reported as an indication only |

Before any of this, Gate A (§7) checks that the scripted expert can hold every setpoint with the changed constants (lowest descent load, PI gains), and gives the reference tracking error per setpoint that defines policy success (§4). That is a sanity check, not a question of the pilot.

It can **not** decide the minimum number of real episodes. The sim's contact physics are idealised, and even its "imperfect" F/T is only a model of the real sensor.

## 2. What carries over from the fixed-band wiping sim
Source: `otter:~/robot-imitation-glue/wipe_sim_experiment/` (README, `wipe_env.py`, `wipe_expert.py`, `eval.py`, `force_sensitivity.py`). Results are in [[sim-tasks]] §1.

- **Same:** the plate (tilt, yaw, position), bumps (2–5 mm), cloth and pad, stiff mocap arm, relative actions, snake expert with PI on the load cell, DP config from `bottle_generic_100.json` (ResNet-18, AdamW, batch 32, 200K steps) **without audio** (the sim has no audio; same as the fixed-band runs), paired seeded evaluation, and the input-swap test.
- **Changed:**
  - The expert's force target comes from the setpoint list instead of 10–14 N.
  - A new policy input: the commanded force, a scalar, constant per episode, appended to `observation.state` (decided 2026-11-17).
  - Force quality is judged against the expert's own tracking error per setpoint (§4) instead of a fixed 8–16 N band.
  - The swap test also swaps the commanded force.
  - **Policy inputs follow the newest plug policies** (`otter:~/robot-imitation-glue-plugs`, `eval_plug_policy.py` / `prepare_dataset --state relative_eef`, `dp_seat_wrist_scene_sim50`), see §2a.

### 2a. Policy inputs and outputs (2 observation steps, t−1 and t)
| Input | Size | Source / convention |
|---|---|---|
| Wrist image | 320 × 180 RGB | **Newest plug hand-eye pose**, `robot_imitation_glue/ur5station/plugs/camera_pose_left_wrist.json` (commit 016f256, 2026-11-05): camera in the TCP frame at x 0.1 cm, y −6.2 cm, z −14.9 cm, roll −5.0°, pitch −0.9°, yaw 0.4° (OpenCV axes), so the camera is centred over the gripper. Intrinsics as `plug_twin/camera.py`: fx = fy = 931/4 px, principal point at the centre. Replaces the old wiping camera (x offset 3.4 cm, 160 × 120). |
| `observation.state` (28) · tool pose | 9 | As the plug `relative_eef` state: the previous control step's tool pose expressed in the current tool frame, xyz + rot6d (`relative_rot6d_pose`). |
| · wrist F/T | 6 | In the tool frame (the plug `wrench_corrected` slot). Perfect, or with the real-sensor error model. |
| · area corners | 12 | The 4 corners in the tool frame, with the localisation error as before (the wiping counterpart of the plug `hole_in_tcp`). |
| · commanded force | 1 | The setpoint in N, constant per episode. |
| `observation.eef_pose` | 9 | Absolute tool pose (xyz, rot6d): only the reference for the relative actions, as in the plug policies. Not a policy input. |

- No audio, no scene camera (decided 2026-11-17), no gripper width (the cloth is fixed under the fingertips).
- **Output:** relative tool-pose chunk (xyz + rot6d = 9 per step; horizon 16, 8 executed), as the plug UMI actions without the gripper. Instrumented: + 1 load channel per step, dropped at run time.
- The wiping sim's tool frame and the plug TCP frame differ (the old wiping camera had z = +12.5 cm in its tool frame, the plug camera −14.9 cm in the TCP frame). Convert carefully, and at Gate A show one rendered wrist image next to a real plug wrist image to confirm the view.
- **Area:** fixed size, 20 × 12 cm (`AREA_HALF`), as before. Its pose (tilt, yaw, position), the bumps and the corner noise are randomised per episode. Keep it fixed: the single snake pattern and the 1 cm coverage cells assume it.
- **Lessons that must be kept:**
  - Physics glitches (loads of −563 N to 8.7 kN) stretched the MIN_MAX normalisation and made F/T and the auxiliary target inert. Drop glitched demos, and check the normalisation stats before training.
  - One fixed snake pattern, so that the position along the wipe is observable.

## 3. Design
- **Setpoints** (2 N steps, matching the sim's load fluctuation of about 2 N, see §5; decided 2026-11-17):
  - Train: 3, 7 and 11 N.
  - Evaluation only, interpolation (inside the trained range): 5 and 9 N.
  - Evaluation only, extrapolation (out of distribution): 16 N.
  - 11 N lies in the old expert's 10–14 N range, so the top of the range is known to work. 3 N is the risky end (lift-off); Gate A decides.
- **Demos:** 100 in total, so 34 / 33 / 33 per training setpoint. The setpoint is fixed for the whole episode. Assign setpoints balanced over the 4 train materials (not random), so no setpoint gets an easier material mix.
- **Materials:** keep them as before: hidden-parameter randomisation of the contact (a form of domain randomisation). Each material sets the plate spring (1.5–30 N/mm) and the cloth friction (0.3–1.0); all look identical. Through the 3 N/mm pad the effective stiffness only spans 1.0–2.7 N/mm, so the press depth for a given force varies about 2.7× (3 N: about 3 mm on foam, 1.1 mm on glass); friction changes the lateral drag the wrist F/T sees, not the load. The policy can only tell the material through contact (F/T), which is what makes force feedback useful. Train on foam, rubber, cork and wood; test on felt and glass. They are not a design factor, so results per material are only descriptive. Reason: in the fixed-band sim no material separated the arms (§5 below). Glass (30 N/mm, slippery) is the stiffest test material; at 3 N it is the most likely to lift off.
- **Arms (2 × 2 = 4 models):** control vs instrumented (load cell as an auxiliary target) × perfect vs imperfect wrist F/T. All get the commanded force as input. 1 training seed (2025). 100 demos only, no data levels for now (decided 2026-11-17).
- **Imperfect F/T:**
  - Fit an error model to the real UR5 wrist F/T in the bottle **evaluation rollouts** (`otter:~/robot-imitation-glue/datasets/bottle_experiment/eval/eval_bottle_*`, columns `ft` and `ft_bias`; observation F/T = `ft − ft_bias`). These were recorded after the collector fix, with the sensor zeroed per episode (`ft_bias` about 0.0–0.8 N).
  - Do **not** use the expert demos (`bottle_opening_train_plus_bottle_opening_train_recovery`): their `ft_bias` is not a zero reference (no `zeroFtSensor`; `ft − ft_bias` reads about 11 N in free air on the first frame).
  - Fit on free-air segments (before first contact and after lift-off): the residual offset at the start of an episode (for example, −4.1 N Fz on the first frame of one sticker rollout), its drift over an episode, the noise sd, and any dependence on tool orientation (gravity or payload error; the wiping plate tilts up to 30°).
  - Limitation: the bottle has no reference force in contact, so errors that only appear under load (scale, cross-talk) cannot be fitted. Leave them out and say so.
  - Apply it to the F/T in `observation.state`, in the demos (the same 100 episodes, error seeded per episode) and during evaluation.
  - The load cell (the auxiliary target) stays exact. That is the point: it now carries information the inputs lack.
- **Evaluation:**
  - 6 setpoints × 20 rollouts × 2 splits (train materials, test materials) = 240 rollouts per model, 960 in total (about 40 min per model at the old rate).
  - Scenes are seeded identically across arms and setpoints.
  - Timeout, abort and end rules as in `eval.py`.

## 4. Metrics, fixed before any policy runs
- **Primary:** force-tracking error, the mean of |load − setpoint| over contact steps, per rollout, reported per setpoint.
- **No force band.** Success uses the expert as the reference instead of a chosen tolerance: the sim's load fluctuates about 2 N even under the expert, so any fixed band would mostly measure that fluctuation.
  - For reference: in the 200 fixed-band demos (expert at about 11 N), 25% of contact steps lie within ± 0.5 N of the episode mean, 46% within ± 1 N and 74% within ± 2 N (sd 2.1 N).
- **Coverage:** the wiped fraction, where a cell counts if loaded contact reaches it. The "loaded" threshold must be below the lowest setpoint minus its fluctuation; for example 0.5 N.
- **Success:** coverage ≥ 90%, no abort (30 N, the damage limit), and tracking error ≤ the expert's 90th-percentile tracking error at that setpoint (from Gate A, 18 expert rollouts per setpoint). So a policy rollout succeeds when it tracks the force about as well as the expert does. Report the peak load as a multiple of the setpoint as well.
- **Ordering:** whether the mean achieved force rises with the commanded force (Spearman over the 6 setpoints, per model). Also report the slope of achieved vs commanded force.
- **F/T use:** the swap test (pose, F/T, corners, image, commanded force), in multiples of run-to-run noise, on contact frames (load > 0.5 N) of the 100-demo set. Each model is tested with the F/T version it was trained on. The command swap replaces the setpoint by one of the other two training setpoints.
- **Arm comparison:** paired per scene. Differences in tracking error get a bootstrap CI over scenes, and success gets McNemar.
  - With 1 seed, these CIs cover the rollout noise of these particular models, not seed-to-seed variation. A small outcome difference cannot be attributed to the arm.
  - A large swap-test gap can be. In the fixed-band sim the F/T-swap ranges of the two arms never overlapped at any data size (25–200 demos, 3 seeds each). The smallest instrumented value was 2.1× the largest control value at 25 demos and 5.8× at 200 (per seed at 200: 6.9–8.5×). Compare against that.

## 5. Reference: results of the earlier fixed-band wiping sim (that experiment used 200 demos and 3 seeds per arm; this pilot uses 100 demos and 1 seed)
- Success instrumented vs control: 247/300 vs 239/300, McNemar p = 0.37. In band about 0.78 in both arms. Force aborts about 1%.
- **Materials:** pooled success per material, control vs instrumented: cork 35/39 vs 39/39, felt 48/66 vs 52/66, foam 12/15 vs 15/15, glass 67/84 vs 67/84, rubber 43/51 vs 42/51, wood 34/45 vs 32/45. No material separates the arms. Wood and felt are the hardest (about 71–79%). The pad (3 N/mm) in series with the plate keeps the effective stiffness within 1.0–2.7 N/mm across materials, which is probably why the material matters little (Atlas reasoning, not tested).
- **F/T use:** instrumented 14.5–21.3× vs control 2.1–2.5× run-to-run noise (200 demos). Over the data-size curve: control 2.1–6.8×, instrumented 14.3–31.6×.
- **Physics:** in the 200 demos the 10 Hz load fluctuates with sd 2.1 N around the episode mean (expert at about 11 N; Atlas check 2026-11-17 on `datasets/wipe_sim/wipe_train_200`). It comes from height errors over the bumps × contact stiffness, so it does not shrink with the setpoint. At 3 N it can lift the cloth off.
- **Expert check (old):** 71–93% of contact steps in the 8–16 N band (`outputs/wipe_sim/expert/check.jsonl`).

## 6. Hard-coded values that break at low force (the worker must change them)
- `wipe_expert.py`: `CONTACT_LOAD = 2.0` (the descent stops at 2 N, too close to the 3 N setpoint), and PI gains tuned for about 12 N.
- `eval.py`: `CONTACT_N = 1.0` (with a 2 N fluctuation, a 3 N rollout often dips below it).
- `force_sensitivity.py`: contact frames chosen as load > 1 N; it also needs the command swap and the imperfect-F/T path.
- `wipe_env.py`: `FORCE_BAND`, `FORCE_ABORT`, the coverage contact threshold, the glitch rule `2·load + 10 N`.

## 7. Steps and gates
The worker stops and reports at each gate. Raman says go.

1. **Set-up.** Copy the wiping sim into `~/robot-imitation-glue-plugs/wipe_force_sim/`; the original stays untouched. Make the changes in §2 and §6.
2. **F/T error model.** Fit it on the real bottle F/T data and report the parameters and one plot of real vs simulated error.
3. **Gate A, expert check.** All 6 setpoints × 6 materials × 3 scenes (108 runs). Report per setpoint: the expert's tracking error (mean, sd and 90th percentile, which becomes the success reference), coverage, lift-offs and aborts. Also report the F/T error model (step 2) and one rendered wrist image next to a real plug wrist image.
   - If the expert cannot hold 3 N (for example, a mean tracking error above 1.5 N, or lift-off in more than 2 of 18 rollouts), propose a fix: a softer pad (fewer N per mm of height error, which is also a design lever for the real tool) or a different setpoint range. **Raman decides.**
4. **Collect** 100 demos (3 training setpoints, balanced) and drop glitched episodes (count them). Build the imperfect-F/T copy. Run the input check: R² of the load from perfect F/T, imperfect F/T, image, and pose+goal. Check the normalisation stats. The command is min-max normalised over 3–11 N, so 16 N lies outside [−1, 1]: expected for extrapolation, but report it.
5. **Gate B.** Report the dataset: counts per setpoint and material, normalisation ranges, input check, and one demo video per training setpoint on the same scene.
6. **Train** the 4 models on GPULab (1 seed).
7. **Evaluate** (§3) and run the swap test. Record rollout videos: the same scene for all 4 models at 3, 9 and 16 N, plus each model's worst-tracking rollout.
8. **Fill the report.** Every number comes from a result file, and its path is named.

## 8. Risks
- 3 N may still be too low for this sim (2 N fluctuation). Gate A catches this.
- 1 seed: differences between the arms may come from the seed. This is enough to decide feasibility, not to claim an effect.
- With perfect F/T the load-cell target is a copy of an input (R² = 1.000), so Q2 is the easy case. The imperfect-F/T pair is the informative one.
- The F/T error model comes from the bottle data (a different task and contact); it is only an approximation of the wiping rig's sensor.
