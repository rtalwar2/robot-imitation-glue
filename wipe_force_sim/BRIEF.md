# Brief: force-conditioned wiping, sim pilot (worker session)

You run this pilot end to end for Raman. Your deliverable is a **filled-in `REPORT.md`** in this folder.

## Files in `~/robot-imitation-glue-plugs/wipe_force_sim/`
- `PLAN.md` — the agreed plan (v4, 2026-11-17). It is the spec. Read it fully before doing anything. Follow it; any deviation goes in REPORT.md §8 with the reason.
- `REPORT_TEMPLATE.md` — the report you fill. Copy it to `REPORT.md` first, then fill it section by section as you go (every `{{…}}` replaced; `not run` / `n/a` with a reason where needed).
- `BRIEF.md` — this file.

## The previous simulator (read this first)
- Code: `~/robot-imitation-glue/wipe_sim_experiment/` (README.md explains everything: `wipe_env.py`, `wipe_expert.py`, `collect.py`, `eval.py`, `force_sensitivity.py`, `make_instrumented.py`, `make_configs.py`, `submit_gpulab.sh`, `overnight.sh`, `make_video.py`).
- Results: `~/robot-imitation-glue/outputs/wipe_sim/` (RESULTS.md, datasize/, expert/check.jsonl). Dataset: `~/robot-imitation-glue/datasets/wipe_sim/wipe_train_200`.
- It was a fixed-band (8–16 N) wiping task: 200 demos, control vs instrumented (load cell as auxiliary target), 3 seeds. Result: instrumentation did not raise success, but the instrumented policy used its wrist F/T 7–8× more (input-swap test).
- **Never modify `~/robot-imitation-glue/`.** Copy what you need into `wipe_force_sim/` and change the copy.
- Plug-side references for the policy inputs (PLAN §2a): `robot_imitation_glue/ur5station/plugs/eval_plug_policy.py` (relative_eef state, rot6d), `robot_imitation_glue/ur5station/plugs/camera_pose_left_wrist.json` (newest hand-eye pose, centred over the gripper), `plug_twin/camera.py` (intrinsics).
- Env: `~/miniconda3/envs/imitation_button_py312/bin/python`, `PYTHONPATH=~/tools/peg_sim_pylib`, `MUJOCO_GL=egl`. GPULab: use the `gpulab` skill (as the old `submit_gpulab.sh` did).

## What changes (summary; PLAN.md is authoritative)
- Force-conditioned policy: commanded force (setpoint, N) as one extra value in `observation.state`, constant per episode.
- Setpoints: train 3, 7, 11 N; eval-only 5, 9 N (interpolation) and 16 N (extrapolation).
- 100 demos (34/33/33, balanced over the 4 train materials). 1 seed (2025). No data levels.
- 4 models: control vs instrumented × perfect vs imperfect wrist F/T (error model fitted on the real bottle eval rollouts, PLAN §3).
- Inputs as the newest plug policies: 320×180 wrist image from the plug hand-eye pose; state = relative_eef pose (9) + F/T (6) + area corners in tool frame (12) + command (1) = 28. No audio, no scene camera.
- Success = coverage ≥ 90%, no abort, tracking error ≤ the expert's p90 at that setpoint (from Gate A). No force band.
- Fix the low-force hard-coded values (PLAN §6).

## How to work
1. Follow PLAN §7 step by step.
2. **Gates A and B: stop and wait.** Write the gate section of REPORT.md, give Raman a short summary in this tmux session (what you found, what you propose), and wait for his explicit "go" before collecting demos (after A) or training (after B).
3. Every number in REPORT.md comes from a file you produced; name the path. Figures go to `wipe_force_sim/report_figures/` (PNG), with the script that made them in `wipe_force_sim/report_figures/scripts/`. Videos stay in `wipe_force_sim/videos/`; only the one key video (PLAN, ≤ 5 MB mp4) is meant to be copied to Atlas later.
4. Commit your work in this repo regularly, **only files under `wipe_force_sim/`** (the repo has other people's/sessions' uncommitted changes: leave them alone). Record the commit in REPORT.md.
5. Don't disturb other work on otter: plug evaluations and other Claude sessions run in other tmux sessions. Check `nvidia-smi` before GPU-heavy local work; training goes to GPULab.
6. If something in the plan turns out impossible or clearly wrong, don't silently work around it: write it down and ask Raman.
7. Done = REPORT.md fully filled, figures and key video produced, everything committed. Then tell Raman in this session.
