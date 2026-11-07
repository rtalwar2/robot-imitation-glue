# Handoff from the background copy of the session (2026-11-07 ~01:15)

A second copy of the conversation (a background session) worked in this repo in parallel with the tmux session
`plugs`. It has stopped. These are the changes it left in the working tree; keep or discard them. Delete this file
when done.

1. `plug_twin/plug_model.py`, `plug_twin/fit_oracle.py` (untracked): an alternative quasi-static oracle.
   - N = 6 lip segments, each snapping when its load share reaches F_snap/N; off-centre load shift kappa;
     8 parameters.
   - Split: fit 0,2,4,6,8,10 / held 1,3,5,9,11 / stress 7. That may differ from the pre-registration in `0aaa1f8`.
   - Never run to completion. `plug_twin/out/oracle_seed0.log` is its empty log; delete it.
2. `plug_twin/contact_stiffness.py`, `plug_twin/tracking.py`: black/isort formatting only, no logic change.
3. `robot_imitation_glue/ur5station/plugs/eval_plug_policy.py` + `test/test_eval_plug_policy.py` (uncommitted, tests
   pass):
   - `RECORD_SCENE_CAMERA = True` / `--scene-camera` record the scene camera in every eval rollout, also for
     wrist-only policies, so M0 can be scored automatically.
   - `PolicyObservation(include_scene=...)` gives the scene image only to policies that use it.
4. Already done:
   - `start_plugs_training.sh` on /project_ghent installs draccus>=0.11.6. The image ships 0.10.0, and lerobot
     v0.6.1 crashed at the first checkpoint save without it.
   - The 4 diffusion runs were resubmitted: 699691ac, 9474202f, 538ce793, 2cc2099e.
   - The cluster helper scripts are in `~/.claude/skills/gpulab/plugs/`.
   - Both DiT architectures train and save checkpoints in the cluster environment. That environment lacks `loguru`,
     so `DiTAgent` can't be imported there; training doesn't need it.
5. Idea, not started: an automatic scene-camera scorer for M0.
   - A small classifier on a crop around the hole: centre about (156, 97) px, radius about 17 px, 320×180 scene
     image.
   - Labels: not in / partial / seated, from `outputs/plugs/seat_labels/seat_labels.json`.
   - Training frames: |Fz| < 3 N only; evaluated leave-one-episode-out.
