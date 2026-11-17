"""Record the scripted expert's force-conditioned wiping demos into a LeRobotDataset (PLAN §3, §7 step 4).

    python collect.py --root ../datasets/wipe_force_sim/wipe_force_100 [--episodes 100] [--workers 12]

Run with the plugs venv (../.venv/bin/python, PYTHONPATH=~/tools/peg_sim_pylib for MuJoCo): its lerobot fork writes
the rot6d relative-action stats.

Slots: episode i gets setpoint TRAIN_SETPOINTS[i % 3] and train material (i // 3) % 4, so 100 episodes are 34/33/33
per setpoint and every setpoint sees the 4 materials 8-9 times (balanced, not random). Slot i, attempt a uses scene
seed SEED_OFFSET + i + 1000 a (disjoint from Gate A's 1000 m + 0..2 / 50..51 and eval's 100_000+). An attempt that
is not a success (coverage < 90%, abort, or physics glitch) is dropped and counted, and the slot retries a new scene
with the same setpoint and material.

Per frame: observation.state (28, PERFECT F/T; policy_obs.py), observation.eef_pose (9, absolute; the relative
actions' reference), the wrist image (video), action = the expert's clean absolute target [xyz, rot6d], and two
non-observation columns lerobot never feeds the policy: `ft_imperfect` (6, the same step's wrench + the real-sensor
error model, seeded per episode; make_variants.py swaps it in) and `instrumentation` [load, sink, wiped, wipe phase].
Afterwards meta/stats.json's action entry is replaced by the RELATIVE action stats (reference observation.eef_pose,
rot6d), and collect_log.json records every attempt.
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from metrics import tracking_metrics
from policy_obs import EEF_POSE_KEY, POSE_NAMES, STATE_KEY, STATE_NAMES, WRIST_KEY, PolicyObservation
from wipe_env import IMAGE_H, IMAGE_W, MATERIALS, SPLITS, WipeEnv, sample_episode
from wipe_expert import WipeExpert

TRAIN_SETPOINTS = [3.0, 7.0, 11.0]
SEED_OFFSET = 20_000
MAX_ATTEMPTS = 10
INSTRUMENTATION = ["load", "sink", "wiped", "wipe_phase"]
FT_NAMES = ["fx", "fy", "fz", "tx", "ty", "tz"]
FEATURES = {
    WRIST_KEY: {"dtype": "video", "shape": (3, IMAGE_H, IMAGE_W), "names": ["channel", "height", "width"]},
    STATE_KEY: {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES},
    EEF_POSE_KEY: {"dtype": "float32", "shape": (9,), "names": POSE_NAMES},
    "action": {"dtype": "float32", "shape": (9,), "names": POSE_NAMES},
    "ft_imperfect": {"dtype": "float32", "shape": (6,), "names": FT_NAMES},
    "instrumentation": {"dtype": "float32", "shape": (len(INSTRUMENTATION),), "names": INSTRUMENTATION},
}
# the policy config's sampling (bottle_generic_100: horizon 16, n_obs_steps 2, drop_n_last_frames 7)
HORIZON, N_OBS_STEPS, DROP_N_LAST = 16, 2, 7


def slot(i: int) -> tuple[float, int]:
    return TRAIN_SETPOINTS[i % 3], SPLITS["train"][(i // 3) % len(SPLITS["train"])]


def run_episode(seed: int, material: int, setpoint: float, render: bool = True, max_steps: int = 600):
    """(frames, row) of one expert episode."""
    env = WipeEnv(render=render)
    obs = env.reset(sample_episode(seed, [material]))
    po = PolicyObservation(imperfect_ft=False)
    po.reset(seed, obs["pose"], setpoint)
    expert = WipeExpert(env, np.random.default_rng(seed), setpoint)
    frames, loads = [], []
    for _ in range(max_steps):
        pobs, ft_imp = po.step(obs)
        clean, executed, done = expert.act()
        frames.append({**pobs, "action": clean, "ft_imperfect": ft_imp,
                       "instrumentation": np.array([env.load, env.sink(), env.wiped_fraction(), expert.phase == "wipe"],
                                                   np.float32)})
        obs = env.step(executed)
        loads.append(env.load)
        if done or env.aborted:
            break
    row = {"seed": seed, "material": MATERIALS[material][0], "setpoint": setpoint, "frames": len(frames),
           "coverage": round(env.wiped_fraction(), 4), "peak_load": round(env.peak_load, 3), "aborted": bool(env.aborted),
           "glitch": bool(env.glitch), "done": bool(done), "success": bool(env.success() and done),
           **tracking_metrics(loads, setpoint)}
    env.close()
    return frames, row


def run_slot(i: int):
    setpoint, material = slot(i)
    failed = []
    for a in range(MAX_ATTEMPTS):
        frames, row = run_episode(SEED_OFFSET + i + 1000 * a, material, setpoint)
        row["slot"] = i
        if row["success"]:
            return i, frames, row, failed
        failed.append(row)
    raise RuntimeError(f"slot {i}: {MAX_ATTEMPTS} failed attempts {failed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.root.exists():
        raise SystemExit(f"{args.root} exists; recording into it would append")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from robot_imitation_glue.lerobot_dataset.relative_action_stats import write_relative_action_stats

    ds = LeRobotDataset.create(repo_id=args.root.name, fps=10, features=FEATURES, root=args.root, use_videos=True,
                               image_writer_processes=0, image_writer_threads=8)
    kept, dropped = [], []
    with Pool(args.workers) as pool:
        for i, frames, row, failed in pool.imap(run_slot, range(args.episodes)):
            for f in frames:
                ds.add_frame({**f, "task": "wipe the marked area"})
            ds.save_episode()
            kept.append(row)
            dropped += failed
            print(f"ep {i}: {row['material']} {row['setpoint']:g} N seed {row['seed']} {row['frames']} frames "
                  f"err {row['tracking_error']:.3f} cov {row['coverage']:.3f}; dropped so far {len(dropped)}", flush=True)
    ds.finalize()
    write_relative_action_stats(args.root, HORIZON, N_OBS_STEPS, DROP_N_LAST, state_key=EEF_POSE_KEY, pose_layout="rot6d")
    (args.root / "collect_log.json").write_text(json.dumps(
        {"episodes": len(kept), "dropped": len(dropped), "dropped_glitch": sum(r["glitch"] for r in dropped),
         "dropped_abort": sum(r["aborted"] for r in dropped),
         "dropped_coverage": sum(r["coverage"] < 0.9 for r in dropped),
         "dropped_not_done": sum(not r["done"] for r in dropped),
         "seed_rule": f"slot i, attempt a: seed {SEED_OFFSET} + i + 1000 a",
         "kept": kept, "dropped_rows": dropped}, indent=1))
    print(f"{len(kept)} episodes kept, {len(dropped)} dropped")


if __name__ == "__main__":
    main()
