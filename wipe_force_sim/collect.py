"""Record scripted wiping demonstrations into a LeRobotDataset laid out like the plug sim's.

    python collect.py --root ../datasets/wipe_sim/wipe_train_200 --episodes 200

Only TRAIN materials are used. Frames are stored as PNG images. Only successful episodes are kept, as on the robot; an episode with a physics glitch (wipe_env.GLITCH_*) is never
successful, so none reaches the dataset (one 718 N glitch spoils the MIN_MAX normalisation of every frame).
After recording, meta/stats.json's action entry is replaced with the RELATIVE action statistics the policy trains on
(the bottle pipeline's write_relative_action_stats), and wipe_sim.json records every episode's scene and outcome.
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from wipe_env import FORCE_BAND, IMAGE_H, IMAGE_W, MATERIALS, SPLITS, WipeEnv, sample_episode
from wipe_expert import WipeExpert

REPO = Path(__file__).resolve().parents[1]
STATE_NAMES = (["x", "y", "z", "rx", "ry", "rz", "fx", "fy", "fz", "tx", "ty", "tz"]
               + [f"corner{i}_{a}" for i in range(4) for a in "xyz"])
ACTION_NAMES = ["x", "y", "z", "r11", "r21", "r31", "r12", "r22", "r32"]
INSTRUMENTATION = ["load", "in_band", "sink", "wiped"]
FEATURES = {
    "observation.images.wrist_image": {"dtype": "image", "shape": (IMAGE_H, IMAGE_W, 3),
                                       "names": ["height", "width", "channel"]},
    "observation.state": {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES},
    "action": {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES},
    # the plate's load cell and friends; not an observation.* key, so lerobot never feeds it to the policy
    # (invariant 4) -- make_instrumented.py moves the load into the action instead
    "instrumentation": {"dtype": "float32", "shape": (len(INSTRUMENTATION),), "names": INSTRUMENTATION},
}
SEED_OFFSET = 0  # train episodes use seeds 0.. ; eval uses 100_000+ (eval.py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset.create(repo_id=args.root.name, fps=10, features=FEATURES, root=args.root, use_videos=False,
                               image_writer_threads=2)
    env = WipeEnv(render=True)
    seed, kept, meta = SEED_OFFSET, 0, []
    while kept < args.episodes:
        spec = sample_episode(seed, SPLITS["train"])
        obs = env.reset(spec)
        expert = WipeExpert(env, np.random.default_rng(seed))
        frames, loads = [], []
        for _ in range(args.max_steps):
            clean, executed, done = expert.act()
            sensor = np.array([env.load, FORCE_BAND[0] <= env.load <= FORCE_BAND[1], env.sink(), env.wiped_fraction()],
                              np.float32)
            frames.append({"observation.images.wrist_image": obs["image"], "observation.state": obs["state"],
                           "action": clean, "instrumentation": sensor, "task": "wipe the marked area"})
            obs = env.step(executed)
            if expert.phase == "wipe":
                loads.append(env.load)
            if done or env.aborted:
                break
        seed += 1
        row = {"seed": seed - 1, "material": MATERIALS[spec.material][0], "frames": len(frames),
               "wiped": round(env.wiped_fraction(), 3), "peak_load": round(env.peak_load, 2),
               "in_band": round(float(np.mean([FORCE_BAND[0] <= x <= FORCE_BAND[1] for x in loads])) if loads else 0.0, 3),
               "force_target": round(expert.force_target, 2), "glitch": bool(env.glitch), "success": bool(env.success())}
        if not row["success"]:
            print(f"seed {seed - 1} ({row['material']}): expert failed (wiped {row['wiped']}, peak {row['peak_load']}, "
                  f"glitch {row['glitch']}), skipped",
                  flush=True)
            meta.append(row)
            continue
        for f in frames:
            ds.add_frame(f)
        ds.save_episode()
        meta.append(row)
        kept += 1
        if kept % 10 == 0:
            ok = [m for m in meta if m["success"]]
            print(f"{kept}/{args.episodes} episodes, median length {np.median([m['frames'] for m in ok]):.0f} steps, "
                  f"{len(meta) - len(ok)} expert failures", flush=True)
    ds.finalize()
    env.close()

    sys.path.insert(0, str(REPO))
    from robot_imitation_glue.ur5station.bottle.prepare_datasets_bottle import write_relative_action_stats
    write_relative_action_stats(args.root)
    ok = [m for m in meta if m["success"]]
    (args.root / "wipe_sim.json").write_text(json.dumps(
        {"episodes": kept, "seeds": [SEED_OFFSET, seed - 1], "materials": [MATERIALS[k][0] for k in SPLITS["train"]],
         "median_length": float(np.median([m["frames"] for m in ok])),
         "p95_peak_load": float(np.percentile([m["peak_load"] for m in ok], 95)),
         "expert_failures": len(meta) - len(ok), "per_episode": meta}, indent=2))


if __name__ == "__main__":
    main()
