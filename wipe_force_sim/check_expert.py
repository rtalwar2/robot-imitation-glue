"""Run the scripted expert on a few scenes per material: success, coverage, load while wiping, length, speed.

    PYTHONPATH=~/tools/peg_sim_pylib python check_expert.py --per-material 3 --video ../outputs/wipe_sim/expert
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
import time
from pathlib import Path

import cv2
import imageio.v3 as iio
import mujoco
import numpy as np

from wipe_env import FORCE_BAND, MATERIALS, WipeEnv, sample_episode
from wipe_expert import WipeExpert


def run(env: WipeEnv, seed: int, material: int, max_steps: int, video: Path | None) -> dict:
    spec = sample_episode(seed, [material])
    env.reset(spec)
    expert = WipeExpert(env, np.random.default_rng(seed))
    if video is not None:
        scene = mujoco.Renderer(env.model, 480, 640)
        frames = []
    loads, steps, t0 = [], 0, time.perf_counter()
    for steps in range(1, max_steps + 1):
        _, executed, done = expert.act()
        obs = env.step(executed)
        if expert.phase == "wipe":
            loads.append(env.load)
        if video is not None:
            scene.update_scene(env.data, "scene")
            big = scene.render().copy()
            wrist = cv2.resize(obs["image"], (320, 240))
            big[:240, -320:] = wrist
            cv2.rectangle(big, (0, 448), (640, 480), (0, 0, 0), -1)
            cv2.putText(big, f"{MATERIALS[material][0]} {expert.phase:8s} load {env.load:5.1f} N  wiped {env.wiped_fraction():.0%}",
                        (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            frames.append(big)
        if done or env.aborted:
            break
    wall = time.perf_counter() - t0
    if video is not None:
        iio.imwrite(video, np.stack(frames), fps=10, codec="libx264")
        scene.close()
    loads = np.array(loads) if loads else np.zeros(1)
    return {"seed": seed, "material": MATERIALS[material][0], "success": bool(env.success()), "aborted": bool(env.aborted),
            "wiped": round(env.wiped_fraction(), 3), "steps": steps, "sim_per_wall": round(steps * 0.1 / wall, 2),
            "load_mean": round(float(loads.mean()), 1), "in_band": round(float(np.mean((loads >= FORCE_BAND[0]) & (loads <= FORCE_BAND[1]))), 2),
            "load_p5_p95": [round(float(np.percentile(loads, q)), 1) for q in (5, 95)], "peak": round(env.peak_load, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-material", type=int, default=2)
    ap.add_argument("--materials", type=int, nargs="*", default=list(range(len(MATERIALS))))
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--video", type=Path, help="directory: one scene + wrist video for each material's first scene")
    args = ap.parse_args()
    if args.video:
        args.video.mkdir(parents=True, exist_ok=True)
    env = WipeEnv(render=True)
    for m in args.materials:
        for k in range(args.per_material):
            video = args.video / f"{MATERIALS[m][0]}.mp4" if args.video and k == 0 else None
            print(json.dumps(run(env, 1000 * m + k, m, args.max_steps, video)), flush=True)


if __name__ == "__main__":
    main()
