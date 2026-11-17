"""Render policy (or expert) wiping rollouts: scene view with the wrist image inset and the load cell printed.

    python make_video.py --out ../outputs/wipe_sim/videos/wipe_200_train.mp4 --condition train --seeds 100000 100001 \
        [--checkpoint <pretrained_model>]      # no checkpoint = the scripted expert
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import sys
from pathlib import Path

import cv2
import imageio.v3 as iio
import mujoco
import numpy as np

from eval import LIFT_END, REPO, timeout_s
from wipe_env import CONTROL_HZ, MATERIALS, SPLITS, WipeEnv, sample_episode
from wipe_expert import WipeExpert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--condition", choices=list(SPLITS), default="train")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--dataset", type=Path, default=REPO / "datasets/wipe_sim/wipe_train_200")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    policy = None
    if args.checkpoint:
        sys.path.insert(0, str(REPO / "peg_sim_experiment"))
        from policy_runner import PolicyRunner
        policy = PolicyRunner(args.checkpoint)
    env = WipeEnv(render=True)
    scene = mujoco.Renderer(env.model, 480, 640)
    frames = []
    for seed in args.seeds:
        spec = sample_episode(seed, SPLITS[args.condition])
        obs = env.reset(spec)
        if policy:
            policy.reset()
        expert = None if policy else WipeExpert(env, np.random.default_rng(seed))
        touched = False
        for _ in range(int(timeout_s(args.dataset) * CONTROL_HZ)):
            action = policy(obs) if policy else expert.act()[1]
            obs = env.step(action)
            scene.update_scene(env.data, "scene")
            big = scene.render().copy()
            big[:240, -320:] = cv2.resize(obs["image"], (320, 240))
            cv2.rectangle(big, (0, 448), (640, 480), (0, 0, 0), -1)
            aux = f"  pred {policy.last_aux[0]:5.1f} N" if policy and policy.last_aux is not None else ""
            cv2.putText(big, f"seed {seed} {MATERIALS[spec.material][0]:6s} load {env.load:5.1f} N{aux}  wiped {env.wiped_fraction():.0%}",
                        (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(big)
            touched |= env.load > 1.0
            p, _ = env.tcp()
            P, R = env.plate_frame()
            if env.aborted or (touched and (p - P) @ R[:, 2] > LIFT_END) or (expert and expert.phase == "lift" and (p - P) @ R[:, 2] > LIFT_END):
                break
        print(f"seed {seed}: success {env.success()} wiped {env.wiped_fraction():.2f} peak {env.peak_load:.1f} N", flush=True)
    iio.imwrite(args.out, np.stack(frames), fps=CONTROL_HZ, codec="libx264")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
