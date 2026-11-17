"""Gate B: the expert at the 3 training setpoints (3, 7, 11 N) on one scene, side by side with load traces.

    python demo_videos.py [--seed 30003 --material 3]      # material 3 = wood (train)

Writes videos/demos_same_scene.mp4 and the frames for report_figures/scripts/gate_b_plots.py
(results/demo_keyframes.npz). The scene is not one of the 100 demos' scenes (their seeds are 20_000+).
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
from pathlib import Path

import numpy as np

from collect import TRAIN_SETPOINTS
from videos import Recorder, compose
from wipe_env import MATERIALS, WipeEnv, sample_episode
from wipe_expert import WipeExpert

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=30003)
    ap.add_argument("--material", type=int, default=3)
    args = ap.parse_args()
    (HERE / "videos").mkdir(exist_ok=True)
    runs = []
    for sp in TRAIN_SETPOINTS:
        env = WipeEnv(render=True)
        obs = env.reset(sample_episode(args.seed, [args.material]))
        rec = Recorder(env, f"expert {sp:g} N, {MATERIALS[args.material][0]}", sp)
        rec(obs)
        ex = WipeExpert(env, np.random.default_rng(args.seed), sp)
        for _ in range(600):
            _, a, done = ex.act()
            obs = env.step(a)
            rec(obs)
            if done or env.aborted:
                break
        print(f"{sp:g} N: coverage {env.wiped_fraction():.3f} peak {env.peak_load:.2f} steps {len(rec.loads)}")
        rec.close()
        runs.append(rec)
    out = HERE / "videos/demos_same_scene.mp4"
    compose(runs, out)
    n = min(len(r.scene) for r in runs)
    idx = []  # per run: approach, first contact, mid-wipe, end of contact
    for r in runs:
        c = np.flatnonzero(np.array(r.loads) > 0.5)
        idx.append([c[0] // 2, c[0], (c[0] + c[-1]) // 2, c[-1]])
    idx = np.array(idx)
    np.savez_compressed(HERE / "results/demo_keyframes.npz", idx=idx, setpoints=np.array(TRAIN_SETPOINTS),
                        scene=np.stack([[r.scene[i] for i in ix] for r, ix in zip(runs, idx)]),
                        wrist=np.stack([[r.wrist[i] for i in ix] for r, ix in zip(runs, idx)]),
                        loads=np.array([r.loads[:n] for r in runs]), material=MATERIALS[args.material][0], seed=args.seed)
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
