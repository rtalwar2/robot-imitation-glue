"""Evaluate wiping checkpoints: does the policy wipe the area over the hidden bumps inside the force band?

    python eval.py --checkpoint <pretrained_model> --name wipe_200 --rollouts 50 [--conditions train test]

Conditions (the same seeded scenes for every checkpoint, so arms and seeds are paired rollout by rollout):
  train   a train material (foam / rubber / cork / wood), new plate poses, bump layouts and goal errors
  test    a held-out material: felt (inside the train stiffness range) or glass (stiffer and slipperier)
Rules, fixed from the 200 demos before any policy was run:
  timeout   2 x the demos' median length, rounded up to 5 s (read from the dataset's wipe_sim.json);
  abort     the load cell above wipe_env.FORCE_ABORT (30 N, the task's damage limit) ends the rollout, a failure;
  the end   the tool rising LIFT_END above the plate after it has touched it (the demos end with an 8 cm lift).
Success (wipe_env): >= 90% of the area's cells wiped with the load inside the band, never above the abort limit.
One JSON row per rollout is appended to --results, with the force-tracking numbers: the share of contact steps in
the band, the mean |load - band centre|, and for the instrumented arm the auxiliary load prediction's error.
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from wipe_env import CONTROL_HZ, FORCE_BAND, MATERIALS, SPLITS, WipeEnv, sample_episode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "peg_sim_experiment"))
from policy_runner import PolicyRunner  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SEED_BASE = {"train": 100_000, "test": 200_000}
LIFT_END = 0.06
CONTACT_N = 1.0


def timeout_s(dataset: Path) -> float:
    median_steps = json.loads((dataset / "wipe_sim.json").read_text())["median_length"]
    return 5.0 * math.ceil(2 * median_steps / CONTROL_HZ / 5.0)


def rollout(env: WipeEnv, policy: PolicyRunner, spec, timeout: float) -> dict:
    policy.reset()
    obs = env.reset(spec)
    loads, aux_err, touched, outcome, steps = [], [], False, "timeout", 0
    centre = sum(FORCE_BAND) / 2
    for steps in range(1, int(timeout * CONTROL_HZ) + 1):
        obs = env.step(policy(obs))
        if policy.last_aux is not None and env.load > CONTACT_N:
            aux_err.append(float(policy.last_aux[0]) - env.load)
        if env.load > CONTACT_N:
            touched = True
            loads.append(env.load)
        if env.aborted:
            outcome = "force_abort"
            break
        p, _ = env.tcp()
        P, R = env.plate_frame()
        if touched and (p - P) @ R[:, 2] > LIFT_END:
            outcome = "finished"
            break
    loads = np.array(loads)
    row = {"outcome": outcome, "success": bool(env.success()), "glitch": bool(env.glitch), "steps": steps,
           "material": MATERIALS[spec.material][0],
           "wiped": round(env.wiped_fraction(), 4), "peak_load": round(env.peak_load, 2), "contact_steps": int(len(loads)),
           "in_band": round(float(np.mean((loads >= FORCE_BAND[0]) & (loads <= FORCE_BAND[1]))), 4) if len(loads) else 0.0,
           "abs_err_centre": round(float(np.abs(loads - centre).mean()), 3) if len(loads) else None,
           "over_band": round(float(np.mean(loads > FORCE_BAND[1])), 4) if len(loads) else 0.0,
           "under_band": round(float(np.mean(loads < FORCE_BAND[0])), 4) if len(loads) else 0.0}
    if aux_err:
        row["aux_load_mae"] = round(float(np.abs(aux_err).mean()), 3)
        row["aux_load_bias"] = round(float(np.mean(aux_err)), 3)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rollouts", type=int, default=50)
    ap.add_argument("--conditions", nargs="+", default=["train", "test"])
    ap.add_argument("--dataset", type=Path, default=REPO / "datasets/wipe_sim/wipe_train_200")
    ap.add_argument("--results", type=Path, default=REPO / "outputs/wipe_sim/eval_results.jsonl")
    args = ap.parse_args()
    args.results.parent.mkdir(parents=True, exist_ok=True)
    timeout = timeout_s(args.dataset)
    policy = PolicyRunner(args.checkpoint)
    env = WipeEnv(render=True)
    for cond in args.conditions:
        n_ok, t0 = 0, time.time()
        for i in range(args.rollouts):
            seed = SEED_BASE[cond] + i
            row = rollout(env, policy, sample_episode(seed, SPLITS[cond]), timeout)
            row.update({"model": args.name, "condition": cond, "rollout": i, "seed": seed, "timeout_s": timeout})
            with args.results.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n_ok += row["success"]
        print(f"{args.name} {cond}: {n_ok}/{args.rollouts} success ({time.time() - t0:.0f} s)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
