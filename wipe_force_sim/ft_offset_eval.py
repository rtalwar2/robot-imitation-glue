"""Test A (REPORT §11): closed-loop F/T offset dose-response.

    python ft_offset_eval.py --checkpoint <pretrained_model> --name wf_100 [--setpoints 3 7 11]
                             [--offsets -2 -1 0 1 2] [--rollouts 20] [--splits train test]
                             [--results results/ft_offset/<name>.jsonl]

A constant offset (N) is added to the wrist F/T's fz in the POLICY OBSERVATION only, on every control step of the
episode (so in both of the policy's observation steps). In contact fz ~ +load (the plate pushes the cloth up the tool
axis), so +1 N = the sensor reads 1 N more press than there is. Physics, the load cell, the 30 N abort (true load) and
the metrics are untouched. Perfect-F/T models only. Scenes, F/T and policy-noise seeds as eval.py, so the offsets are
paired by scene; the 0 N offset is the control (and test B's no-step reference).
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
import time
from pathlib import Path

from eval import SEED_BASE, rollout, timeout_s
from policy_obs import FT, STATE_KEY, PolicyObservation
from wipe_env import SPLITS, WipeEnv, sample_episode

HERE = Path(__file__).resolve().parent
FZ = int(FT[2])  # observation.state index of the wrist fz


class OffsetObservation(PolicyObservation):
    def __init__(self, offset: float):
        super().__init__(imperfect_ft=False)
        self.offset = float(offset)

    def step(self, obs):
        out, ft_imperfect = super().step(obs)
        out[STATE_KEY] = out[STATE_KEY].copy()
        out[STATE_KEY][FZ] += self.offset
        return out, ft_imperfect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--setpoints", type=float, nargs="+", default=[3.0, 7.0, 11.0])
    ap.add_argument("--offsets", type=float, nargs="+", default=[-2.0, -1.0, 0.0, 1.0, 2.0])
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--results", type=Path)
    args = ap.parse_args()
    from policy_runner import PolicyRunner

    results = args.results or HERE / f"results/ft_offset/{args.name}.jsonl"
    results.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results.exists():
        done = {(r["split"], r["rollout"], r["setpoint"], r["offset"]) for r in map(json.loads, results.open())}
    timeout = timeout_s()
    policy = PolicyRunner(args.checkpoint)
    env = WipeEnv(render=True)
    for split in args.splits:
        for i in range(args.rollouts):
            t0 = time.time()
            seed = SEED_BASE[split] + i
            for sp in args.setpoints:
                for off in args.offsets:
                    if (split, i, sp, off) in done:
                        continue
                    po = OffsetObservation(off)
                    row = rollout(env, policy, po, seed, sample_episode(seed, SPLITS[split]), sp, timeout)
                    row.update({"model": args.name, "split": split, "rollout": i, "seed": seed, "setpoint": sp,
                                "offset": off, "timeout_s": timeout})
                    with results.open("a") as f:
                        f.write(json.dumps(row) + "\n")
            print(f"{args.name} {split} #{i} ({time.time() - t0:.0f} s)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
