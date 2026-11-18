"""Closed-loop command switch (REPORT §10): change the commanded force mid-wipe and see whether the load follows.

    python switch_eval.py --checkpoint <pretrained_model> --name wf_100 [--imperfect-ft] [--rollouts 20]
                          [--splits train test] [--results results/switch/<name>.jsonl]

Per scene (eval.py's scene seeds, F/T-error seeds and policy-noise seeds), 4 conditions: start 3 N switch to 11 N,
start 11 N switch to 3 N, and the no-switch controls at 3 N and 11 N. The switch happens SWITCH_STEPS control steps
after first contact (load >= metrics.CONTACT_N); only PolicyObservation.command changes. eval.rollout() runs the
episode unchanged (its success / tracking fields refer to the starting setpoint and are not used by switch_analyze.py).
Each row adds the switch index (the first load produced under the new command), the first-contact index and the tool
height above the plate per step.
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
import time
from pathlib import Path

from eval import SEED_BASE, rollout, timeout_s
from metrics import CONTACT_N
from policy_obs import PolicyObservation
from wipe_env import SPLITS, WipeEnv, sample_episode

HERE = Path(__file__).resolve().parent
SWITCH_STEPS = 100  # 10 s at 10 Hz after first contact (REPORT §10a)
CONDITIONS = [(3.0, 11.0), (11.0, 3.0), (3.0, None), (11.0, None)]  # (start setpoint, switch-to setpoint or None)


class SwitchingObservation(PolicyObservation):
    """PolicyObservation whose command changes SWITCH_STEPS steps after the env's load first reaches CONTACT_N.

    step() is called once per control step before env.step(); env.load then holds the previous step's load, i.e.
    loads[call - 2] in eval.rollout()'s list. The action from call k produces loads[k - 1]."""

    def __init__(self, imperfect_ft: bool, env: WipeEnv, new_command: float | None, switch_steps: int = SWITCH_STEPS):
        super().__init__(imperfect_ft)
        self.env, self.new_command, self.switch_steps = env, new_command, switch_steps

    def reset(self, seed, start_pose, command):
        super().reset(seed, start_pose, command)
        self.calls, self.contact_idx, self.switch_idx = 0, None, None

    def step(self, obs):
        self.calls += 1
        if self.contact_idx is None and self.calls >= 2 and self.env.load >= CONTACT_N:
            self.contact_idx = self.calls - 2
        if (self.contact_idx is not None and self.switch_idx is None
                and self.calls - 1 >= self.contact_idx + self.switch_steps):
            self.switch_idx = self.calls - 1  # first load index produced under the switch moment's command
            if self.new_command is not None:
                self.command = float(self.new_command)
        return super().step(obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imperfect-ft", action="store_true")
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--results", type=Path)
    args = ap.parse_args()
    from policy_runner import PolicyRunner

    results = args.results or HERE / f"results/switch/{args.name}.jsonl"
    results.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results.exists():
        done = {(r["split"], r["rollout"], r["start"], r["switch_to"]) for r in map(json.loads, results.open())}
    timeout = timeout_s()
    policy = PolicyRunner(args.checkpoint)
    env = WipeEnv(render=True)
    for split in args.splits:
        for i in range(args.rollouts):
            t0 = time.time()
            seed = SEED_BASE[split] + i
            for start, to in CONDITIONS:
                if (split, i, start, to) in done:
                    continue
                po = SwitchingObservation(args.imperfect_ft, env, to)
                heights = []

                def rec(_obs):
                    p, _ = env.tcp()
                    P, R = env.plate_frame()
                    heights.append(round(float((p - P) @ R[:, 2]) * 1000, 2))  # mm

                row = rollout(env, policy, po, seed, sample_episode(seed, SPLITS[split]), start, timeout, record=rec)
                row = {k: v for k, v in row.items() if k not in ("success", "expert_p90")}
                row.update({"model": args.name, "imperfect_ft": args.imperfect_ft, "split": split, "rollout": i,
                            "seed": seed, "start": start, "switch_to": to, "switch_steps": SWITCH_STEPS,
                            "contact_idx": po.contact_idx, "switch_idx": po.switch_idx, "timeout_s": timeout,
                            "height_mm": heights[1:]})  # heights[k] after the step that produced loads[k]
                with results.open("a") as f:
                    f.write(json.dumps(row) + "\n")
            print(f"{args.name} {split} #{i}: 4 conditions ({time.time() - t0:.0f} s)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
