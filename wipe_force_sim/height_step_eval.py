"""Test B (REPORT §12): a mid-wipe step in the plate's rest height, which only F/T (and weakly the image) can reveal.

    python height_step_eval.py --checkpoint <pretrained_model> --name wf_100 [--setpoints 3 7 11] [--steps-mm 1.5 -1.5]
    python height_step_eval.py --expert [--rollouts 5]        (the scripted expert, incl. its no-step reference)

The plate rides on a slide joint with a spring along its normal (wipe_env). SWITCH_STEPS (10 s) after first contact
(load >= metrics.CONTACT_N, as REPORT §10) the spring's reference position (model.qpos_spring, the spring's anchor)
moves by +-1.5 mm along the normal for the rest of the episode: + = towards the tool (more press). The plate then
moves under its spring and damper; nothing is teleported, and the goal corners (the localisation of the plate at its
ORIGINAL rest pose) and everything else stay as they were. The anchor is reset to 0 before every episode.
Policies: perfect F/T, scene / F/T / policy-noise seeds as eval.py; the no-step reference is test A's 0 N-offset
rollout of the same scene and setpoint (results/ft_offset/). The expert runs its own no-step reference here (it is
deterministic: CPU only, DART noise seeded by the scene seed, as gate_a.py).
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eval import SEED_BASE, rollout, timeout_s
from metrics import CONTACT_N, tracking_metrics
from switch_eval import SWITCH_STEPS, SwitchingObservation
from wipe_env import CONTROL_HZ, MATERIALS, SPLITS, WipeEnv, sample_episode
from wipe_expert import WipeExpert

HERE = Path(__file__).resolve().parent


def set_anchor(env: WipeEnv, dz: float):
    env.model.qpos_spring[env.spring_qadr] = dz


class HeightStepObservation(SwitchingObservation):
    """No command change; at the switch moment the plate spring's anchor moves by dz (m) before that env.step()."""

    def __init__(self, env: WipeEnv, dz: float):
        super().__init__(imperfect_ft=False, env=env, new_command=None)
        self.dz = dz

    def reset(self, seed, start_pose, command):
        super().reset(seed, start_pose, command)
        set_anchor(self.env, 0.0)

    def step(self, obs):
        before = self.switch_idx
        out = super().step(obs)
        if before is None and self.switch_idx is not None:
            set_anchor(self.env, self.dz)
        return out


def expert_rollout(env: WipeEnv, seed: int, split: str, setpoint: float, dz: float | None, timeout: float) -> dict:
    """The scripted expert with the same step rule (switch index = contact index + SWITCH_STEPS, in load indices)."""
    env.reset(sample_episode(seed, SPLITS[split]))
    set_anchor(env, 0.0)
    expert = WipeExpert(env, np.random.default_rng(seed), setpoint)
    loads, contact_idx, switch_idx, done = [], None, None, False
    for k in range(int(timeout * CONTROL_HZ)):
        if contact_idx is not None and switch_idx is None and k >= contact_idx + SWITCH_STEPS:
            switch_idx = k
            if dz is not None:
                set_anchor(env, dz)
        _, executed, done = expert.act()
        env.step(executed)
        loads.append(float(env.load))
        if contact_idx is None and env.load >= CONTACT_N:
            contact_idx = k
        if done or env.aborted:
            break
    set_anchor(env, 0.0)
    return {"outcome": "finished" if done else ("force_abort" if env.aborted else "timeout"),
            "coverage": round(env.wiped_fraction(), 4), "aborted": bool(env.aborted), "glitch": bool(env.glitch),
            "steps": len(loads), "material": MATERIALS[env.spec.material][0], "peak_load": round(env.peak_load, 3),
            **tracking_metrics(loads, setpoint), "loads": [round(x, 3) for x in loads],
            "contact_idx": contact_idx, "switch_idx": switch_idx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--setpoints", type=float, nargs="+", default=[3.0, 7.0, 11.0])
    ap.add_argument("--steps-mm", type=float, nargs="+", default=[1.5, -1.5])
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--results", type=Path)
    args = ap.parse_args()
    name = "expert" if args.expert else args.name
    results = args.results or HERE / f"results/height_step/{name}.jsonl"
    results.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results.exists():
        done = {(r["split"], r["rollout"], r["setpoint"], r["step_mm"]) for r in map(json.loads, results.open())}
    timeout = timeout_s()
    steps = list(args.steps_mm) + ([None] if args.expert else [])  # None: the expert's no-step reference
    if not args.expert:
        from policy_runner import PolicyRunner

        policy = PolicyRunner(args.checkpoint)
    env = WipeEnv(render=not args.expert)
    for split in args.splits:
        for i in range(args.rollouts):
            t0 = time.time()
            seed = SEED_BASE[split] + i
            for sp in args.setpoints:
                for mm in steps:
                    if (split, i, sp, mm) in done:
                        continue
                    if args.expert:
                        row = expert_rollout(env, seed, split, sp, None if mm is None else mm / 1000, timeout)
                    else:
                        po = HeightStepObservation(env, mm / 1000)
                        row = rollout(env, policy, po, seed, sample_episode(seed, SPLITS[split]), sp, timeout)
                        set_anchor(env, 0.0)
                        row = {k: v for k, v in row.items() if k not in ("success", "expert_p90")}
                        row.update({"contact_idx": po.contact_idx, "switch_idx": po.switch_idx})
                    row.update({"model": name, "split": split, "rollout": i, "seed": seed, "setpoint": sp,
                                "step_mm": mm, "switch_steps": SWITCH_STEPS, "timeout_s": timeout})
                    with results.open("a") as f:
                        f.write(json.dumps(row) + "\n")
            print(f"{name} {split} #{i} ({time.time() - t0:.0f} s)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
