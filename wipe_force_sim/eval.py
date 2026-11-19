"""Evaluate a force-conditioned wiping checkpoint (PLAN §3 evaluation, §4 metrics; rules fixed before any policy ran).

    python eval.py --checkpoint <pretrained_model> --name wf_100 [--imperfect-ft] [--rollouts 20]
                   [--setpoints 3 5 7 9 11 16] [--splits train test] [--results results/eval/<name>.jsonl]
                   [--n-action-steps 8]   (1 = re-plan every control step, REPORT §13; the default is §5's)

Scenes: rollout i of split s uses scene seed SEED_BASE[s] + i at EVERY setpoint and for every model, so models and
setpoints are paired per scene (train: foam/rubber/cork/wood; test: felt/glass; new plate poses, bumps, goal
errors). The F/T error (imperfect arms) is seeded by the scene seed too, and the diffusion noise by seed + setpoint.
Rules:
  timeout   2 x the demos' median length, rounded up to 5 s (collect_log.json of the dataset)
  abort     load > wipe_env.FORCE_ABORT (30 N) ends the rollout, a failure
  end       the tool rising LIFT_END above the plate after the load first reached 0.5 N
  success   coverage >= 90%, no abort, no glitch, and tracking error <= the expert's p90 at that setpoint
            (results/gate_a/summary.json; decided at Gate A)
Metrics per rollout (metrics.tracking_metrics): tracking error, mean load, lift-off steps, steady sd, peak/setpoint;
for instrumented models the auxiliary load prediction's error on contact steps. The load trace is stored too.
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from metrics import CONTACT_N, tracking_metrics
from policy_obs import PolicyObservation
from wipe_env import CONTROL_HZ, MATERIALS, SPLITS, WipeEnv, sample_episode

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SEED_BASE = {"train": 100_000, "test": 200_000}
LIFT_END = 0.06
DATASET = REPO / "datasets/wipe_force_sim/wipe_force_100"
EXPERT_P90 = {float(k): v["tracking_error_p90"]
              for k, v in json.loads((HERE / "results/gate_a/summary.json").read_text())["per_setpoint"].items()}


def timeout_s(dataset: Path = DATASET) -> float:
    kept = json.loads((dataset / "collect_log.json").read_text())["kept"]
    return 5.0 * math.ceil(2 * np.median([r["frames"] for r in kept]) / CONTROL_HZ / 5.0)


def rollout(env: WipeEnv, policy, po: PolicyObservation, seed: int, spec, setpoint: float, timeout: float,
            record=None) -> dict:
    obs = env.reset(spec)
    po.reset(seed, obs["pose"], setpoint)
    policy.reset(seed * 100 + int(setpoint))
    loads, aux, touched, outcome, steps = [], [], False, "timeout", 0
    if record:
        record(obs)
    for steps in range(1, int(timeout * CONTROL_HZ) + 1):
        pobs, _ = po.step(obs)
        obs = env.step(policy(pobs))
        if record:
            record(obs)
        loads.append(float(env.load))
        if policy.last_aux is not None:
            aux.append(float(policy.last_aux[0]))
        touched |= env.load >= CONTACT_N
        if env.aborted:
            outcome = "force_abort"
            break
        p, _ = env.tcp()
        P, R = env.plate_frame()
        if touched and (p - P) @ R[:, 2] > LIFT_END:
            outcome = "finished"
            break
    m = tracking_metrics(loads, setpoint)
    cov = env.wiped_fraction()
    ok = (cov >= 0.9 and not env.aborted and not env.glitch and m["tracking_error"] is not None
          and m["tracking_error"] <= EXPERT_P90[setpoint])
    row = {"outcome": outcome, "success": bool(ok), "coverage": round(cov, 4), "aborted": bool(env.aborted),
           "glitch": bool(env.glitch), "steps": steps, "material": MATERIALS[spec.material][0],
           "peak_load": round(env.peak_load, 3), "expert_p90": EXPERT_P90[setpoint], **m,
           "loads": [round(x, 3) for x in loads]}
    if aux:
        a, ld = np.array(aux), np.array(loads)
        c = ld > CONTACT_N
        if c.any():
            row["aux_load_mae"] = round(float(np.abs(a[c] - ld[c]).mean()), 3)
            row["aux_load_bias"] = round(float((a[c] - ld[c]).mean()), 3)
        row["aux"] = [round(x, 3) for x in aux]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imperfect-ft", action="store_true", help="the imperfect-F/T arms: error model in the state")
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--setpoints", type=float, nargs="+", default=[3.0, 5.0, 7.0, 9.0, 11.0, 16.0])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--n-action-steps", type=int, default=8,
                    help="actions executed per predicted chunk (8 = the checkpoints' and §5's; 1 = REPORT §13)")
    args = ap.parse_args()
    from policy_runner import PolicyRunner

    results = args.results or HERE / f"results/eval/{args.name}.jsonl"
    results.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results.exists():  # resume: skip rollouts already written
        done = {(r["split"], r["setpoint"], r["rollout"]) for r in map(json.loads, results.open())}
    timeout = timeout_s()
    policy = PolicyRunner(args.checkpoint, n_action_steps=args.n_action_steps)
    po = PolicyObservation(imperfect_ft=args.imperfect_ft)
    env = WipeEnv(render=True)
    for split in args.splits:
        for sp in args.setpoints:
            n_ok, t0 = 0, time.time()
            for i in range(args.rollouts):
                if (split, sp, i) in done:
                    continue
                seed = SEED_BASE[split] + i
                row = rollout(env, policy, po, seed, sample_episode(seed, SPLITS[split]), sp, timeout)
                row.update({"model": args.name, "imperfect_ft": args.imperfect_ft, "split": split, "setpoint": sp,
                            "rollout": i, "seed": seed, "timeout_s": timeout,
                            "n_action_steps": policy.n_action_steps})
                with results.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                n_ok += row["success"]
            print(f"{args.name} {split} {sp:g} N: {n_ok}/{args.rollouts} success ({time.time() - t0:.0f} s)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
