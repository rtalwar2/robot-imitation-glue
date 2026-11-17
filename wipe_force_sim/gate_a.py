"""Gate A (PLAN §7.3): the scripted expert at every setpoint x material x scene.

    python gate_a.py --out results/gate_a [--workers 20]

6 setpoints (3, 5, 7, 9, 11, 16 N) x 6 materials x 3 scenes = 108 runs. Scene k of material m is seed 1000 m + k
(as the old check_expert.py), the same scene for every setpoint. The PI gains were tuned on seeds 1000 m + 50..51.
Writes expert_runs.jsonl (one row per run, with the load trace) and summary.json: per setpoint the tracking error
(mean, sd, p90 = the policies' success reference), coverage, lift-offs, aborts, glitches and the steady load sd;
per material x setpoint; and the glitch-rule check (max |F_wrist| / load).
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from metrics import SETPOINTS, ROLE, tracking_metrics
from wipe_env import MATERIALS, WipeEnv, sample_episode
from wipe_expert import WipeExpert

N_SCENES = 3
MAX_STEPS = 600


OLD = {"kp": 0.00005, "ki": 0.0004, "contact_load": 2.0}  # the fixed-band expert's constants (--old-gains: reference only)


def run(job: tuple) -> dict:
    setpoint, material, k, old = job
    env = WipeEnv(render=False)
    seed = 1000 * material + k
    env.reset(sample_episode(seed, [material]))
    expert = WipeExpert(env, np.random.default_rng(seed), setpoint, **(OLD if old else {}))
    loads, wrist, phases = [], [], []
    for step in range(1, MAX_STEPS + 1):
        _, executed, done = expert.act()
        env.step(executed)
        loads.append(env.load)
        wrist.append(float(np.linalg.norm(env.wrench[:3])))
        phases.append(expert.phase)
        if done or env.aborted:
            break
    wipe = [i for i, p in enumerate(phases) if p == "wipe"]
    row = {"setpoint": setpoint, "role": ROLE[setpoint], "material": MATERIALS[material][0], "split": MATERIALS[material][3],
           "seed": seed, "steps": step, "done": bool(done), "aborted": bool(env.aborted), "glitch": bool(env.glitch),
           "coverage": round(env.wiped_fraction(), 4), "peak_load": round(env.peak_load, 3),
           **tracking_metrics(loads, setpoint),
           "wipe_phase_liftoff_steps": int(sum(loads[i] < 0.5 for i in wipe)),
           "max_wrist_over_load": round(max((w / l for w, l in zip(wrist, loads) if l > 0.5), default=0.0), 3),
           "max_wrist_minus_2load": round(max(w - 2 * l for w, l in zip(wrist, loads)), 3),
           "loads": [round(x, 3) for x in loads]}
    env.close()
    return row


def summarize(rows: list[dict]) -> dict:
    out = {"per_setpoint": {}, "per_material_setpoint": {}}
    for sp in SETPOINTS:
        r = [x for x in rows if x["setpoint"] == sp]
        err = np.array([x["tracking_error"] for x in r], float)
        out["per_setpoint"][str(sp)] = {
            "role": ROLE[sp], "n": len(r),
            "tracking_error_mean": round(float(err.mean()), 3), "tracking_error_sd": round(float(err.std(ddof=1)), 3),
            "tracking_error_p90": round(float(np.percentile(err, 90)), 3),
            "mean_load": round(float(np.mean([x["mean_load"] for x in r])), 3),
            "coverage_mean": round(float(np.mean([x["coverage"] for x in r])), 4),
            "coverage_min": round(float(np.min([x["coverage"] for x in r])), 4),
            "liftoff_rollouts": int(sum(x["liftoff_steps"] > 0 for x in r)),
            "liftoff_steps_total": int(sum(x["liftoff_steps"] for x in r)),
            "aborts": int(sum(x["aborted"] for x in r)), "glitches": int(sum(x["glitch"] for x in r)),
            "not_done": int(sum(not x["done"] for x in r)),
            "steady_sd_mean": round(float(np.mean([x["steady_sd"] for x in r])), 3),
            "peak_ratio_max": round(float(np.max([x["peak_ratio"] for x in r])), 3),
        }
        for m in MATERIALS:
            rm = [x for x in r if x["material"] == m[0]]
            out["per_material_setpoint"][f"{m[0]}@{sp:g}"] = {
                "tracking_error_mean": round(float(np.mean([x["tracking_error"] for x in rm])), 3),
                "steady_sd_mean": round(float(np.mean([x["steady_sd"] for x in rm])), 3),
                "liftoff_rollouts": int(sum(x["liftoff_steps"] > 0 for x in rm)),
                "coverage_mean": round(float(np.mean([x["coverage"] for x in rm])), 4)}
    out["glitch_check"] = {
        "max_wrist_over_load_any_run": round(float(max(x["max_wrist_over_load"] for x in rows)), 3),
        "max_wrist_minus_2load_any_run": round(float(max(x["max_wrist_minus_2load"] for x in rows)), 3),
        "rule": "glitch if |F_wrist| > 2 load + 10 N (wipe_env.GLITCH_WRIST_K, _C)"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results/gate_a")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--old-gains", action="store_true", help="reference run with the old CONTACT_LOAD and PI gains")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(sp, m, k, args.old_gains) for sp in SETPOINTS for m in range(len(MATERIALS)) for k in range(N_SCENES)]
    with Pool(args.workers) as pool:
        rows = pool.map(run, jobs)
    with (args.out / "expert_runs.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = summarize(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for sp, s in summary["per_setpoint"].items():
        print(sp, {k: v for k, v in s.items()})
    print(summary["glitch_check"])


if __name__ == "__main__":
    main()
