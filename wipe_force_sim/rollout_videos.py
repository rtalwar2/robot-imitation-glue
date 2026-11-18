"""Step 7 rollout videos: the 4 models on the same scene (3, 9, 16 N), and each model's worst-tracking rollout.

    python rollout_videos.py --ckpt-dir ../outputs/train/wipe_force_sim [--split train --rollout 0]

Same scene, F/T-error and policy-noise seeds as eval.py (rollout() is reused), but NOT bit-identical to the eval rollout:
GPU inference is not deterministic, and the closed loop amplifies the tiny differences (checked 2026-11-18: same-scene
tracking errors differ by 0.0-4.6 N from the eval rows). Each video is another sample of the policy on that scene;
results/video_traces.json keeps the traces of the rendered runs, next to the eval row's error.
  videos/rollouts_4models_<sp>N.mp4   2 x 2 grid (control / instrumented x perfect / imperfect F/T), load traces
  videos/worst_<run>.mp4              the model's highest-tracking-error rollout in results/eval/<run>.jsonl (no glitch)
  results/video_traces.json           the load traces of the same-scene runs (for report_figures/scripts)
The 3 N grid is the key video (<= 5 MB).
"""

from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"

import argparse
import json
from pathlib import Path

from eval import SEED_BASE, rollout, timeout_s
from policy_obs import PolicyObservation
from policy_runner import PolicyRunner
from videos import Recorder, compose
from wipe_env import SPLITS, WipeEnv, sample_episode

HERE = Path(__file__).resolve().parent
RUNS = {"wf_100": ("ctrl, perfect F/T", False), "wf_c_100": ("instr, perfect F/T", False),
        "wf_imp_100": ("ctrl, imperfect F/T", True), "wf_imp_c_100": ("instr, imperfect F/T", True)}


def ckpt(d: Path, run: str) -> Path:
    return d / run / "checkpoints/200000/pretrained_model"


def record(policy, run, imperfect, seed, split, sp, label):
    env = WipeEnv(render=True)
    rec = Recorder(env, label, sp)
    row = rollout(env, policy, PolicyObservation(imperfect), seed, sample_episode(seed, SPLITS[split]), sp, timeout_s(),
                  record=rec)
    rec.close()
    return rec, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, default=HERE.parent / "outputs/train/wipe_force_sim")
    ap.add_argument("--split", default="train")
    ap.add_argument("--rollout", type=int, default=0)
    ap.add_argument("--setpoints", type=float, nargs="+", default=[3.0, 9.0, 16.0])
    args = ap.parse_args()
    (HERE / "videos").mkdir(exist_ok=True)
    policies = {r: PolicyRunner(ckpt(args.ckpt_dir, r)) for r in RUNS}
    seed = SEED_BASE[args.split] + args.rollout
    traces = {"split": args.split, "rollout": args.rollout, "seed": seed, "runs": {}}
    for sp in args.setpoints:
        recs = []
        for r, (label, imp) in RUNS.items():
            rec, row = record(policies[r], r, imp, seed, args.split, sp, f"{label}  {sp:g} N")
            recs.append(rec)
            traces["runs"][f"{r}@{sp:g}"] = {"loads": rec.loads, "tracking_error": row["tracking_error"],
                                              "success": row["success"], "material": row["material"]}
            print(f"{r} {sp:g} N: err {row['tracking_error']} success {row['success']} coverage {row['coverage']}")
        out = HERE / f"videos/rollouts_4models_{sp:g}N.mp4"
        compose(recs, out, cols=2, crf=30)
        print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")
    for r, (label, imp) in RUNS.items():
        rows = [json.loads(x) for x in (HERE / f"results/eval/{r}.jsonl").open()]
        rows = [x for x in rows if not x["glitch"]]  # glitch force numbers are sim artefacts (analyze.py)
        w = max(rows, key=lambda x: x["tracking_error"] if x["tracking_error"] is not None else x["setpoint"])
        rec, row = record(policies[r], r, imp, w["seed"], w["split"], w["setpoint"],
                          f"{label} worst: {w['split']} #{w['rollout']} {w['setpoint']:g} N")
        traces["runs"][f"worst_{r}"] = {"loads": rec.loads, "setpoint": w["setpoint"], "seed": w["seed"],
                                        "tracking_error": row["tracking_error"], "eval_tracking_error": w["tracking_error"]}
        compose([rec], HERE / f"videos/worst_{r}.mp4")
        print(f"worst {r}: {w['split']} #{w['rollout']} {w['setpoint']:g} N err {w['tracking_error']} (re-run {row['tracking_error']})")
    (HERE / "results/video_traces.json").write_text(json.dumps(traces))


if __name__ == "__main__":
    main()
