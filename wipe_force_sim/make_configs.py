"""lerobot-train configs of the 4 arms (PLAN §3, §7 step 6), from the bottle control's config.

    python make_configs.py --dataset wipe_force_100 [--steps 200000 --seed 2025]

Writes configs/<run>.json for
    wf_100         control,      perfect F/T    datasets/wipe_force_sim/wipe_force_100
    wf_c_100       instrumented, perfect F/T    ..._c      (action 9 + load)
    wf_imp_100     control,      imperfect F/T  ..._imp
    wf_imp_c_100   instrumented, imperfect F/T  ..._imp_c
Base: ~/robot-imitation-glue/.../bottle_generic_100.json (ResNet-18, AdamW, batch 32, horizon 16, 2 obs steps, 8
executed). Changed: policy type `diffusion` (upstream v0.6.1 of the plugs fork; no audio), policy fields the
`diffusion` config does not have are dropped (the audio ones; printed), inputs = wrist image 180 x 320 (crop 90%:
162 x 288) + observation.state (28), UMI relative actions with the plug convention
(relative_actions_reference_key = observation.eef_pose, rot6d; checked against the dataset's
action_representation.json), steps, seed, names/paths, no Hub push. The 4 configs differ only in the dataset and the
action width (asserted).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASE = Path.home() / "robot-imitation-glue/robot_imitation_glue/ur5station/bottle/configs/bottle_generic_100.json"
OUT = HERE / "configs"
ARMS = {"": "", "_c": "c_", "_imp": "imp_", "_imp_c": "imp_c_"}  # dataset suffix -> run infix


def make(dataset: str, suffix: str, steps: int, seed: int) -> tuple[str, dict]:
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

    ds = dataset + suffix
    root = REPO / "datasets/wipe_force_sim" / ds
    feat = json.loads((root / "meta/info.json").read_text())["features"]
    rel = json.loads((root / "action_representation.json").read_text())
    run = f"wf_{ARMS[suffix]}{dataset.removeprefix('wipe_force_')}"
    c = copy.deepcopy(json.loads(BASE.read_text()))
    c["steps"], c["save_freq"], c["seed"] = steps, 50000, seed
    c.pop("eval_freq", None)
    c.pop("eval", None)
    c["dataset"].update({"repo_id": ds, "root": f"datasets/wipe_force_sim/{ds}/", "video_backend": "pyav", "episodes": None})
    c["job_name"], c["output_dir"] = run, f"outputs/train/wipe_force_sim/{run}"
    c["wandb"]["project"] = "wipe_force_sim"
    fields = {f.name for f in dataclasses.fields(DiffusionConfig)}
    p = c["policy"]
    dropped = sorted(k for k in p if k not in fields and k != "type")
    p = {k: v for k, v in p.items() if k in fields or k == "type"}
    p["type"] = "diffusion"
    h, w = feat["observation.images.wrist_image"]["shape"][1:]
    p["input_features"] = {
        "observation.images.wrist_image": {"type": "VISUAL", "shape": [3, h, w]},
        "observation.state": {"type": "STATE", "shape": feat["observation.state"]["shape"]},
    }
    p["output_features"] = {"action": {"type": "ACTION", "shape": feat["action"]["shape"]}}
    p["crop_shape"] = [int(h * 0.9), int(w * 0.9)]
    p["use_relative_actions"] = True
    p["relative_actions_reference_key"] = rel["reference_pose_key"]
    assert rel["reference_pose_key"] == "observation.eef_pose" and rel["pose_layout"] == "rot6d"
    for k in ("horizon", "n_obs_steps", "drop_n_last_frames"):
        assert p[k] == rel[k], (k, p[k], rel[k])
    p["normalization_mapping"].pop("AUDIO", None)
    p["push_to_hub"] = False
    p.pop("repo_id", None)
    c["policy"] = p
    return run, c, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wipe_force_100")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    configs = {}
    for suffix in ARMS:
        run, c, dropped = make(args.dataset, suffix, args.steps, args.seed)
        configs[run] = c
        (OUT / f"{run}.json").write_text(json.dumps(c, indent=2) + "\n")
        print(f"{run}: dataset {c['dataset']['repo_id']}, action {c['policy']['output_features']['action']['shape']}, "
              f"crop {c['policy']['crop_shape']}; dropped policy fields {dropped}")

    def strip(c):
        c = copy.deepcopy(c)
        for k in ("job_name", "output_dir"):
            c.pop(k)
        c["dataset"].pop("repo_id"), c["dataset"].pop("root"), c["policy"].pop("output_features")
        return c
    ref = strip(next(iter(configs.values())))
    assert all(strip(c) == ref for c in configs.values()), "arms differ in more than dataset + action width"


if __name__ == "__main__":
    main()
