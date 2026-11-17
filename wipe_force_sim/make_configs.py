"""Training configs for the two wiping arms x training seeds, derived from the bottle control's config.

    python make_configs.py --dataset wipe_train_200 --seeds 2025 2026 2027
    python make_configs.py --dataset wipe_train_clean_200 --episodes 25 --seeds 2025 2026 2027   # data-size curve

Writes configs/wipe_<n>[_s<k>].json (control: action 9) and configs/wipe_c_<n>[_s<k>].json (instrumented: action 9
+ load). Seed 2025 (the bottle's) gets no suffix, the others _s1, _s2, ... as in the plug sim's replications. Only
these change from bottle_generic_100.json: dataset, image size and crop, state width (24: pose, F/T, area corners),
action width, audio off, steps, seed, names/paths and a PRIVATE Hub repo. The arms differ in the dataset root and
the action width only (asserted); the seeds of one arm differ in the seed only. --episodes N trains on the dataset's
first N episodes (lerobot's dataset.episodes; the run is named after N instead of the dataset's size). Normalisation
stays the full dataset's meta/stats.json, so every size sees the same scaling.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from wipe_env import IMAGE_H, IMAGE_W

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "robot_imitation_glue/ur5station/bottle/configs/bottle_generic_100.json"
OUT = Path(__file__).parent / "configs"
CROP = [int(IMAGE_H * 0.9), int(IMAGE_W * 0.9)]  # the bottle crops 216x288 of 240x320
BASE_SEED = 2025


def _shape(ds: str, key: str) -> int:
    return json.loads((REPO / "datasets/wipe_sim" / ds / "meta/info.json").read_text())["features"][key]["shape"][0]


def make(dataset: str, instrumented: bool, seed: int, steps: int, episodes: int | None = None) -> dict:
    c = copy.deepcopy(json.loads(BASE.read_text()))
    ds = dataset + ("_c" if instrumented else "")
    suffix = "" if seed == BASE_SEED else f"_s{seed - BASE_SEED}"
    tag = dataset.removeprefix("wipe_train_")
    if episodes:
        tag = f"{tag.rsplit('_', 1)[0]}_{episodes}"
    name = f"wipe{'_c' if instrumented else ''}_{tag}{suffix}"
    c["steps"], c["save_freq"], c["seed"] = steps, steps, seed
    c["dataset"].update({"repo_id": ds, "root": f"datasets/wipe_sim/{ds}/", "video_backend": "pyav",
                       "episodes": list(range(episodes)) if episodes else None})
    c["job_name"], c["output_dir"] = name, f"outputs/train/wipe_sim/{name}"
    c["wandb"]["project"] = "wipe_sim"
    p = c["policy"]
    p["input_features"] = {
        "observation.images.wrist_image": {"type": "VISUAL", "shape": [3, IMAGE_H, IMAGE_W]},
        "observation.state": {"type": "STATE", "shape": [_shape(ds, "observation.state")]},
    }
    p["output_features"] = {"action": {"type": "ACTION", "shape": [_shape(ds, "action")]}}
    p["crop_shape"] = CROP
    p["image_pooling"] = "avg"  # what the bottle and plug step B runs used
    p["audio_backbone"] = None
    p["normalization_mapping"].pop("AUDIO", None)
    p["push_to_hub"], p["repo_id"], p["private"] = True, f"ramen-noodels/{name}", True
    return c


def _diff(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            yield from _diff(a.get(k), b.get(k), f"{prefix}{k}.")
    elif a != b:
        yield prefix[:-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wipe_train_200")
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[BASE_SEED])
    ap.add_argument("--episodes", type=int, help="train on the first N episodes only")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for seed in args.seeds:
        control, treat = (make(args.dataset, False, seed, args.steps, args.episodes),
                           make(args.dataset, True, seed, args.steps, args.episodes))
        diff = set(_diff(control, treat))
        assert diff == {"dataset.repo_id", "dataset.root", "job_name", "output_dir",
                        "policy.output_features.action.shape", "policy.repo_id"}, diff
        if seed != args.seeds[0]:
            assert set(_diff(make(args.dataset, False, args.seeds[0], args.steps, args.episodes), control)) == {
                "seed", "job_name", "output_dir", "policy.repo_id"}
        for cfg in (control, treat):
            (OUT / f"{cfg['job_name']}.json").write_text(json.dumps(cfg, indent=2))
            print(f"wrote configs/{cfg['job_name']}.json  seed {seed}  action {cfg['policy']['output_features']['action']['shape']}")


if __name__ == "__main__":
    main()
