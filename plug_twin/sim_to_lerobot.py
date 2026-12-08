"""Write the twin's sim demos (twin_b/sim_demos.py, out/sim_demos/*.npz) as a raw LeRobot dataset with the real plug
dataset's keys, so prepare_dataset builds the training data exactly as for the real demos; plus the seat labels JSON
(the twin's seat frame per episode) for prepare_dataset --seated-labels.

    uv run --frozen python plug_twin/sim_to_lerobot.py <out dataset dir> [--all] [--sim-dir out/sim_demos]
    (default: only episodes that seat; --shard k/n writes one contiguous block, for parallel export + aggregate)
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from robot_imitation_glue.dataset_recorder import LeRobotDatasetRecorder
from robot_imitation_glue.preprocessing import euler_state_to_se3

SIM_DIR = Path(__file__).resolve().parent / "out/sim_demos"


def hole_in_tcp(hole6, tcp_T):
    n = np.asarray(hole6[3:], float)
    n /= np.linalg.norm(n)
    x = np.cross([0, 1, 0], n)
    x /= np.linalg.norm(x)
    H = np.eye(4)
    H[:3, :3] = np.column_stack([x, np.cross(n, x), n])
    H[:3, 3] = hole6[:3]
    in_tcp = np.linalg.inv(tcp_T) @ H
    return np.concatenate([in_tcp[:3, 3], in_tcp[:3, 2]]).astype(np.float32)


def frames(z, info):
    hole6 = np.asarray(info["hole"], np.float32)
    for t in range(len(z["robot_pose"])):
        pose = z["robot_pose"][t].astype(np.float32)
        grip = z["gripper_state"][t].astype(np.float32).ravel()
        spec = z["spectogram_values"][t].astype(np.float32) / 255.0
        obs = {
            "wrist_image": z["wrist_image"][t],
            "scene_image": z["scene_image"][t],
            "spectogram_values": np.repeat(spec[:, :, None], 3, axis=2),
            "state": np.concatenate([pose, grip]).astype(np.float32),
            "robot_pose": pose,
            "gripper_state": grip,
            "wrench_corrected": z["wrench_corrected"][t].astype(np.float32),
            "hole": hole6,
            "hole_in_tcp": hole_in_tcp(hole6, euler_state_to_se3(pose)),
            "target_pose": z["target_pose"][t].astype(np.float32),
            "target_gripper": np.array([z["target_gripper"][t]], np.float32),
            "twin_plug_state": np.array([z["plug_state"][t]], np.float32),
        }
        action = np.concatenate([obs["target_pose"], obs["target_gripper"]]).astype(np.float32)
        yield obs, action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--all", action="store_true", help="also the episodes the twin never seats")
    ap.add_argument("--sim-dir", type=Path, default=SIM_DIR)
    ap.add_argument("--shard", default="0/1", help="k/n: write only the k-th of n contiguous blocks of the files")
    a = ap.parse_args()
    files = sorted(glob.glob(str(a.sim_dir / "ep*.npz")))
    k_shard, n_shard = map(int, a.shard.split("/"))
    files = list(np.array_split(np.array(files, dtype=object), n_shard)[k_shard])
    recorder, labels, n = None, {}, 0
    for f in files:
        z = np.load(f)
        info = json.loads(str(z["info"]))
        if not (a.all or info["seated_end"]):
            continue
        for k, (obs, action) in enumerate(frames(z, info)):
            if recorder is None:
                recorder = LeRobotDatasetRecorder(obs, action, a.out, a.out.name, fps=10)
            recorder.record_step(obs, action)
        recorder.set_episode_success(info["seated_end"])
        recorder.save_episode()
        labels[str(n)] = {"seated_frame": info["seated_frame"], "sim_seed": info["seed"],
                          "source_episode": info["source_episode"]}  # fmt: skip
        n += 1
        print(f"{Path(f).name} -> episode {n - 1}", flush=True)
    recorder.finish_recording()
    json.dump(labels, open(a.out / "seat_labels.json", "w"), indent=1)
    print(f"{n} episodes, seat labels in {a.out / 'seat_labels.json'}")


if __name__ == "__main__":
    main()
