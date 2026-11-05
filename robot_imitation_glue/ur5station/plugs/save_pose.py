"""
Save ur_left's current joint configuration as a named pose for pick_lube_hover.py (read-only: RTDE receive only, the
arm never moves). Freedrive the arm there from the pendant first.

    python -m robot_imitation_glue.ur5station.plugs.save_pose lubricant         # above the lubricant (replaces it)
    python -m robot_imitation_glue.ur5station.plugs.save_pose viewpoint         # adds a big-tag search viewpoint
    python -m robot_imitation_glue.ur5station.plugs.save_pose --list
    python -m robot_imitation_glue.ur5station.plugs.save_pose --clear-viewpoints

Lubricant: the plug is dipped straight down from this pose until contact, so put the gripper, tool pointing down, a
few cm above the lubricant. Viewpoints: wrist-camera views of the big tag, tried in the order recorded after the home
pose; record them with the tag clearly in view (closer and more head-on is more accurate) and in an order that makes
sense to travel.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

LEFT_ROBOT_IP = "10.42.0.163"
POSES_PATH = "outputs/plugs/poses.json"


def load_poses(path=POSES_PATH):
    path = Path(path)
    if not path.exists():
        return {"lubricant": None, "tag_viewpoints": []}
    with open(path) as f:
        return json.load(f)


def save_poses(poses, path=POSES_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(poses, f, indent=2)
    tmp.replace(path)


def describe(poses):
    lube = poses.get("lubricant")
    print(f"lubricant: {np.round(lube['tcp_pose_rotvec'][:3], 3).tolist() if lube else 'not recorded'} m")
    for i, view in enumerate(poses.get("tag_viewpoints", [])):
        print(f"viewpoint {i}: tcp {np.round(view['tcp_pose_rotvec'][:3], 3).tolist()} m ({view['captured_at']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=["lubricant", "viewpoint"])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--clear-viewpoints", action="store_true")
    parser.add_argument("--poses", default=POSES_PATH)
    parser.add_argument("--robot-ip", default=LEFT_ROBOT_IP)
    args = parser.parse_args()

    poses = load_poses(args.poses)
    if args.clear_viewpoints:
        poses["tag_viewpoints"] = []
        save_poses(poses, args.poses)
        print("viewpoints cleared")
    if args.what is None:
        describe(poses)
        return

    from rtde_receive import RTDEReceiveInterface

    receive = RTDEReceiveInterface(args.robot_ip)
    entry = {
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tcp_pose_rotvec": list(receive.getActualTCPPose()),
        "joint_configuration": list(receive.getActualQ()),
    }
    receive.disconnect()
    if args.what == "lubricant":
        poses["lubricant"] = entry
    else:
        poses.setdefault("tag_viewpoints", []).append(entry)
    save_poses(poses, args.poses)
    describe(poses)


if __name__ == "__main__":
    main()
