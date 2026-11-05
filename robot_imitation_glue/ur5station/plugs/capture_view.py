"""
Save ur_left's current pose and one wrist-camera frame (read-only: RTDE receive interface only, the arm never moves).

    python -m robot_imitation_glue.ur5station.plugs.capture_view --name plate_view

Writes OUTPUT_DIR/<name>/image.png (RGB frame as BGR png, 1280x720), depth.npy (median of N_DEPTH_FRAMES aligned
depth maps, metres, 0 = invalid), camera_intrinsics.json, and robot_pose.json:
TCP pose (4x4, base frame), joint configuration (rad) and the camera pose in the base frame (via the hand-eye
calibration), so the view can be returned to with move_to_joint_configuration and pixels can be back-projected.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import register_holes

LEFT_ROBOT_IP = "10.42.0.163"
OUTPUT_DIR = "outputs/plugs"
NAME = "plate_view"
N_DEPTH_FRAMES = 10


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--camera-pose", default=str(register_holes.CAMERA_POSE_PATH))
    parser.add_argument("--robot-ip", default=LEFT_ROBOT_IP)
    args = parser.parse_args()

    from airo_dataset_tools.data_parsers.pose import Pose
    from airo_spatial_algebra import SE3Container
    from rtde_receive import RTDEReceiveInterface

    with open(args.camera_pose) as f:
        tcp_to_camera = Pose.model_validate_json(f.read()).as_homogeneous_matrix()

    receive = RTDEReceiveInterface(args.robot_ip)
    tcp = receive.getActualTCPPose()
    tcp_pose = SE3Container.from_rotation_vector_and_translation(
        np.array(tcp[3:]), np.array(tcp[:3])
    ).homogeneous_matrix
    joints = list(receive.getActualQ())
    receive.disconnect()

    camera = register_holes.WristCamera(depth=True)
    depths = []
    for _ in range(N_DEPTH_FRAMES):
        image_bgr = camera.get_bgr()
        depths.append(camera.get_depth())
    depth = np.median(np.stack(depths), axis=0).astype(np.float32)
    intrinsics = camera.intrinsics_matrix()

    out = Path(args.output_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "image.png"), image_bgr)
    np.save(out / "depth.npy", depth)
    with open(out / "camera_intrinsics.json", "w") as f:
        json.dump({"K": np.asarray(intrinsics).tolist(), "width": image_bgr.shape[1], "height": image_bgr.shape[0]}, f)
    with open(out / "robot_pose.json", "w") as f:
        json.dump(
            {
                "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "robot_ip": args.robot_ip,
                "tcp_pose_in_base": tcp_pose.tolist(),
                "joint_configuration": joints,
                "camera_pose_in_base": (tcp_pose @ tcp_to_camera).tolist(),
                "camera_pose_path": args.camera_pose,
                "exposure_gain": None if camera.exposure_gain is None else list(camera.exposure_gain),
            },
            f,
            indent=2,
        )
    print(f"saved {out}: tcp at {np.round(tcp_pose[:3, 3], 4)} m, joints {np.round(joints, 3).tolist()} rad")


if __name__ == "__main__":
    main()
