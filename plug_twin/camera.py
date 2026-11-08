"""The wrist D435 camera model of the twin: intrinsics at the recorded 320x180 resolution and the hand-eye pose.

Intrinsics: 1280x720 colour, fx = fy ~ 931 px, principal point at the centre, zero distortion (memory note
2026-10-23), scaled by 1/4. Extrinsics: `camera_pose_left_wrist.json` = the camera pose in the TCP frame (OpenCV
convention: z forward, y down).
"""

import json

import numpy as np
from scipy.spatial.transform import Rotation

CAMERA_POSE_JSON = "robot_imitation_glue/ur5station/plugs/camera_pose_left_wrist.json"
WIDTH, HEIGHT = 320, 180
FX = FY = 931.0 / 4
CX, CY = (WIDTH - 1) / 2, (HEIGHT - 1) / 2
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])


def tcp_T_camera(path=CAMERA_POSE_JSON) -> np.ndarray:
    data = json.load(open(path))
    p, r = data["position_in_meters"], data["rotation_euler_xyz_in_radians"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [r["roll"], r["pitch"], r["yaw"]]).as_matrix()
    T[:3, 3] = [p["x"], p["y"], p["z"]]
    return T


def base_T_tcp(robot_pose) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", robot_pose[3:6]).as_matrix()
    T[:3, 3] = robot_pose[:3]
    return T


def project(points_base, robot_pose, T_tcp_cam=None) -> np.ndarray:
    """(N, 2) pixel coordinates of base-frame points (N, 3) in the wrist image (NaN behind the camera)."""
    T_tcp_cam = tcp_T_camera() if T_tcp_cam is None else T_tcp_cam
    cam_T_base = np.linalg.inv(base_T_tcp(robot_pose) @ T_tcp_cam)
    p = (cam_T_base[:3, :3] @ np.asarray(points_base, float).T).T + cam_T_base[:3, 3]
    uv = (K @ p.T).T
    out = uv[:, :2] / uv[:, 2:3]
    out[p[:, 2] <= 0] = np.nan
    return out
