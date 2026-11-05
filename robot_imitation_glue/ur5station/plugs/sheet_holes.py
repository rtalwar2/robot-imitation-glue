"""Hole registry for the car-sheet plug task: pose math and the JSON file format. No hardware imports.

Frames: `base` = ur_left's base frame; `sheet` = the big ArUco tag on the sheet. A hole's pose is the small tag's
pose while it lay on that hole: origin at the hole centre, +z along the sheet normal (out of the sheet), x along the
small tag's printed x axis (only meaningful for the oval holes if the tag was aligned with the oval).
"""

import json
import time
from pathlib import Path

import numpy as np

PLUG_TYPES = ("white", "big_oval_black", "small_oval_black", "big_round_black")


def project_to_rotation(matrix):
    """Nearest proper rotation (SVD), e.g. for a sum of rotations or a drifted product."""
    u, _, vt = np.linalg.svd(matrix)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return rotation


def rotation_angle_deg(rotation_a, rotation_b):
    cos = (np.trace(rotation_a.T @ rotation_b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def average_poses(poses):
    """Mean of 4x4 poses (chordal mean for the rotation) plus its spread.

    Returns (mean_pose, position_std_mm, max_rotation_deviation_deg)."""
    poses = np.asarray(poses)
    mean = np.eye(4)
    mean[:3, 3] = poses[:, :3, 3].mean(axis=0)
    mean[:3, :3] = project_to_rotation(poses[:, :3, :3].sum(axis=0))
    position_std_mm = float(np.linalg.norm(poses[:, :3, 3].std(axis=0)) * 1000)
    max_rotation_deg = max(rotation_angle_deg(mean[:3, :3], pose[:3, :3]) for pose in poses)
    return mean, position_std_mm, max_rotation_deg


def relative_pose(reference_pose, pose):
    """`pose` expressed in the frame of `reference_pose` (both in the same parent frame)."""
    result = np.linalg.inv(reference_pose) @ pose
    result[:3, :3] = project_to_rotation(result[:3, :3])
    return result


def normal_angle_deg(pose_a, pose_b):
    """Angle between the +z axes (the sheet normals) of two poses."""
    return float(np.degrees(np.arccos(np.clip(pose_a[:3, 2] @ pose_b[:3, 2], -1.0, 1.0))))


def new_registry(big_marker_id, big_marker_size, small_marker_id, small_marker_size, camera_pose_path):
    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "camera_pose_path": str(camera_pose_path),
        "big_marker": {"id": big_marker_id, "size_m": big_marker_size, "pose_in_base": None},
        "small_marker": {"id": small_marker_id, "size_m": small_marker_size},
        "holes": [],
    }


def make_hole(index, pose_in_base, n_frames, position_std_mm, rotation_spread_deg, pose_in_sheet_same_image=None):
    return {
        "index": index,
        "plug": None,  # one of PLUG_TYPES, filled in later
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pose_in_base": pose_in_base.tolist(),
        "pose_in_sheet": None,  # filled by update_sheet_poses once the big tag is captured
        # hand-eye-free cross-check: both tags in the same images, so the robot pose and hand-eye cancel out
        "pose_in_sheet_same_image": None if pose_in_sheet_same_image is None else pose_in_sheet_same_image.tolist(),
        "n_frames": n_frames,
        "position_std_mm": position_std_mm,
        "rotation_spread_deg": rotation_spread_deg,
    }


def update_sheet_poses(registry):
    """(Re)compute every hole's pose in the sheet frame from the big tag's base pose."""
    big_pose = registry["big_marker"]["pose_in_base"]
    if big_pose is None:
        return
    big_pose = np.asarray(big_pose)
    for hole in registry["holes"]:
        hole["pose_in_sheet"] = relative_pose(big_pose, np.asarray(hole["pose_in_base"])).tolist()


def load_registry(path):
    with open(path) as f:
        return json.load(f)


def save_registry(registry, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(registry, f, indent=2)
    tmp.replace(path)


def implied_scale(camera_a, marker_a, camera_b, marker_b):
    """Scale factor f on the assumed marker size that best reconciles one marker seen from two camera positions.

    A wrong marker size s scales the estimated distance along each viewing ray by s_assumed / s_true, so the true
    position is camera + f * (estimate - camera) with f = s_true / s_assumed for both views. Least squares in f;
    only meaningful when the two camera positions are well apart (returns None for a baseline < 5 cm)."""
    camera_a, marker_a, camera_b, marker_b = (np.asarray(v, float) for v in (camera_a, marker_a, camera_b, marker_b))
    if np.linalg.norm(camera_a - camera_b) < 0.05:
        return None
    direction = (marker_a - camera_a) - (marker_b - camera_b)
    return float(direction @ (camera_b - camera_a) / (direction @ direction))


def hover_pose(hole_pose, current_tcp_pose, height):
    """TCP pose `height` above the hole along its normal, tool z pointing into the hole (along -normal).

    The orientation is the smallest rotation of the current TCP orientation that achieves that, so the gripper keeps
    its current yaw about the approach axis (the plug's rotation is left to the policy)."""
    hole_pose = np.asarray(hole_pose, float)
    current = np.asarray(current_tcp_pose, float)
    approach = -hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    tool_z = current[:3, 2]
    axis = np.cross(tool_z, approach)
    sin, cos = np.linalg.norm(axis), float(tool_z @ approach)
    if sin < 1e-9:
        if cos > 0:
            align = np.eye(3)
        else:  # tool points straight away from the hole: turn 180 deg about the tool's x axis
            x = current[:3, 0]
            align = 2 * np.outer(x, x) - np.eye(3)
    else:
        k = axis / sin
        skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        align = np.eye(3) + sin * skew + (1 - cos) * skew @ skew
    pose = np.eye(4)
    pose[:3, :3] = project_to_rotation(align @ current[:3, :3])
    pose[:3, 3] = hole_pose[:3, 3] + hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2]) * height
    return pose


def height_above_hole(hole_pose, point):
    """Signed distance of `point` above the hole's plane, along the hole normal."""
    hole_pose = np.asarray(hole_pose, float)
    return float((np.asarray(point, float) - hole_pose[:3, 3]) @ hole_pose[:3, 2])


def hole_pose_from_sheet(big_marker_pose_in_base, hole):
    """A hole's base-frame pose for the sheet where the big tag is now (its registered pose relative to the tag)."""
    pose = np.asarray(big_marker_pose_in_base, float) @ np.asarray(hole["pose_in_sheet"], float)
    pose[:3, :3] = project_to_rotation(pose[:3, :3])
    return pose


def holes_for_plug(registry, plug_type):
    """Indices of the registered holes this plug type goes into."""
    return [hole["index"] for hole in registry["holes"] if hole.get("plug") == plug_type]


def resolve_target_hole(registry, plug_type, hole_index=None):
    """The hole a plug of `plug_type` should go into. Raises ValueError if that is not unambiguous.

    `hole_index` picks one when the type fits several holes; it must be one of them. Without it, the type must fit
    exactly one hole."""
    candidates = holes_for_plug(registry, plug_type)
    if not candidates:
        raise ValueError(f"no registered hole takes a {plug_type} plug")
    if hole_index is not None:
        if hole_index not in candidates:
            raise ValueError(f"hole {hole_index} does not take a {plug_type} plug; holes that do: {candidates}")
        return hole_index
    if len(candidates) > 1:
        raise ValueError(f"a {plug_type} plug fits holes {candidates}: choose one (--hole / TARGET_HOLE)")
    return candidates[0]
