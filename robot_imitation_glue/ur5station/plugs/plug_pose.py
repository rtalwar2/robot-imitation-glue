"""
Pose of a dropped white plug (head centre and normal) from two oblique wrist-camera views (Raman, 2026-12-10).

The head rim is a 23.5 mm circle. Its outline in each view (SAM 3 mask) is fitted by the projected circle: centre (3)
and normal (2) in base, least squares on the outline's distance transform. Seen straight on, a 10 deg tilt changes the
outline by < 2 % (< 1 px from the hole check's 25 cm); 30 deg off it changes it by ~8 %. So both views look 30 deg off
the hole normal, 90 deg apart in azimuth, which also removes the mirror ambiguity of a single view.

    python -m robot_imitation_glue.ur5station.plugs.plug_pose --log outputs/plugs/tool_runs/<stamp>/log.json
        # look only (no contact) at the plug on that run's checked hole; prints the pose, saves the overlays
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

HEAD_RADIUS_M = 0.01175  # white plug head, 23.5 mm
# head semi-axes (m, major then minor) and SAM 3 prompt per plug type; ovals also fit the head's turn about its normal
HEADS = {
    "white": ((HEAD_RADIUS_M, HEAD_RADIUS_M), "white round cap"),
    "big_round_black": ((0.0155, 0.0155), "black rubber grommet"),
    "small_oval_black": ((0.0135, 0.0115), "black rubber grommet"),
    "big_oval_black": ((0.018, 0.0155), "black rubber grommet"),  # 0.73 on a dropped oval ("grommet": none)
}
HEAD_ABOVE_HOLE_M = 0.008  # first guess of the rim above the hole plane (dropped, not pushed)
VIEW_TILT_DEG, VIEW_DISTANCE_M = 25.0, 0.30  # 2026-12-10: from 25 cm the gripper hit the sheet next to hole 2
# every corner of a box around the fingertips (+-5 cm, the gripper's fingers and pads) this far above the hole plane
GRIPPER_BOX_M, FLANGE_TO_FINGERTIPS_M, VIEW_MIN_CLEARANCE_M = 0.05, 0.193, 0.10
# views are searched (azimuth steps from the hover heading), kept only if their IK is near the hole's hover joints:
# 2026-12-10 a fixed -45 deg view at 30 deg tilt folded the elbow to -2.82 rad and the wrist hit the shoulder
VIEW_AZIMUTH_STEP_DEG, VIEW_MIN_SEPARATION_DEG = 15.0, 60.0
VIEW_MAX_JOINT_DEV_RAD, VIEW_MIN_ELBOW_RAD, VIEW_JOINT_SPEED = 0.4, -2.6, 0.3  # elbow: more negative = folded
PROMPT, MIN_SCORE = "white round cap", 0.4  # SAM 3: 0.70 on the plug in a hole, 30 deg off ("grommet": nothing)
MAX_TILT_DEG, MAX_OFFSET_M, MAX_RESIDUAL_PX = 25.0, 0.012, 3.0  # beyond any of these the fit is not used
RIM_POINTS = 72


def frame(normal):
    """Two unit vectors perpendicular to `normal` and to each other."""
    n = normal / np.linalg.norm(normal)
    e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def rim(centre, normal, radii=(HEAD_RADIUS_M, HEAD_RADIUS_M), major=None, count=RIM_POINTS):
    """Points on the head rim: an ellipse with semi-axes `radii`, the first along `major` (projected into the rim's
    plane; any direction if None)."""
    n = normal / np.linalg.norm(normal)
    if major is None:
        e1, e2 = frame(n)
    else:
        e1 = major - (major @ n) * n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
    t = np.linspace(0.0, 2 * np.pi, count, endpoint=False)
    return centre + np.outer(radii[0] * np.cos(t), e1) + np.outer(radii[1] * np.sin(t), e2)


def project(points, camera_pose, intrinsics):
    p = (np.linalg.inv(camera_pose) @ np.c_[points, np.ones(len(points))].T)[:3]
    uv = intrinsics @ p
    return (uv[:2] / uv[2]).T


def view_pose(centre, normal, heading, azimuth_deg, tilt_deg=VIEW_TILT_DEG, distance=VIEW_DISTANCE_M):
    """Camera pose looking at `centre`, `tilt_deg` off `normal`, from the side `azimuth_deg` away from `heading` (camera
    x kept as close to `heading` as the view allows, so the wrist turns little)."""
    n = normal / np.linalg.norm(normal)
    h = heading - (heading @ n) * n
    h /= np.linalg.norm(h)
    a, t = np.radians(azimuth_deg), np.radians(tilt_deg)
    side = np.cos(a) * h + np.sin(a) * np.cross(n, h)
    back = np.cos(t) * n + np.sin(t) * side  # plug -> camera
    z = -back
    x = heading - (heading @ z) * z
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    pose[:3, 3] = centre + distance * back
    return pose


def outline(image, predicted, expected_px, prompt=PROMPT):
    """The SAM 3 mask nearest the predicted head centre with a plausible size, or None."""
    from robot_imitation_glue.ur5station.plugs import plug_sam3

    best = None
    for mask, score in plug_sam3.masks(image, prompt, MIN_SCORE):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if not 0.4 * expected_px < area < 2.0 * expected_px or len(contour) < 20:
            continue
        m = cv2.moments(contour)
        distance = float(np.hypot(m["m10"] / m["m00"] - predicted[0], m["m01"] / m["m00"] - predicted[1]))
        if distance < 80 and (best is None or distance < best[0]):
            best = (distance, contour, score)
    return None if best is None else (best[1], best[2])


def fit(contours, camera_poses, intrinsics, hole_pose, shape, radii=(HEAD_RADIUS_M, HEAD_RADIUS_M), major=None):
    """Plug head (centre, normal) whose projected rim lies on every view's outline; an oval (radii differ) also fits
    its turn about the normal from `major` (the hole's major axis). Returns (centre, normal, rms px, major or None)."""
    oval = radii[0] != radii[1]
    if oval and major is None:
        major = hole_pose[:3, 0]
    n0 = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    hx, hy = hole_pose[:3, 0], hole_pose[:3, 1]
    c0 = hole_pose[:3, 3] + HEAD_ABOVE_HOLE_M * n0
    fields = []
    for contour in contours:
        edge = np.full(shape, 255, np.uint8)
        cv2.drawContours(edge, [contour], -1, (0,), 1)
        fields.append(cv2.distanceTransform(edge, cv2.DIST_L2, 5))

    def unpack(p):
        normal = n0 + p[3] * hx + p[4] * hy
        normal /= np.linalg.norm(normal)
        if not oval:
            return c0 + p[:3], normal, None
        e1 = major - (major @ normal) * normal
        e1 /= np.linalg.norm(e1)
        return c0 + p[:3], normal, np.cos(p[5]) * e1 + np.sin(p[5]) * np.cross(normal, e1)

    def residuals(p):
        centre, normal, axis = unpack(p)
        out = []
        for field, pose in zip(fields, camera_poses):
            uv = project(rim(centre, normal, radii, axis), pose, intrinsics)
            out.append(map_coordinates(field, [uv[:, 1], uv[:, 0]], order=1, mode="nearest"))
        return np.concatenate(out)

    best = None
    for ax in (-0.25, 0.0, 0.25):  # the mirror solutions: start from both sides
        for ay in (-0.25, 0.0, 0.25):
            start = [0, 0, 0, ax, ay] + ([0.0] if oval else [])
            scale = [0.003, 0.003, 0.003, 0.1, 0.1] + ([0.1] if oval else [])
            r = least_squares(residuals, start, x_scale=scale, loss="soft_l1", f_scale=2.0)
            if best is None or r.cost < best.cost:
                best = r
    centre, normal, axis = unpack(best.x)
    return centre, normal, float(np.sqrt(np.mean(residuals(best.x) ** 2))), axis


def summary(centre, normal, hole_pose, rms):
    n0 = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    off = centre - hole_pose[:3, 3]
    return {
        "centre_m": centre.tolist(),
        "normal": normal.tolist(),
        "tilt_deg": float(np.degrees(np.arccos(np.clip(normal @ n0, -1, 1)))),
        "tilt_xy_deg": [float(np.degrees(np.arcsin(normal @ hole_pose[:3, k]))) for k in (0, 1)],  # hole x, y
        "offset_hole_xy_mm": [float(off @ hole_pose[:3, 0] * 1000), float(off @ hole_pose[:3, 1] * 1000)],
        "height_mm": float(off @ n0 * 1000),
        "rms_px": rms,
    }


def usable(result):
    """None if the fit can be used, else why not."""
    if result["rms_px"] > MAX_RESIDUAL_PX:
        return f"outline fit {result['rms_px']:.1f} px rms"
    if result["tilt_deg"] > MAX_TILT_DEG:
        return f"tilt {result['tilt_deg']:.0f} deg"
    if np.hypot(*result["offset_hole_xy_mm"]) > MAX_OFFSET_M * 1000:
        return f"{np.hypot(*result['offset_hole_xy_mm']):.1f} mm off the hole"
    return None


def clearance(flange, hole_pose):
    """Lowest corner of the box around the fingertips, height above the hole plane (m)."""
    n = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    b = GRIPPER_BOX_M
    corners = [flange[:3, 3] + flange[:3, :3] @ [x, y, z] for x in (-b, b) for y in (-b, b)
               for z in (FLANGE_TO_FINGERTIPS_M - 2 * b, FLANGE_TO_FINGERTIPS_M + 0.01)]  # fmt: skip
    return min(float((c - hole_pose[:3, 3]) @ n) for c in corners)


def plan_views(ur_left, tcp_to_camera, target, normal, heading, q_ref, hole_pose):
    """Two view joint configurations: every azimuth step whose IK is within VIEW_MAX_JOINT_DEV_RAD of `q_ref` on base..wrist
    2, with the elbow no more folded than VIEW_MIN_ELBOW_RAD; the pair nearest 90 deg apart (>= VIEW_MIN_SEPARATION_DEG)
    and then closest to `q_ref`. Returns [(azimuth, q), (azimuth, q)] or None."""
    ok = []
    n = normal / np.linalg.norm(normal)
    h0 = heading - (heading @ n) * n
    h0 /= np.linalg.norm(h0)
    # the camera roll matters too (the gripper hangs ~7 cm to one side of the camera): heading (roll) and view direction
    # are both searched; `direction` is the view side as an angle about the normal from the hover heading
    for roll in np.arange(0.0, 360.0, VIEW_AZIMUTH_STEP_DEG * 2):
        r = np.radians(roll)
        rolled = np.cos(r) * h0 + np.sin(r) * np.cross(n, h0)
        for azimuth in np.arange(-180.0, 180.0, VIEW_AZIMUTH_STEP_DEG):
            flange = view_pose(target, normal, rolled, azimuth) @ np.linalg.inv(tcp_to_camera)
            if clearance(flange, hole_pose) < VIEW_MIN_CLEARANCE_M:
                continue
            try:
                q = np.asarray(ur_left.inverse_kinematics(flange, [float(v) for v in q_ref]), float)
            except Exception:
                continue
            if q.shape != (6,):
                continue
            # wrist 3 only rolls the camera: the equivalent nearest the reference, and not limited (as in move_near)
            q[5] = min((q[5] + k * 2 * np.pi for k in (-2, -1, 0, 1, 2)), key=lambda w: abs(w - q_ref[5]))
            if np.abs(q - q_ref)[:5].max() <= VIEW_MAX_JOINT_DEV_RAD and q[2] >= VIEW_MIN_ELBOW_RAD:
                ok.append((float((roll + azimuth + 180.0) % 360.0 - 180.0), q))
    pairs = [(a, b) for i, a in enumerate(ok) for b in ok[i + 1 :]
             if min(abs(a[0] - b[0]), 360 - abs(a[0] - b[0])) >= VIEW_MIN_SEPARATION_DEG]  # fmt: skip
    if not pairs:
        return None
    # separation nearest 90 deg (opposite views see the same tilt component twice), in 15 deg bins; then joint change
    return list(max(pairs, key=lambda p: (-round(abs(min(abs(p[0][0] - p[1][0]), 360 - abs(p[0][0] - p[1][0])) - 90) / 15),
                                          -np.abs(p[0][1] - q_ref)[:5].max() - np.abs(p[1][1] - q_ref)[:5].max())))  # fmt: skip


def look(ur_left, camera, tcp_to_camera, hole_pose, q_ref, out_dir, plug_type="white", major_axis=None):
    """From the hole's hover joints `q_ref`: both oblique views (plan_views), back to `q_ref`; the fit and its overlays
    (plug_pose_<k>.png). Returns the summary dict (see usable())."""
    intrinsics = camera.intrinsics_matrix()
    n0 = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    target = hole_pose[:3, 3] + HEAD_ABOVE_HOLE_M * n0
    q_ref = np.asarray(q_ref, float)
    if np.abs(np.asarray(ur_left.get_joint_configuration()) - q_ref).max() > 0.05:
        return {"error": "not at the hole's hover joints: not moving"}
    heading = (ur_left.get_tcp_pose() @ tcp_to_camera)[:3, 0]
    views = plan_views(ur_left, tcp_to_camera, target, n0, heading, q_ref, hole_pose)
    if views is None:
        return {"error": "no two safe views near the hover joints: not moving"}
    images, poses, contours = [], [], []
    for k, (azimuth, q) in enumerate(views):
        ur_left.move_to_joint_configuration(q, joint_speed=VIEW_JOINT_SPEED).wait()
        time.sleep(0.5)
        image = camera.get_bgr()
        pose = ur_left.get_tcp_pose() @ tcp_to_camera
        cv2.imwrite(str(out_dir / f"plug_view_{k}.png"), image)
        predicted = project(target[None], pose, intrinsics)[0]
        (a, b), prompt = HEADS[plug_type]
        expected = np.pi * a * b * (intrinsics[0, 0] / VIEW_DISTANCE_M) ** 2 * np.cos(np.radians(VIEW_TILT_DEG))
        found = outline(image, predicted, expected, prompt)
        if found is None:
            ur_left.move_to_joint_configuration(q_ref, joint_speed=VIEW_JOINT_SPEED).wait()
            return {"error": f"no plug outline in view {k} (azimuth {azimuth:.0f})"}
        images.append(image)
        poses.append(pose)
        contours.append(found[0])
    ur_left.move_to_joint_configuration(q_ref, joint_speed=VIEW_JOINT_SPEED).wait()
    radii = HEADS[plug_type][0]
    major = None if major_axis is None else np.asarray(major_axis, float)
    centre, normal, rms, axis = fit(contours, poses, intrinsics, hole_pose, images[0].shape[:2], radii, major)
    result = summary(centre, normal, hole_pose, rms)
    result["major_axis"] = None if axis is None else axis.tolist()
    result["views_azimuth_deg"] = [v[0] for v in views]
    for k, (image, pose, contour) in enumerate(zip(images, poses, contours)):
        vis = image.copy()
        cv2.drawContours(vis, [contour], -1, (0, 255, 0), 1)
        cv2.polylines(vis, [project(rim(centre, normal, radii, axis), pose, intrinsics).astype(np.int32)], True,
                      (0, 0, 255), 1)  # fmt: skip
        a, b = project(np.array([centre, centre + 0.02 * normal]), pose, intrinsics).astype(int)
        cv2.arrowedLine(vis, tuple(a.tolist()), tuple(b.tolist()), (0, 0, 255), 2)
        cv2.imwrite(str(out_dir / f"plug_pose_{k}.png"), vis)
    return result


def main():
    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti
    from robot_imitation_glue.ur5station.plugs import register_holes
    from airo_dataset_tools.data_parsers.pose import Pose

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", required=True, help="a plug_tool_insert log.json with a hole check")
    parser.add_argument("--hole", type=int, required=True)
    parser.add_argument("--robot-ip", default="10.42.0.163")
    parser.add_argument("--plan-only", action="store_true", help="print the planned views, do not move")
    args = parser.parse_args()
    log = json.loads(Path(args.log).read_text())
    hole_pose = np.array(log["hole_check"]["corrected_hole_pose_in_base"])
    tcp_to_camera = Pose.model_validate_json(Path(register_holes.CAMERA_POSE_PATH).read_text()).as_homogeneous_matrix()
    out_dir = Path("outputs/plugs/plug_pose") / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    ur_left = URrtde(ip_address=args.robot_ip)
    if args.plan_only:
        q_ref = np.asarray(pti.Q_HOLES[args.hole], float)
        n0 = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
        from scipy.spatial.transform import Rotation

        fk = ur_left.rtde_control.getForwardKinematics([float(v) for v in q_ref])
        hover = np.eye(4)
        hover[:3, :3], hover[:3, 3] = Rotation.from_rotvec(fk[3:]).as_matrix(), fk[:3]
        heading = (hover @ tcp_to_camera)[:3, 0]
        views = plan_views(ur_left, tcp_to_camera, hole_pose[:3, 3] + HEAD_ABOVE_HOLE_M * n0, n0, heading, q_ref,
                           hole_pose)
        for azimuth, q in views or []:
            print(f"azimuth {azimuth:5.0f}: joints {np.round(q, 2).tolist()}, max dev {np.abs(q - q_ref)[:5].max():.2f} rad")
        print("no safe pair" if views is None else "")
        return
    pti.guard_joint_moves(ur_left)
    camera, close_camera = register_holes.open_wrist_camera()
    try:
        pti.go_home(ur_left)
        ur_left.move_to_joint_configuration(pti.Q_HOLES[args.hole], joint_speed=pti.TRANSIT_JOINT_SPEED).wait()
        result = look(ur_left, camera, tcp_to_camera, hole_pose, pti.Q_HOLES[args.hole], out_dir)
        pti.go_home(ur_left)
    finally:
        close_camera()
    (out_dir / "plug_pose.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), "\nusable:", usable(result) if "error" not in result else result["error"])
    print(f"overlays: {out_dir}")


if __name__ == "__main__":
    main()
