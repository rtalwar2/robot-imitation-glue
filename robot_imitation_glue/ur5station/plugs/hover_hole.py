"""
Move ur_left to a hover pose above a registered hole of the car sheet (see register_holes.py).

Only an operator at the station runs this (it opens the wrist camera, can freedrive the arm, and moves it):

    python -m robot_imitation_glue.ur5station.plugs.hover_hole            # the HOLE constant below
    python -m robot_imitation_glue.ur5station.plugs.hover_hole --hole 3
    python -m robot_imitation_glue.ur5station.plugs.hover_hole --list

1. Localise the sheet: a live wrist-camera window opens. Press g to freedrive ur_left until the big tag is in view
   (closer and more head-on is more accurate), let go, press b. The registered holes are drawn where they now are
   (the target in yellow), and the sheet's shift since registration is printed. Press b again to redo it, Enter to
   accept, q to abort. Freedrive is switched off before anything moves.
2. The hover pose is HOVER_HEIGHT_M above the hole along the hole's normal, tool z pointing into the hole, with the
   gripper's current yaw kept (the smallest rotation; the plug's rotation is left to the demonstrations).
3. The script prints the move and asks for confirmation. It refuses targets outside the robot's safety limits or
   without an IK solution, and starts closer than MIN_START_HEIGHT_M above the sheet (raise the arm first).
   The move is a joint move (moveJ via IK), so the TCP path is curved, not a straight line: start well above the
   sheet and watch the first move with a hand on the stop.

--use-stored skips step 1 and uses the base-frame hole poses from registration (only valid if the sheet has not
moved since).
"""

import argparse

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import register_holes, sheet_holes, tcp

LEFT_ROBOT_IP = "10.42.0.163"  # arm with the gripper and the wrist camera
REGISTRY_PATH = "outputs/plugs/sheet_holes.json"
HOLE = 0  # hole to hover above (see --list); --hole overrides
HOVER_HEIGHT_M = 0.10
MIN_HOVER_HEIGHT_M = 0.05
MIN_START_HEIGHT_M = 0.05
JOINT_SPEED = 0.4  # rad/s (0.2 until 2026-12-10), leading joint (moveJ)


def list_holes(registry):
    for hole in registry["holes"]:
        position = np.round(np.asarray(hole["pose_in_base"])[:3, 3], 3)
        print(f"hole {hole['index']}: {hole['plug'] or '(no plug)'} at {position} m (base, at registration)")


def draw_holes(vis, registry, big_pose, camera_pose_in_base, intrinsics, target_index):
    """Draw every registered hole where it is for the big tag at `big_pose` (the target in yellow)."""
    for hole in registry["holes"]:
        position = sheet_holes.hole_pose_from_sheet(big_pose, hole)[:3, 3]
        px = register_holes.project(position, camera_pose_in_base, intrinsics)
        if px is None:
            continue
        color = (0, 255, 255) if hole["index"] == target_index else (0, 0, 255)
        cv2.circle(vis, px, 12 if hole["index"] == target_index else 8, color, 2)
        label = f"{hole['index']} {hole['plug'] or ''}"
        cv2.putText(vis, label, (px[0] + 12, px[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def make_reader(registry, intrinsics):
    big, small = registry["big_marker"], registry["small_marker"]
    return register_holes.MarkerReader(intrinsics, big["size_m"], small["size_m"], big["id"], small["id"])


def localize_sheet(ur_left, registry, target_index, tcp_to_camera, camera=None, initial_big_pose=None):  # noqa: C901
    """Live window to capture the big tag's current pose (base frame). Returns it, or None if aborted.

    `camera`: an open WristCamera to reuse (else one is opened). `initial_big_pose`: a pose captured already (shown
    for acceptance; b recaptures)."""
    big = registry["big_marker"]
    camera = camera or register_holes.WristCamera()
    intrinsics = camera.intrinsics_matrix()
    reader = make_reader(registry, intrinsics)
    stored_big = np.asarray(big["pose_in_base"])
    window_name = "localise sheet (g freedrive, b capture big tag, Enter accept, q abort)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    freedrive, big_pose = False, initial_big_pose
    try:
        while True:
            image_bgr = camera.get_bgr()
            camera_pose_in_base = ur_left.get_tcp_pose() @ tcp_to_camera
            poses, _ = reader.read(image_bgr)
            vis = image_bgr.copy()
            if poses["big"] is not None:
                register_holes.draw_axes(vis, poses["big"], intrinsics, big["size_m"] * 0.75)
            if big_pose is not None:
                draw_holes(vis, registry, big_pose, camera_pose_in_base, intrinsics, target_index)
            status = (
                f"sheet: {'LOCALISED (Enter to accept, b to redo)' if big_pose is not None else 'press b with the big tag in view'}"
                f" | freedrive: {'ON' if freedrive else 'off'}"
            )
            cv2.putText(vis, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(window_name, vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                return None
            elif key == ord("g"):
                if freedrive:
                    ur_left.rtde_control.endTeachMode()
                else:
                    ur_left.rtde_control.teachMode()
                freedrive = not freedrive
                print(f"[freedrive] {'ON' if freedrive else 'off'}")
            elif key == ord("b"):
                pose, info = register_holes.capture(camera, ur_left, reader, tcp_to_camera, "big", window_name)
                if pose is None:
                    print(f"[big] rejected: {info}")
                    continue
                big_pose = pose
                shift_mm = np.linalg.norm(pose[:3, 3] - stored_big[:3, 3]) * 1000
                turn_deg = sheet_holes.rotation_angle_deg(pose[:3, :3], stored_big[:3, :3])
                print(
                    f"[big] localised from {info['camera_distance_m'] * 100:.0f} cm "
                    f"(std {info['position_std_mm']:.2f} mm); the sheet moved {shift_mm:.0f} mm, {turn_deg:.1f} deg "
                    f"since registration (1-2 cm / 1-2 deg is the tag's own error from another viewpoint)"
                )
            elif key in register_holes.ENTER_KEYS and big_pose is not None:
                return big_pose
    finally:
        if freedrive:
            ur_left.rtde_control.endTeachMode()
            print("[freedrive] off")
        cv2.destroyAllWindows()


class HoverUnreachable(SystemExit):
    """The hover pose is outside the safety limits or has no IK solution: moving the sheet can fix this."""


def plan_hover(ur_left, hole, hole_pose, height, speed):
    """The flange pose with the fingertips (the plug) `height` above `hole_pose`; prints the move, raises SystemExit
    if unsafe (HoverUnreachable if the robot cannot get there)."""
    current = tcp.fingertips(ur_left.get_tcp_pose())
    target = sheet_holes.hover_pose(hole_pose, current, height)
    start_height = sheet_holes.height_above_hole(hole_pose, current[:3, 3])
    distance = np.linalg.norm(target[:3, 3] - current[:3, 3])
    rotation = sheet_holes.rotation_angle_deg(current[:3, :3], target[:3, :3])
    print(f"hole {hole['index']} ({hole['plug'] or 'no plug'}) at {np.round(hole_pose[:3, 3], 3)} m (base)")
    print(f"target: {height * 100:.0f} cm above it, at {np.round(target[:3, 3], 3)} m (base)")
    print(
        f"move: {distance * 100:.1f} cm, {rotation:.1f} deg rotation, joint move at {speed:.2f} rad/s; "
        f"the fingertips are now {start_height * 100:.1f} cm above the hole's plane"
    )
    if start_height < MIN_START_HEIGHT_M:
        raise SystemExit(
            f"the fingertips are less than {MIN_START_HEIGHT_M * 100:.0f} cm above the sheet; raise the arm first"
        )
    target = tcp.flange(target)
    if not ur_left.is_tcp_pose_reachable(target):
        raise HoverUnreachable("target is outside the robot's safety limits; not moving")
    if not ur_left.rtde_control.getInverseKinematicsHasSolution(
        ur_left._convert_homegeneous_pose_to_rotvec_pose(target)
    ):
        raise HoverUnreachable("no inverse-kinematics solution for the target; not moving")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hole", type=int, default=HOLE, help="hole index (see --list)")
    parser.add_argument("--list", action="store_true", help="list the registered holes and exit")
    parser.add_argument("--height", type=float, default=HOVER_HEIGHT_M, help="hover height above the hole (m)")
    parser.add_argument("--speed", type=float, default=JOINT_SPEED, help="joint speed of the leading joint (rad/s)")
    parser.add_argument("--use-stored", action="store_true", help="skip localising the sheet (it has not moved)")
    parser.add_argument("--registry", default=REGISTRY_PATH)
    parser.add_argument("--camera-pose", default=str(register_holes.CAMERA_POSE_PATH))
    parser.add_argument("--robot-ip", default=LEFT_ROBOT_IP)
    args = parser.parse_args()

    registry = sheet_holes.load_registry(args.registry)
    if args.list:
        list_holes(registry)
        return
    holes = {hole["index"]: hole for hole in registry["holes"]}
    if args.hole not in holes:
        raise SystemExit(f"no hole {args.hole} in {args.registry}; registered: {sorted(holes)}")
    if args.height < MIN_HOVER_HEIGHT_M:
        raise SystemExit(f"--height {args.height} is below the minimum of {MIN_HOVER_HEIGHT_M} m")
    hole = holes[args.hole]

    from airo_dataset_tools.data_parsers.pose import Pose
    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    with open(args.camera_pose) as f:
        tcp_to_camera = Pose.model_validate_json(f.read()).as_homogeneous_matrix()
    ur_left = URrtde(ip_address=args.robot_ip)
    if args.use_stored:
        hole_pose = np.asarray(hole["pose_in_base"])
    else:
        big_pose = localize_sheet(ur_left, registry, args.hole, tcp_to_camera)
        if big_pose is None:
            print("aborted, not moving")
            return
        hole_pose = sheet_holes.hole_pose_from_sheet(big_pose, hole)

    target = plan_hover(ur_left, hole, hole_pose, args.height, args.speed)
    if register_holes.ask("move ur_left there? [y/N] ").strip().lower() != "y":
        print("not moving")
        return
    ur_left.move_to_tcp_pose(target, joint_speed=args.speed).wait()
    reached = ur_left.get_tcp_pose()
    print(f"done: {np.linalg.norm(reached[:3, 3] - target[:3, 3]) * 1000:.1f} mm from the target")


if __name__ == "__main__":
    main()
