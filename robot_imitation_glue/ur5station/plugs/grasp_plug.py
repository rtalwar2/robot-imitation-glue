"""
Pick one plug off the tray with ur_left (Robotiq 2F-85, pendant TCP = flange).

Only an operator at the station runs this (it moves the robot and the gripper):

    python -m robot_imitation_glue.ur5station.plugs.grasp_plug                     # PLUG_TYPE below
    python -m robot_imitation_glue.ur5station.plugs.grasp_plug --type white
    python -m robot_imitation_glue.ur5station.plugs.grasp_plug --number 7          # plug 7 of the segmentation
    python -m robot_imitation_glue.ur5station.plugs.grasp_plug --plan-only         # plan and show, never move

1. Go to the saved plate view (capture_view.py, outputs/plugs/plate_view; joint move, asks first) and take colour +
   depth (median of N_DEPTH_FRAMES).
2. Segment the plugs (plug_segmentation.py) and back-project each with the depth (grasp_planning.py). Oval plugs are
   grasped across their minor axis (PCA); round and white plugs in the direction with the most room. Without
   --number, the plug of the requested type with the most finger clearance is taken. The plan (fingers in yellow) is
   shown and saved; Enter executes it, q aborts.
3. Open to the plug's width + 2 * FINGER_MARGIN_M, move above the plug, descend until the fingertips touch the
   tray (contact.descend_until_contact), lift LIFT_*_M so they graze the tray once closed, close to the plug's width
   minus GRASP_SQUEEZE_M at the minimum force and speed, and retreat RETREAT_M up.
"""

import argparse
import functools
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import dashboard, grasp_planning, plug_segmentation, register_holes
from robot_imitation_glue.ur5station.plugs.tcp import FLANGE_TO_FINGERTIPS_M
from robot_imitation_glue.ur5station.plugs.hold_fusion import HoldSensors

LEFT_ROBOT_IP = "10.42.0.163"
PLATE_VIEW_DIR = "outputs/plugs/plate_view"
LOG_DIR = "outputs/plugs/grasps"
PLUG_TYPE = "big_round_black"  # one of grasp_planning.TYPE_NAMES' values; --type / --number override
ANY_TYPE = "any"  # plan(): the known plug of any type with the most finger clearance

# --- to tune ---
# fingertips above the tray when closing: the 2F-85 tips sink ~2 mm while closing, so they end up grazing the tray
LIFT_BLACK_M = 0.002
LIFT_WHITE_M = 0.0005  # Raman 2026-12-15: 0.5 mm (1 mm: white plugs slipped out at the lift; 2026-12-12: rolled out at 2 mm)
FINGER_AXIS = "x"  # ur_left TCP axis the fingers close along -- VERIFY
FINGER_WIDTH_M = 0.022  # finger footprint across the closing direction, for the clearance check
FINGER_MARGIN_M = 0.005  # free space between each open finger and the plug
MIN_CLEARANCE_M = 0.003  # open fingers must stay this far from every other plug
STILL_M = 0.003  # pick(settle=...): two plans this close = the tray holds still (the operator's hands are out)


class PlugLost(Exception):
    """The plug is no longer between the fingertips (a still-pose photo). Here, not in plug_tool_insert: that one
    runs as __main__, so a class defined there exists twice and the retry loop missed it (white run 26)."""


class TrayProblem(SystemExit):
    """The tray needs a hand before any motion (no usable plug of the type, or every one too crowded): run_to_hover
    asks the operator and looks again; a plain CLI pick still exits with the message. `request`: what to do."""

    def __init__(self, problem, request):
        super().__init__(problem)
        self.problem, self.request = problem, request
GRASP_SQUEEZE_M = 0.005  # close to the plug's measured width minus this (1 mm tighter 2026-12-11: -3 mm lost the big ovals repeatedly; fully closed squeezes it out, 13 mm)
GRASP_FORCE_N = 25.0  # the 2F-85's minimum (25-220 N)
# white (Raman 2026-12-15): 13 of 25 demo grasps lost in transit; the pads touched only the dome's bottom rim and it
# pivoted out (tilted in the wrist video before it fell): closer and harder, so the pads wrap the dome
WHITE_SQUEEZE_M = 0.005  # = GRASP_SQUEEZE_M; tried 8 mm at 40 N (17 mm closed): still lost; Raman: do not grasp harder
WHITE_GRASP_FORCE_N = 25.0
GRASP_SPEED = 0.02  # m/s, the 2F-85's minimum
PREGRASP_ABOVE_TOP_M = 0.02  # fingertips above the plug top before the descent
TOUCH_SPEED = 0.005  # m/s, the contact descent
CONTACT_MAX_DESCENT_M = 0.06  # no contact within this descent from the pre-grasp pose: something is wrong, abort
RETREAT_M = 0.10
JOINT_SPEED = 0.6  # rad/s (0.3 until 2026-12-10)
PREGRASP_JOINT_SPEED = 0.6  # rad/s, the move next to the plate (0.3 until 2026-12-15)
EMPTY_JOINT_SPEED = 1.0  # rad/s, to the plate view before the grasp (Raman 2026-12-15: faster with an empty gripper)
LINEAR_SPEED = 0.02  # m/s, the short vertical moves next to the plate (straight, so the fingers do not swing)
N_DEPTH_FRAMES = 10
PLATE_VIEW_JOINT_TOL_RAD = 0.01
# a held plug sits here in the wrist image (rigid in the fingers; 63 mm fingertip, 2026-12-09)
HELD_PLUG_PX = (625, 600)
HELD_CHECK_RADIUS_PX = 60  # colour fallback: a held plug fills ~90 px, one left on the tray below only ~48 px
HELD_ROI = (225, 240, 1025, 720)  # x0, y0, x1, y1: around the fingertips; tighter crops lose context and miss plugs
HELD_SAM3_THRESHOLD = 0.2  # held white plugs score 0.26-0.9 as "grommet"
HELD_MAX_OFFSET_PX = 50
HELD_MIN_AREA_PX = 11000  # held plugs 15.5-30k px; one on the tray below the fingers ~7k
EXCLUDE_RADIUS_M = 0.015
CLOSE_LOOK_HEIGHT_M = 0.22  # camera above the plug top for an unsure type (0.15 m: no IK near the plate view)
CLOSE_LOOK_FRAMES = 3
AUTO_PLAN_SHOW_S = 1.5  # pick(auto=True): how long the plan is shown (q aborts) before the grasp starts

MAX_OPEN_WIDTH_M = 0.085


def confirm(question):
    return register_holes.ask(f"{question} [y/N] ").strip().lower() == "y"


def capture(camera, ur_left, tcp_to_camera):
    depths = []
    for _ in range(N_DEPTH_FRAMES):
        image_bgr = camera.get_bgr()
        depths.append(camera.get_depth())
    camera_pose = ur_left.get_tcp_pose() @ tcp_to_camera
    return image_bgr, np.median(np.stack(depths), axis=0), camera_pose


@functools.cache
def load_detector():
    """SAM 3 (loads in ~10 s, so call it before the robot moves), or None when it cannot run here."""
    try:
        from robot_imitation_glue.ur5station.plugs import plug_sam3

        plug_sam3.model()
        return plug_sam3
    except (ImportError, RuntimeError, OSError) as error:
        print(f"[detect] SAM 3 unavailable, using the classical segmentation: {error}")
        return None


def detect_plugs(image_bgr):
    detector = load_detector()
    if detector is None:
        return plug_segmentation.segment_plugs(image_bgr)
    plugs = detector.segment_plugs(image_bgr)
    n_classical = len(plug_segmentation.segment_plugs(image_bgr))
    if n_classical != len(plugs):
        print(f"[detect] SAM 3 finds {len(plugs)} plugs, the classical segmentation {n_classical}")
    return plugs


def plan(image_bgr, depth, intrinsics, camera_pose, current_rotation, plug_type, number, exclude=()):  # noqa: C901
    """Segment, back-project and plan; returns (plugs, chosen plug, its plan). Plugs within EXCLUDE_RADIUS_M of an xy
    in `exclude` are left out (a closer look showed another type); of a requested type, sure plugs come first."""
    plugs = detect_plugs(image_bgr)
    for plug in plugs:
        plug["type"] = grasp_planning.TYPE_NAMES[plug["type_id"]]
        try:
            points, top_z = grasp_planning.plug_points(plug["mask"], depth, intrinsics, camera_pose)
            plug["points"], plug["geometry"] = points, grasp_planning.plug_geometry(points)
            plug["geometry"]["center"][2] = top_z
        except ValueError as error:
            print(f"[plan] plug {plug['number']}: {error}, skipped")
            continue
    # black plugs: the type from the measured sizes of all of them together (grasp_planning.classify_black_plugs; the
    # segmentation's own names are relative to the plate)
    black = [p for p in plugs if p["type_id"] != 0 and "geometry" in p]
    for plug in black:
        g = plug["geometry"]
        name, plug["type_sure"] = grasp_planning.classify_black_plug_sure(g)
        plug["type"] = name or "unknown_black"
        if name is None:
            print(f"[plan] plug {plug['number']}: {g['major_extent'] * 1000:.0f} x {g['minor_extent'] * 1000:.0f} mm "
                  "is not one plug (merged / partly seen?), not considered")  # fmt: skip
        else:
            print(f"[plan] plug {plug['number']}: {g['major_extent'] * 1000:.1f} x {g['minor_extent'] * 1000:.1f} mm "
                  f"-> {name}{'' if plug['type_sure'] else ' (unsure)'}")  # fmt: skip
    usable = [p for p in plugs if "geometry" in p
              and not any(np.linalg.norm(p["geometry"]["center"][:2] - np.asarray(x)) < EXCLUDE_RADIUS_M for x in exclude)]
    if number is not None:
        candidates = [p for p in usable if p["number"] == number]
    elif plug_type == ANY_TYPE:
        candidates = [p for p in usable if p["type"] in grasp_planning.TYPE_NAMES.values()]
    else:
        candidates = [p for p in usable if p["type"] == plug_type]
        if any(p.get("type_sure", True) for p in candidates):
            candidates = [p for p in candidates if p.get("type_sure", True)]
    if not candidates:
        what = f"plug number {number}" if number is not None else f"{plug_type.replace('_', ' ')} plug"
        raise TrayProblem(f"no usable plug on the tray (looking for a {what})",  # pick_all: "no usable plug" = done
                          f"Please put a {what} on the tray, a little apart")  # fmt: skip
    best = None
    for plug in candidates:
        others = [p["points"][:, :2] for p in usable if p is not plug]
        obstacles = np.vstack(others) if others else np.zeros((0, 2))  # the last plug on the tray
        try:
            grasp = grasp_planning.plan_grasp(
                plug["type"], plug["geometry"], obstacles, current_rotation, FINGER_AXIS, FINGER_WIDTH_M,
                FINGER_MARGIN_M, MAX_OPEN_WIDTH_M,
            )  # fmt: skip
        except ValueError as error:
            print(f"[plan] plug {plug['number']}: {error}")
            continue
        print(
            f"[plan] plug {plug['number']} ({plug['type']}): open {grasp['open_width'] * 1000:.0f} mm, finger "
            f"clearance {grasp['clearance'] * 1000:.0f} mm, wrist turn {np.degrees(grasp['wrist_turn_rad']):.0f} deg"
        )
        if best is None or grasp["clearance"] > best[1]["clearance"]:
            best = (plug, grasp)
    if best is None:
        raise TrayProblem("no plug can be grasped", "Please spread the plugs out a bit")
    if best[1]["clearance"] < MIN_CLEARANCE_M:
        raise TrayProblem(
            f"the {best[0]['type'].replace('_', ' ')} plug lies too close to another one (finger clearance "
            f"{best[1]['clearance'] * 1000:.0f} mm, needs {MIN_CLEARANCE_M * 1000:.0f} mm)",
            "Please spread the plugs out a bit",
        )
    return plugs, best[0], best[1]


def close_look_type(ur_left, camera, tcp_to_camera, plug, plate_view_joints):
    """Camera straight above the plug (CLOSE_LOOK_HEIGHT_M), median outline over CLOSE_LOOK_FRAMES SAM 3 masks on the
    plug-top plane (too close for depth), classified; then back to the plate view. Returns the type or None."""
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert

    center = plug["geometry"]["center"]
    _, camera_pose = plug_tool_insert.look_down(ur_left, camera, tcp_to_camera, center, CLOSE_LOOK_HEIGHT_M,
                                                time.strftime("%Y%m%d_%H%M%S_close"), Path(LOG_DIR), plate_view_joints)  # fmt: skip
    intrinsics, sizes = camera.intrinsics_matrix(), []
    for _ in range(CLOSE_LOOK_FRAMES):
        found = []
        for p in detect_plugs(camera.get_bgr()):
            if p["type_id"] == 0:
                continue
            points = grasp_planning.mask_points_on_plane(p["mask"] > 0, intrinsics, camera_pose, float(center[2]))
            geometry = grasp_planning.plug_geometry(points)
            found.append((float(np.linalg.norm(geometry["center"][:2] - center[:2])), geometry))
        if found:
            distance, geometry = min(found, key=lambda f: f[0])
            if distance < EXCLUDE_RADIUS_M:
                sizes.append((geometry["major_extent"], geometry["minor_extent"]))
    ur_left.move_to_joint_configuration(plate_view_joints, joint_speed=EMPTY_JOINT_SPEED).wait()
    if not sizes:
        return None
    major, minor = np.median(np.array(sizes), axis=0)
    name, sure = grasp_planning.classify_black_plug_sure({"major_extent": major, "minor_extent": minor})
    print(f"[plan] close look at plug {plug['number']}: {major * 1000:.1f} x {minor * 1000:.1f} mm -> {name}"
          f"{'' if sure else ' (still unsure)'}")  # fmt: skip
    return name if sure else None


def save_failed_capture(image_bgr, depth):
    """The capture a plan failed on: colour, segmentation and depth (valid pixels coloured, no depth black)."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = Path(LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(depth) & (depth > 0)
    depth_vis = np.zeros((*depth.shape, 3), np.uint8)
    if valid.any():
        near, far = np.percentile(depth[valid], [2, 98])
        scaled = np.clip((depth - near) / max(far - near, 1e-6) * 255, 0, 255).astype(np.uint8)
        depth_vis = np.where(valid[..., None], cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), 0).astype(np.uint8)
    segmentation = plug_segmentation.draw(image_bgr.copy(), detect_plugs(image_bgr))
    cv2.imwrite(str(log_dir / f"{stamp}_failed_image.png"), image_bgr)
    cv2.imwrite(str(log_dir / f"{stamp}_failed_segmentation.png"), segmentation)
    cv2.imwrite(str(log_dir / f"{stamp}_failed_depth.png"), depth_vis)
    np.save(log_dir / f"{stamp}_failed_depth.npy", depth.astype(np.float32))
    print(f"[plan] failed capture saved: {log_dir}/{stamp}_failed_* ({valid.mean() * 100:.0f}% pixels with depth)")


def draw_plan(image_bgr, plugs, plug, grasp, intrinsics, camera_pose, lines):
    vis = plug_segmentation.draw(image_bgr, plugs)

    def project(xyz):
        p = np.linalg.inv(camera_pose) @ np.append(xyz, 1.0)
        uv = intrinsics @ p[:3]
        return int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))

    center = plug["geometry"]["center"]
    fingers = grasp_planning.finger_positions(center[:2], grasp["closing_xy"], grasp["open_width"], FINGER_WIDTH_M)
    pixels = [project([*f, center[2]]) for f in fingers]
    cv2.line(vis, pixels[0], pixels[1], (0, 255, 255), 2)
    for px in pixels:
        cv2.circle(vis, px, max(4, int(FINGER_WIDTH_M / 2 / 0.0003)), (0, 255, 255), 2)
    cv2.drawContours(vis, [plug["contour"]], -1, (0, 255, 255), 4)
    for i, line in enumerate(lines):
        y = 60 + 30 * i
        cv2.putText(vis, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv2.putText(vis, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return vis


def wait_for_go(vis, window_name):
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, vis)
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key in register_holes.ENTER_KEYS:
            cv2.destroyWindow(window_name)
            return True
        if key in (27, ord("q")):
            cv2.destroyWindow(window_name)
            return False


def show_plan_briefly(vis, window_name, seconds):
    """Show the plan for `seconds`; False if q / Esc was pressed meanwhile (abort), True otherwise."""
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, vis)
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline:
            if (cv2.waitKey(50) & 0xFF) in (27, ord("q")):
                return False
        return True
    finally:
        cv2.destroyWindow(window_name)


WHITE_BOX = (570, 560, 680, 700)  # x0, y0, x1, y1 px between the fingertips
WHITE_MAX_S, WHITE_MIN_V, WHITE_MIN_SHARE = 110, 110, 0.3  # held white 0.46-0.67 (12-10..12), empty <= 0.18


def white_between_fingers(image_bgr):
    """True if pale pixels fill the box between the fingertips: a white plug (SAM 3 misses it, white run 27)."""
    x0, y0, x1, y1 = WHITE_BOX
    hsv = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 1] < WHITE_MAX_S) & (hsv[..., 2] > WHITE_MIN_V)).mean()) >= WHITE_MIN_SHARE


def plug_in_gripper(image_bgr, color, threshold=HELD_SAM3_THRESHOLD):
    """True if a plug fills the space between the fingertips in the wrist image (SAM 3, else by colour; white also
    by its pale pixels)."""
    if color == "white" and white_between_fingers(image_bgr):
        return True
    detector = load_detector()
    if detector is None:
        return plug_in_gripper_by_colour(image_bgr, color)
    x0, y0, x1, y1 = HELD_ROI
    for mask, _ in detector.masks(image_bgr[y0:y1, x0:x1], threshold=threshold):
        ys, xs = np.nonzero(np.asarray(mask))
        offset = np.hypot(xs.mean() + x0 - HELD_PLUG_PX[0], ys.mean() + y0 - HELD_PLUG_PX[1]) if len(xs) else np.inf
        if len(xs) >= HELD_MIN_AREA_PX and offset <= HELD_MAX_OFFSET_PX:
            return True
    return False


def plug_in_gripper_by_colour(image_bgr, color):
    """True if a plug of `color` fills the disc between the fingertips (fails for white plugs over a dark tray)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    disc = np.zeros(hsv.shape[:2], np.uint8)
    cv2.circle(disc, HELD_PLUG_PX, HELD_CHECK_RADIUS_PX, (255,), -1)
    v, s = hsv[..., 2][disc > 0], hsv[..., 1][disc > 0]
    scene_v, scene_s = np.median(hsv[..., 2]), np.median(hsv[..., 1])
    if color == "white":
        return bool(np.percentile(v, 20) > 1.3 * scene_v and np.percentile(s, 80) < 0.75 * scene_s)
    return bool(np.percentile(v, 80) < 0.5 * scene_v)


def shifted(pose, dz):
    out = pose.copy()
    out[2, 3] += dz
    return out


def execute(ur_left, gripper, plug, grasp, lift, log, hold=None):
    """Open, pre-grasp, touch, lift, close, retreat. Returns True if the plug is held.

    `gripper`: gripper.make_gripper(), shared with the caller. `hold`: hold_fusion.HoldSensors to mark the phases on."""
    from robot_imitation_glue.ur5station.plugs.contact import descend_until_contact
    from robot_imitation_glue.ur5station.plugs.gripper import move_gripper_to

    center = plug["geometry"]["center"]
    pregrasp_tcp_z = center[2] + PREGRASP_ABOVE_TOP_M + FLANGE_TO_FINGERTIPS_M
    pregrasp = grasp_planning.tcp_pose(grasp["rotation"], center[:2], pregrasp_tcp_z)
    if not ur_left.is_tcp_pose_reachable(pregrasp):
        raise SystemExit("pre-grasp pose outside the safety limits; not moving")

    width = move_gripper_to(gripper, grasp["open_width"])
    print(f"[grasp] gripper open at {width * 1000:.1f} mm")
    if width < grasp["open_width"] - 0.003:
        raise SystemExit(f"[grasp] the gripper opened only to {width * 1000:.1f} mm; not descending")
    ur_left.move_to_tcp_pose(pregrasp, joint_speed=PREGRASP_JOINT_SPEED).wait()
    print("[grasp] above the plug; descending until contact -- keep a hand on the e-stop")
    if hold is not None:
        hold.mark_air()
    dashboard.phase("grasp", "descend until contact")

    control, receive = ur_left.rtde_control, ur_left.rtde_receive
    control.zeroFtSensor()
    time.sleep(0.2)
    # depth-limited: fingertips at most CONTACT_MAX_DESCENT_M (+ 5 mm) below the pre-grasp pose
    contact = descend_until_contact(ur_left, TOUCH_SPEED, CONTACT_MAX_DESCENT_M + 0.005)
    if contact is None:
        ur_left.move_linear_to_tcp_pose(pregrasp, linear_speed=LINEAR_SPEED).wait()
        raise SystemExit(
            f"[grasp] no contact within {(CONTACT_MAX_DESCENT_M + 0.005) * 1000:.0f} mm below the pre-grasp pose "
            "(fingers past the plate?); aborted and retracted"
        )
    force = list(receive.getActualTCPForce())
    descent = pregrasp[2, 3] - contact[2, 3]
    # logged only (not checked): ~ the plug's height above the plate, from the camera's plug top and the touch
    below_top = center[2] - (contact[2, 3] - FLANGE_TO_FINGERTIPS_M)
    log.update({"contact_tcp_pose": contact.tolist(), "contact_force": force, "contact_descent_m": descent,
                "fingertips_below_top_m": below_top})  # fmt: skip
    print(
        f"[grasp] contact after {descent * 1000:.1f} mm descent (fingertips {below_top * 1000:.1f} mm below the "
        f"measured plug top), force {np.round(force[:3], 1).tolist()} N"
    )
    # the fingertips started PREGRASP_ABOVE_TOP_M above the plug top: stopping before passing it = they hit the plug
    if descent < PREGRASP_ABOVE_TOP_M or descent > CONTACT_MAX_DESCENT_M:
        what = "the plug itself (fingers too close?)" if descent < PREGRASP_ABOVE_TOP_M else "something unexpected"
        ur_left.move_linear_to_tcp_pose(pregrasp, linear_speed=LINEAR_SPEED).wait()
        raise SystemExit(f"[grasp] contact implausible: probably hit {what}; aborted and retracted")

    dashboard.phase("grasp", f"contact after {descent * 1000:.1f} mm descent")
    if hold is not None:
        hold.mark_contact()
    ur_left.move_linear_to_tcp_pose(shifted(contact, lift), linear_speed=LINEAR_SPEED).wait()
    plug_width = grasp["open_width"] - 2 * FINGER_MARGIN_M  # the plug's measured extent along the closing direction
    white = plug.get("type") == "white"
    target = plug_width - (WHITE_SQUEEZE_M if white else GRASP_SQUEEZE_M)
    gripper.speed = GRASP_SPEED
    width = move_gripper_to(gripper, target, force=WHITE_GRASP_FORCE_N if white else GRASP_FORCE_N)
    confirmed = gripper.is_an_object_grasped()
    log.update({"plug_width_m": plug_width, "close_target_m": target, "closed_width_m": width, "held_confirmed": confirmed})
    print(
        f"[grasp] plug {plug_width * 1000:.1f} mm wide, closed to {width * 1000:.1f} mm (target {target * 1000:.1f}): "
        + ("object detected" if confirmed else "no object detected (soft plug: check visually)")
    )
    dashboard.phase("grasp", f"closed to {width * 1000:.1f} mm on a {plug_width * 1000:.1f} mm plug")
    if hold is not None:
        hold.mark_closed()
    ur_left.move_linear_to_tcp_pose(shifted(ur_left.get_tcp_pose(), RETREAT_M), linear_speed=LINEAR_SPEED * 2).wait()
    return confirmed


def main():  # noqa: C901
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--type", default=PLUG_TYPE, choices=sorted(grasp_planning.TYPE_NAMES.values()))
    parser.add_argument(
        "--number", type=int, default=None, help="plug number from the segmentation (overrides --type)"
    )
    parser.add_argument("--lift-black", type=float, default=LIFT_BLACK_M)
    parser.add_argument("--lift-white", type=float, default=LIFT_WHITE_M)
    parser.add_argument("--plan-only", action="store_true", help="plan and show the grasp, never move")
    parser.add_argument("--plate-view", default=PLATE_VIEW_DIR)
    parser.add_argument("--camera-pose", default=str(register_holes.CAMERA_POSE_PATH))
    parser.add_argument("--robot-ip", default=LEFT_ROBOT_IP)
    parser.add_argument("--rerun", action=argparse.BooleanOptionalAction, default=True, help="log to the Rerun dashboard")
    parser.add_argument("--finger", action=argparse.BooleanOptionalAction, default=True,
                        help="hold check = vote of wrist camera + fingertip taxels + mic (needs finger_ipc publish)")
    parser.add_argument("--release", action="store_true", help="after the pick, Enter opens the gripper in place")
    parser.add_argument("--auto", action="store_true", help="no y/N for the plate-view move; the plan goes ahead after AUTO_PLAN_SHOW_S")
    args = parser.parse_args()

    from airo_dataset_tools.data_parsers.pose import Pose
    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    from robot_imitation_glue.ur5station.plugs import gripper as gripper_module

    with open(args.camera_pose) as f:
        tcp_to_camera = Pose.model_validate_json(f.read()).as_homogeneous_matrix()
    with open(Path(args.plate_view) / "robot_pose.json") as f:
        plate_view_joints = np.array(json.load(f)["joint_configuration"])

    load_detector()
    ur_left = URrtde(ip_address=args.robot_ip)
    if args.rerun:
        dashboard.start()
    camera, close_camera = register_holes.open_wrist_camera(on_frame=dashboard.wrist_frame if args.rerun else None)
    stop_follow = threading.Event()
    dashboard.follow_robot(ur_left, stop_follow)
    gripper = None if args.plan_only else gripper_module.make_gripper()  # --plan-only never touches the gripper
    finger = None
    if args.finger:
        from robot_imitation_glue.ur5station.plugs.finger_ipc import FingerReader

        finger = FingerReader()
    try:
        held = pick(
            ur_left, camera, gripper, tcp_to_camera, plate_view_joints, args.type, args.number, args.lift_black,
            args.lift_white, plan_only=args.plan_only, auto=args.auto, finger=finger,
        )  # fmt: skip
        if held is not None:
            print("done: plug held" if held else "done: plug not held")
        if held is not None and args.release and gripper is not None:
            from robot_imitation_glue.ur5station.plugs.gripper import move_gripper_to

            input("Enter opens the gripper (the plug drops) ")
            move_gripper_to(gripper, MAX_OPEN_WIDTH_M)
            dashboard.phase("release", "gripper opened")
    finally:
        stop_follow.set()
        close_camera()


MISS_SHIFT_M = (0.05, 0.06, 0.08)  # tried in order, across the closing axis and along it
MISS_FINGER_CLEAR_M = 0.012  # finger pad half-size + margin, kept clear of every plug's outline


def miss_target(plugs, plug, grasp, quiet=False):
    """Offset (3,) from the planned plug to an empty tray spot for a deliberate empty grasp, or None if none is free.

    Both fingertips (target -/+ half the opening along the closing axis) and the target itself must stay
    MISS_FINGER_CLEAR_M outside every plug, each plug taken as a disc of its major extent, and inside the convex
    hull of the plug centres (the tray; a spot at its edge put the fingers on the rim)."""
    closing = np.asarray(grasp["closing_xy"], float)
    closing = closing / np.linalg.norm(closing)
    across = np.array([-closing[1], closing[0]])
    centers = np.array([q["geometry"]["center"][:2] for q in plugs])
    radii = np.array([q["geometry"]["major_extent"] / 2 for q in plugs])
    half_open = grasp["open_width"] / 2
    hull = cv2.convexHull(centers.astype(np.float32))
    for shift in MISS_SHIFT_M:
        for direction in (across, closing):
            for sign in (1, -1):
                offset = sign * shift * direction
                target = plug["geometry"]["center"][:2] + offset
                points = target + np.array([-half_open, 0.0, half_open])[:, None] * closing
                gaps = np.linalg.norm(points[:, None] - centers[None], axis=2) - radii[None]
                on_tray = all(cv2.pointPolygonTest(hull, (float(x), float(y)), False) > 0 for x, y in points)
                if on_tray and gaps.min() >= MISS_FINGER_CLEAR_M:
                    return np.array([offset[0], offset[1], 0.0])
    if not quiet:
        print("[plan] no free tray spot next to this plug for a miss")
    return None


def free_spot(plugs, grasp, spots):
    """Index of the first known-empty tray spot (xy of a plug picked earlier) whose fingertips stay clear of every
    plug left, with the planned grasp's closing axis; None if none."""
    closing = np.asarray(grasp["closing_xy"], float)
    closing = closing / np.linalg.norm(closing)
    centers = np.array([q["geometry"]["center"][:2] for q in plugs])
    radii = np.array([q["geometry"]["major_extent"] / 2 for q in plugs])
    half_open = grasp["open_width"] / 2
    for i, spot in enumerate(spots):
        points = np.asarray(spot[:2], float) + np.array([-half_open, 0.0, half_open])[:, None] * closing
        if (np.linalg.norm(points[:, None] - centers[None], axis=2) - radii[None]).min() >= MISS_FINGER_CLEAR_M:
            return i
    return None


def pick(  # noqa: C901
    ur_left, camera, gripper, tcp_to_camera, plate_view_joints, plug_type, number, lift_black, lift_white,
    plan_only=False, require_type=False, auto=False, miss=False, miss_spots=None, finger=None, settle=0.0,
):  # fmt: skip
    """Plate view -> plan -> (Enter) -> grasp. Returns True/False (held confirmed or not), None if aborted/plan only.

    `require_type`: refuse a --number plug that is not of `plug_type` (its target hole was chosen for that type).
    `auto`: no y/N for the move to the plate view, and the plan window goes ahead after AUTO_PLAN_SHOW_S unless q
    is pressed (the caller confirmed the whole cycle).
    `miss`: close on the empty tray (a labelled empty grasp): on one of `miss_spots` (xy of plugs picked earlier,
    known to be on the tray and now empty; the used one is removed from the list), else next to a plug (miss_target).
    `finger`: a finger_ipc.FingerReader; then the hold check is a vote of the wrist camera, taxels and mic (hold_fusion)."""
    off = float(np.max(np.abs(ur_left.get_joint_configuration() - plate_view_joints)))
    if off > PLATE_VIEW_JOINT_TOL_RAD:
        if plan_only:
            raise SystemExit(f"ur_left is {off:.3f} rad from the plate view; --plan-only never moves, move it first")
        if not auto and not confirm(f"ur_left is {off:.2f} rad (max joint) from the plate view; joint move there?"):
            return None
        ur_left.move_to_joint_configuration(plate_view_joints, joint_speed=EMPTY_JOINT_SPEED).wait()

    if gripper is not None:
        from robot_imitation_glue.ur5station.plugs.gripper import move_gripper_to

        move_gripper_to(gripper, MAX_OPEN_WIDTH_M)  # closed fingers hang into the plate view
    dashboard.phase("plate view", "detect the plugs")
    intrinsics = camera.intrinsics_matrix()
    image_bgr, depth, camera_pose = capture(camera, ur_left, tcp_to_camera)
    current_rotation = ur_left.get_tcp_pose()[:3, :3]
    try:
        plugs, plug, grasp = plan(image_bgr, depth, intrinsics, camera_pose, current_rotation, plug_type, number)
        while settle:  # after a tray ask: plan again `settle` s later until the chosen plug stays put
            dashboard.phase("plate view", "checking that the tray holds still")
            time.sleep(settle)
            image_bgr, depth, camera_pose = capture(camera, ur_left, tcp_to_camera)
            was = plug["geometry"]["center"][:2]
            plugs, plug, grasp = plan(image_bgr, depth, intrinsics, camera_pose, current_rotation, plug_type, number)
            if np.linalg.norm(plug["geometry"]["center"][:2] - was) <= STILL_M:
                break
    except TrayProblem:
        raise  # the operator is on it (run_to_hover asks); no failed-capture files every few seconds
    except SystemExit:
        save_failed_capture(image_bgr, depth)
        raise
    exclude = []
    while plug_type != ANY_TYPE and number is None and not plug.get("type_sure", True) and not plan_only:
        dashboard.phase("plan", f"plug {plug['number']}: type unsure ({plug['type']}?), closer look")
        seen = close_look_type(ur_left, camera, tcp_to_camera, plug, plate_view_joints)
        dashboard.phase("plan", f"plug {plug['number']} seen from close by: {seen}")
        if seen == plug_type:
            break
        exclude.append(plug["geometry"]["center"][:2].copy())
        image_bgr, depth, camera_pose = capture(camera, ur_left, tcp_to_camera)
        plugs, plug, grasp = plan(image_bgr, depth, intrinsics, camera_pose, current_rotation, plug_type, number,
                                  exclude)  # fmt: skip
    if require_type and plug["type"] != plug_type:
        raise SystemExit(f"plug {plug['number']} is a {plug['type']}, not a {plug_type}; not moving")
    lift = lift_white if plug["type"] == "white" else lift_black
    miss_offset = None
    spot = free_spot(plugs, grasp, miss_spots) if miss and miss_spots else None
    if spot is not None and miss_spots is not None:
        xy = np.asarray(miss_spots.pop(spot)[:2], float) - plug["geometry"]["center"][:2]
        miss_offset = np.array([xy[0], xy[1], 0.0])
        plug = {**plug, "geometry": {**plug["geometry"], "center": plug["geometry"]["center"] + miss_offset}}
    elif miss:  # next to the planned plug, else next to the nearest plug that has a free spot (same grasp orientation)
        near = sorted(plugs, key=lambda q: np.linalg.norm(q["geometry"]["center"][:2] - plug["geometry"]["center"][:2]))
        for other in near:
            miss_offset = miss_target(plugs, other, grasp, quiet=True)
            if miss_offset is not None:
                plug = {**other, "geometry": {**other["geometry"], "center": other["geometry"]["center"] + miss_offset}}
                break
        else:
            print("[plan] no free tray spot for a miss; grasping the planned plug normally")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = Path(LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    center = plug["geometry"]["center"]
    lines = [
        f"plug {plug['number']} {plug['type']} at {np.round(center * 100, 1).tolist()} cm (base)"
        + (" -- MISS on purpose (empty tray next to it)" if miss_offset is not None else ""),
        f"open {grasp['open_width'] * 1000:.0f} mm, clearance {grasp['clearance'] * 1000:.0f} mm, lift "
        f"{lift * 1000:.1f} mm, finger axis tool {FINGER_AXIS}",
        "Enter = execute, q = abort" if not plan_only else "plan only: any key closes",
    ]
    vis = draw_plan(image_bgr, plugs, plug, grasp, intrinsics, camera_pose, lines)
    cv2.imwrite(str(log_dir / f"{stamp}_plan.png"), vis)
    dashboard.image("robot/plan", vis)
    dashboard.phase("plan", lines[0])
    cv2.imwrite(str(log_dir / f"{stamp}_image.png"), image_bgr)
    log = {
        "stamp": stamp,
        "plug_number": plug["number"],
        "plug_type": plug["type"],
        "plug_center_base": center.tolist(),
        "major_axis_xy": plug["geometry"]["major_axis_xy"].tolist(),
        "extents_m": [plug["geometry"]["major_extent"], plug["geometry"]["minor_extent"]],
        "closing_xy": grasp["closing_xy"].tolist(),
        "open_width_m": grasp["open_width"],
        "clearance_m": grasp["clearance"],
        "lift_m": lift,
        "finger_axis": FINGER_AXIS,
        "camera_pose_in_base": camera_pose.tolist(),
        "miss_offset_m": None if miss_offset is None else miss_offset.tolist(),
    }
    print(f"[plan] {lines[0]}; {lines[1]}; saved {log_dir / (stamp + '_plan.png')}")

    try:
        if plan_only:
            wait_for_go(vis, "grasp plan")
            return None
        go = (
            show_plan_briefly(vis, "grasp plan (q = abort)", AUTO_PLAN_SHOW_S)
            if auto
            else wait_for_go(vis, "grasp plan (Enter = execute, q = abort)")
        )
        if not go:
            print("aborted, not moving")
            return None
        hold = HoldSensors(finger) if finger is not None else None
        dashboard.hold_vote(None, {})
        execute(ur_left, gripper, plug, grasp, lift, log, hold)
        after = camera.get_bgr()
        held = in_image = plug_in_gripper(after, plug["color"])
        cv2.imwrite(str(log_dir / f"{stamp}_after.png"), after)
        log["held_in_image"] = in_image
        dashboard.image("robot/after_grasp", after)
        why = "camera"
        details = {"votes": {"camera": bool(in_image)}, "taxel_change": None, "mic_rms": None}
        if hold is not None:
            held, details = hold.vote(in_image)
            log["hold_fusion"] = details
            why = ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in details["votes"].items())
        dashboard.hold_vote(held, details["votes"], details["taxel_change"], details["mic_rms"], after, HELD_ROI)
        dashboard.phase("hold check", ("plug held" if held else "plug NOT held") + f" ({why})")
        print(f"[grasp] plug {'HELD' if held else 'NOT held'} ({why})")
        return held
    finally:
        with open(log_dir / f"{stamp}.json", "w") as f:
            json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
