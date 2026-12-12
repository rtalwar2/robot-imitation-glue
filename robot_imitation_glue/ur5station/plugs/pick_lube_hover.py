"""
Pick a plug, lubricate it, find the car sheet and hover the plug above its hole, with ur_left.

Only an operator at the station runs this (it moves the robot and the gripper, opens the camera):

    python -m robot_imitation_glue.ur5station.plugs.pick_lube_hover                       # PLUG_TYPE, TARGET_HOLE
    python -m robot_imitation_glue.ur5station.plugs.pick_lube_hover --type white --hole 5
    python -m robot_imitation_glue.ur5station.plugs.pick_lube_hover --type big_oval_black --number 3
    python -m robot_imitation_glue.ur5station.plugs.pick_lube_hover --auto      # no confirmations

The target hole is checked before anything moves: the registry (sheet_holes.json) says which holes take the chosen
plug type. If the type fits one hole, that one is used; if it fits two (white, small_oval_black), set TARGET_HOLE or
--hole. The hover pose is only computed (and checked) in phase 4, from where the big tag is then.

Phases, each waiting for Enter (q aborts) before the arm moves:
1. Pick (grasp_plug.pick): plate view, plan window (Enter executes), grasp, retreat up. A hold the gripper width does
   not confirm asks before going on.
2. Lubricate: joint move to the recorded lubricant pose (save_pose.py lubricant), straight down LUBE_FAST_DESCENT_M at
   LUBE_FAST_SPEED, zero the force sensor, descend at LUBE_TOUCH_SPEED until the controller detects contact
   (contact.descend_until_contact, as for the grasp, at most LUBE_MAX_DESCENT_M below the lubricant pose in
   total), hold LUBE_DWELL_S, go straight back up to the lubricant pose. A contact
   deeper than LUBE_MAX_DESCENT_M below the start stops the script there (after going back up).
3. Find the sheet: joint move to LEFT_HOME_JOINTS, find the panel from its holes (sheet_map, --sheet-pose map;
   a pose from the wide search is checked from 0.40 m first; not found: the dashboard asks to move the panel and it
   looks again). --sheet-pose tag: look for the big tag (N frames, as in register_holes); a rejected capture is
   first retried from probed poses (tag_probe_poses: yaw about the tool z, lower toward the sheet), then the
   recorded viewpoints (save_pose.py viewpoint) are visited in order until it is found. If none works,
   the hover_hole localisation window opens (g freedrive, b capture). The holes are drawn where they now are, the
   target in yellow: Enter accepts.
4. Hover: HOVER_HEIGHT_M above the target hole along its normal, keeping the gripper's yaw (hover_hole.plan_hover:
   safety limits, IK, start height), after a final y/N. If the robot cannot reach it, the script does not stop: it
   asks you to move the metal sheet closer, then (Enter) goes home, finds the big tag again and re-checks, until the
   hover is reachable or you abort with q.
"""

import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import dashboard, grasp_plug, hover_hole, register_holes, save_pose, sheet_holes
from robot_imitation_glue.ur5station.plugs.contact import descend_until_contact

LEFT_ROBOT_IP = "10.42.0.163"
REGISTRY_PATH = "outputs/plugs/sheet_holes.json"
LOG_DIR = "outputs/plugs/runs"
PLUG_TYPE = "big_round_black"  # plug to pick; --type overrides (--number picks a specific segmented plug)
LUBRICATE = False  # dip the plug after the pick (--lubricate); off: the plugs are pre-dipped
DEMO_TRIES = 3  # --demo: grasps (and lost plugs, plug_tool_insert) per run before demo_loop tries another type
DEMO_OTHER_TYPE = "the demo tries another plug type"
GRASP_RETRIES = 0  # pick attempts in total (0: no limit, Raman 2026-12-12): an unconfirmed hold re-grasps
TARGET_HOLE = None  # needed only when the type fits several holes (see hover_hole --list); --hole overrides

# ur_left's home: the big tag in view (66 cm), 2026-12-08
LEFT_HOME_JOINTS = np.array([-1.40594, -0.29141, -1.89747, -1.83713, 1.38821, 0.12872])
TRANSIT_JOINT_SPEED = 0.4  # rad/s (0.2 until 2026-12-10): plate -> lubricant -> home -> viewpoints -> hover, all with the plug in hand

# --- to tune ---
LUBE_FAST_DESCENT_M = 0.16  # straight down this far at LUBE_FAST_SPEED first (2026-11-05 run: contact at 187 mm)
LUBE_FAST_SPEED = 0.05  # m/s
LUBE_TOUCH_SPEED = 0.005  # m/s, then slowly until contact
LUBE_DWELL_S = 1.0  # hold in the lubricant after contact
LUBE_MAX_DESCENT_M = 0.22  # contact further below the lubricant pose than this: something is wrong, stop
LUBE_RETREAT_SPEED = 0.02  # m/s, straight back up to the lubricant pose
HOVER_HEIGHT_M = hover_hole.HOVER_HEIGHT_M
SETTLE_S = 0.5  # wait after arriving at a viewpoint before looking for the tag
# panel not found from its holes or its hole out of reach: a dashboard request to move the panel, then look again
# the operator has to help (panel not found / out of reach, tray not pickable): ask once on the dashboard, look again
# every ASK_LOOK_S, go once two looks in a row agree (hands out of the scene), stop after ASK_LOOKS (~3 min)
ASK_LOOK_S, ASK_LOOKS = 3.0, 60
STILL_M = 0.003  # two hole poses this close = the panel holds still
# tag search probes (run 32, 2026-12-11: a noisy capture at home aborted the run after in-place retries only):
# after a rejected capture, retry from a couple of slightly moved/rotated views before the next viewpoint
TAG_PROBE_YAW_DEG, TAG_PROBE_LOWER_M, TAG_PROBE_SPEED = 15.0, 0.06, 0.05


def wait_enter(message):
    """Enter continues, anything else (e.g. q) aborts."""
    answer = register_holes.ask(f"\n=== {message} -- Enter to continue, q + Enter to abort: ").strip().lower()
    if answer:
        raise SystemExit("aborted by the operator")


def lubricate(ur_left, lube_joints, log):
    ur_left.move_to_joint_configuration(lube_joints, joint_speed=TRANSIT_JOINT_SPEED).wait()
    start = ur_left.get_tcp_pose()
    control, receive = ur_left.rtde_control, ur_left.rtde_receive
    above = start.copy()
    above[2, 3] -= LUBE_FAST_DESCENT_M
    print(f"[lube] down {LUBE_FAST_DESCENT_M * 1000:.0f} mm at {LUBE_FAST_SPEED * 1000:.0f} mm/s")
    ur_left.move_linear_to_tcp_pose(above, linear_speed=LUBE_FAST_SPEED).wait()
    control.zeroFtSensor()
    time.sleep(0.2)
    print("[lube] descending slowly into the lubricant until contact -- keep a hand on the e-stop")
    # depth-limited: at most LUBE_MAX_DESCENT_M below the lubricant pose in total
    contact = descend_until_contact(ur_left, LUBE_TOUCH_SPEED, LUBE_MAX_DESCENT_M - LUBE_FAST_DESCENT_M)
    if contact is None:
        ur_left.move_linear_to_tcp_pose(start, linear_speed=LUBE_RETREAT_SPEED).wait()
        raise SystemExit(
            f"[lube] no contact within {LUBE_MAX_DESCENT_M * 1000:.0f} mm below the lubricant pose (no cup?); "
            "back at the lubricant pose, stopped"
        )
    force = list(receive.getActualTCPForce())
    descent = start[2, 3] - contact[2, 3]
    log["lube"] = {"start_tcp_pose": start.tolist(), "contact_tcp_pose": contact.tolist(), "contact_force": force,
                   "descent_m": descent}  # fmt: skip
    print(
        f"[lube] contact {descent * 1000:.1f} mm below the lubricant pose, force {np.round(force[:3], 1).tolist()} N"
    )
    if descent > LUBE_MAX_DESCENT_M:
        ur_left.move_linear_to_tcp_pose(start, linear_speed=LUBE_RETREAT_SPEED).wait()
        raise SystemExit(f"[lube] contact deeper than {LUBE_MAX_DESCENT_M * 1000:.0f} mm: check the setup; stopped")
    time.sleep(LUBE_DWELL_S)
    ur_left.move_linear_to_tcp_pose(start, linear_speed=LUBE_RETREAT_SPEED).wait()
    print("[lube] done, back at the lubricant pose")


def tag_probe_poses(pose):
    """Viewpoints to retry a rejected capture from: yaw +-TAG_PROBE_YAW_DEG about the tool z (the TCP position
    stays, the off-axis wrist camera heads around the tag) and TAG_PROBE_LOWER_M lower toward the sheet (bigger,
    more head-on). Pure maths on a 4x4 TCP pose; unit tested in test/test_plug_search_probes.py."""
    probes = []
    for deg in (TAG_PROBE_YAW_DEG, -TAG_PROBE_YAW_DEG):
        c, s = float(np.cos(np.radians(deg))), float(np.sin(np.radians(deg)))
        rot = np.eye(4)
        rot[:2, :2] = [[c, -s], [s, c]]
        probes.append((f"yaw {deg:+.0f} deg", np.array(pose, float) @ rot))
    low = np.array(pose, float)
    low[2, 3] -= TAG_PROBE_LOWER_M
    probes.append((f"lower {TAG_PROBE_LOWER_M * 1000:.0f} mm", low))
    return probes


def find_sheet(ur_left, camera, registry, tcp_to_camera, viewpoints, target_index, at_home=None, accept_found=False):
    """Home, then each viewpoint, until the big tag is captured steadily; a rejected capture at a stop is first
    retried from the probed poses (tag_probe_poses). Returns its base pose, or None.

    `at_home()` is called once the arm stands at LEFT_HOME_JOINTS (e.g. to capture the FT bias there).
    `accept_found`: a steadily captured tag is used without the confirmation window (only shown if none was found)."""
    reader = hover_hole.make_reader(registry, camera.intrinsics_matrix())
    window_name = "searching for the big tag"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    stops = [("home", LEFT_HOME_JOINTS)] + [(f"viewpoint {i}", np.asarray(v["joint_configuration"]))
                                            for i, v in enumerate(viewpoints)]  # fmt: skip
    big_pose = None
    try:
        for name, joints in stops:
            ur_left.move_to_joint_configuration(joints, joint_speed=TRANSIT_JOINT_SPEED).wait()
            time.sleep(SETTLE_S)
            if name == "home" and at_home is not None:
                at_home()
            for label, probe in [("", None)] + tag_probe_poses(ur_left.get_tcp_pose()):
                if probe is not None:
                    ur_left.move_linear_to_tcp_pose(probe, linear_speed=TAG_PROBE_SPEED).wait()
                    time.sleep(SETTLE_S)
                pose, info = register_holes.capture(camera, ur_left, reader, tcp_to_camera, "big", window_name)
                where = f"{name} ({label})" if label else name
                if pose is not None:
                    print(f"[search] big tag found from {where} ({info['camera_distance_m'] * 100:.0f} cm, std "
                          f"{info['position_std_mm']:.2f} mm)")  # fmt: skip
                    big_pose = pose
                    break
                print(f"[search] {where}: {info}")
            if big_pose is not None:
                break
    finally:
        cv2.destroyWindow(window_name)
    if big_pose is not None and accept_found:
        return big_pose
    if big_pose is None:
        print("[search] the big tag was not found from home or any viewpoint: localise it by hand (g freedrive, b)")
    # confirm (or redo by hand) in hover_hole's window: the holes are drawn where they now are
    return hover_hole.localize_sheet(ur_left, registry, target_index, tcp_to_camera, camera, initial_big_pose=big_pose)


def add_arguments(parser, plug_type=PLUG_TYPE, target_hole=TARGET_HOLE, lubricate=LUBRICATE):
    """The arguments of the pick -> lubricate -> hover sequence (shared with collect_plug_demos)."""
    parser.add_argument("--type", default=plug_type, choices=sorted(sheet_holes.PLUG_TYPES))
    parser.add_argument("--hole", type=int, default=target_hole, help="target hole when the type fits several")
    parser.add_argument("--number", type=int, default=None, help="segmented plug number (must be of --type)")
    parser.add_argument("--lift-black", type=float, default=grasp_plug.LIFT_BLACK_M)
    parser.add_argument("--lift-white", type=float, default=grasp_plug.LIFT_WHITE_M)
    parser.add_argument("--height", type=float, default=HOVER_HEIGHT_M, help="hover height above the hole (m)")
    parser.add_argument("--registry", default=REGISTRY_PATH)
    parser.add_argument("--poses", default=save_pose.POSES_PATH)
    parser.add_argument("--plate-view", default=grasp_plug.PLATE_VIEW_DIR)
    parser.add_argument("--camera-pose", default=str(register_holes.CAMERA_POSE_PATH))
    parser.add_argument("--robot-ip", default=LEFT_ROBOT_IP)
    parser.add_argument(
        "--record-wrist-video",
        default=None,
        metavar="PATH",
        help="also write the whole wrist camera stream to this video (.mkv; register_holes.RecordedCamera)",
    )
    parser.add_argument(
        "--lubricate", action=argparse.BooleanOptionalAction, default=lubricate,
        help="dip the plug in the lubricant after the pick (--no-lubricate: the plug is already lubricated)",
    )  # fmt: skip
    parser.add_argument(
        "--sheet-pose", choices=("map", "tag"), default="map",
        help="map: the panel from its holes (sheet_map; not found: ask to move it, look again); tag: the big tag",
    )  # fmt: skip


def load_setup(args):
    """Everything that can fail without hardware, checked before connecting. Returns a dict."""
    registry = sheet_holes.load_registry(args.registry)
    try:
        hole_index = sheet_holes.resolve_target_hole(registry, args.type, args.hole)
    except ValueError as error:
        raise SystemExit(str(error))
    if args.height < hover_hole.MIN_HOVER_HEIGHT_M:
        raise SystemExit(f"--height {args.height} is below the minimum of {hover_hole.MIN_HOVER_HEIGHT_M} m")
    poses = save_pose.load_poses(args.poses)
    if args.lubricate and not poses.get("lubricant"):
        raise SystemExit(f"no lubricant pose in {args.poses}: run save_pose lubricant first (or --no-lubricate)")
    with open(Path(args.plate_view) / "robot_pose.json") as f:
        plate_view_joints = np.array(json.load(f)["joint_configuration"])
    from airo_dataset_tools.data_parsers.pose import Pose

    with open(args.camera_pose) as f:
        tcp_to_camera = Pose.model_validate_json(f.read()).as_homogeneous_matrix()
    return {
        "registry": registry,
        "hole": next(h for h in registry["holes"] if h["index"] == hole_index),
        "lube_joints": np.asarray(poses["lubricant"]["joint_configuration"]) if poses.get("lubricant") else None,
        "viewpoints": poses.get("tag_viewpoints", []),
        "plate_view_joints": plate_view_joints,
        "tcp_to_camera": tcp_to_camera,
    }


def locate_by_map(ur_left, camera, setup, log, out_dir, at_home=None):
    """Phase 3 without the tag: at home, the panel's pose from its holes (sheet_map). A pose from the wide search (the
    panel moved far or turned) is first checked from 0.40 m above the target hole. Returns the target hole's base pose,
    or None and the reason."""
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert, sheet_map

    hole, tcp_to_camera = setup["hole"], setup["tcp_to_camera"]
    log["closer_look_q_ref"] = None  # set when the arm stays at a passed closer look (the hover goes from there)
    dashboard.phase("sheet", "home, find the panel from its holes")
    ur_left.move_to_joint_configuration(LEFT_HOME_JOINTS, joint_speed=TRANSIT_JOINT_SPEED).wait()
    time.sleep(SETTLE_S)
    if at_home is not None:
        at_home()
    cam_pose = ur_left.get_tcp_pose() @ tcp_to_camera
    frame = camera.get_bgr()
    # the arm stands still with the plug in hand; black plugs only: white ones vanish on the bright panel (run 26)
    black = log.get("plug_type") in plug_tool_insert.BLACK_TYPES
    if black and not plug_tool_insert.still_held(frame, log["plug_type"]):
        cv2.imwrite(str(out_dir / "sheet_map_home.png"), frame)
        raise plug_tool_insert.PlugLost("the plug is no longer between the fingertips (home photo)")
    K = np.asarray(camera.intrinsics_matrix())
    sheet = sheet_map.load_map()
    found = sheet_map.locate(frame, cam_pose, K, sheet)
    vis = sheet_map.overlay(frame, found.dets, found.pose, cam_pose, K, sheet)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "sheet_map_home.png"), vis)
    dashboard.image("step/sheet_map", vis)
    entry = {"ok": found.ok, "detections": found.detections, "inliers": found.inliers, "rms_px": found.rms_px,
             "wide": found.wide, "seconds": found.seconds, "reason": found.reason}  # fmt: skip
    log["sheet_map"] = entry
    if not found.ok:
        return None, f"panel not found from its holes ({found.reason})"
    hole_pose, corrected = sheet_map.hole_pose(found.pose, hole, sheet)
    entry.update({"base_from_sheet": found.pose.tolist(), "corrected": corrected,
                  "turn_deg": sheet_map.turn_deg(found.pose, sheet["nominal"])})  # fmt: skip
    dashboard.phase("sheet", f"panel found from {found.inliers} holes ({found.seconds:.1f} s, turned "
                    f"{entry['turn_deg']:.0f} deg); hole {hole['index']} at "
                    f"{np.round(hole_pose[:3, 3] * 100, 1).tolist()} cm")  # fmt: skip
    if found.wide:
        _, q_ref = plug_tool_insert.reference_for(hole_pose[:3, 3], hole["index"], tcp_to_camera)
        image, view_pose = plug_tool_insert.look_down(
            ur_left, camera, tcp_to_camera, hole_pose[:3, 3], sheet_map.VERIFY_HEIGHT_M, "sheet_map_verify", out_dir,
            q_ref,
        )  # fmt: skip
        if black and not plug_tool_insert.still_held(image, log["plug_type"]):
            raise plug_tool_insert.PlugLost("the plug is no longer between the fingertips (closer look photo)")
        ok, text, vis, refined = sheet_map.verify_view(image, view_pose, K, found.pose, sheet)
        cv2.imwrite(str(out_dir / "sheet_map_verify_found.png"), vis)
        entry["verify"] = {"ok": ok, "text": text, "base_from_sheet": refined.tolist()}
        dashboard.phase("sheet", f"closer look: {text}")
        if not ok:
            ur_left.move_to_joint_configuration(LEFT_HOME_JOINTS, joint_speed=TRANSIT_JOINT_SPEED).wait()
            return None, f"the closer look did not match the panel ({text})"
        log["closer_look_q_ref"] = [float(v) for v in q_ref]  # run 50: no trip home and back before the hover
        hole_pose, _ = sheet_map.hole_pose(refined, hole, sheet)  # the closer look's pose is the better one
    return hole_pose, ""


def run_to_hover(ur_left, camera, gripper, setup, args, log, at_home=None, confirm_phases=True, finger=None,
                 out_dir=None):  # noqa: C901  # fmt: skip
    """Phases 1-4: pick a plug of args.type, lubricate it, find the sheet, hover above the target hole.

    Each phase waits for Enter; with confirm_phases=False (the caller confirmed the whole cycle) none does, the grasp
    plan goes ahead after a short look, a steadily found tag is accepted and the hover move is not asked for. An
    unconfirmed hold, a tag that is not found and an unreachable hover still ask. Returns True when ur_left hovers above the hole holding the plug, False if the
    operator stopped before that (the arm then stays where it is). `finger`: a finger_ipc.FingerReader for the hold vote
    (camera + taxels + mic); without it the camera decides alone. The sheet: from its holes (--sheet-pose map,
    locate_by_map; not found or out of reach: a dashboard request to move the panel, a look every ASK_LOOK_S, on
    once it holds still) or the big tag (--sheet-pose tag, find_sheet). `out_dir`: where the sheet images go."""
    hole, hole_index, tcp_to_camera = setup["hole"], setup["hole"]["index"], setup["tcp_to_camera"]
    log.update({"plug_type": args.type, "target_hole": hole_index, "hover_height_m": args.height})

    # 1. pick (the plan window's Enter is this phase's confirmation); an unconfirmed hold re-grasps: the 2F-85
    # closed on nothing or squeezed the plug out (2026-12-11: twice on 31 mm plugs, "camera no, taxels no")
    if confirm_phases:
        wait_enter("phase 1/4: pick the plug (plate view, then the plan window)")
    held = None
    tray_asks = []

    def pick():
        """grasp_plug.pick; a tray it cannot pick from asks the operator (the arm waits at the plate view, open),
        and after an ask the plan must hold still over two looks (settle) before the arm moves."""
        while True:
            try:
                return grasp_plug.pick(
                    ur_left, camera, gripper, tcp_to_camera, setup["plate_view_joints"], args.type, args.number,
                    args.lift_black, args.lift_white, require_type=True, auto=not confirm_phases, finger=finger,
                    settle=ASK_LOOK_S if tray_asks and not confirm_phases else 0.0,
                )  # fmt: skip
            except grasp_plug.TrayProblem as tray:
                if getattr(args, "demo", False) and tray.problem.startswith("no usable plug"):
                    # demo_loop chose this type from its own look: no 3 min of asking, it looks again
                    raise SystemExit(f"{tray.problem}: back to the demo for a new look") from None
                if not tray_asks or tray_asks[-1] != tray.problem:
                    print(f"[pick] {tray.problem}")
                    dashboard.phase("attention", f"{tray.problem[0].upper()}{tray.problem[1:]}. {tray.request}; "
                                    "I go on once the tray holds still")  # fmt: skip
                tray_asks.append(tray.problem)
                log["tray_asks"] = tray_asks
                if len(tray_asks) > ASK_LOOKS:
                    raise SystemExit(f"{tray.problem}; looked {ASK_LOOKS} times") from None
                if confirm_phases:
                    wait_enter("tray fixed: look again")
                else:
                    time.sleep(ASK_LOOK_S)

    pick_try = 0
    while True:
        pick_try += 1
        if pick_try > 1:
            print(f"[pick] grasp {pick_try - 1} left nothing held: picking again (attempt {pick_try})")
            dashboard.phase("plan", f"grasp attempt {pick_try - 1} not held: trying again")
            if confirm_phases:
                wait_enter(f"pick retry {pick_try} (plate view, then the plan window)")
        held = pick()
        log["pick_attempts"] = pick_try
        if held is not False or (GRASP_RETRIES and pick_try >= GRASP_RETRIES):
            break
        if getattr(args, "demo", False) and pick_try >= DEMO_TRIES:  # demo_loop goes on with another type
            raise SystemExit(f"the {args.type.replace('_', ' ')} plug was not held after {pick_try} grasps: "
                             f"{DEMO_OTHER_TYPE}")  # fmt: skip
    log["held_confirmed"] = held
    if held is None:
        print("aborted, not moving")
        return False
    if not held:
        print("the plug is not held (wrist image); stopping")
        dashboard.phase("stopped", "plug not held after the grasp")
        return False

    # 2. lubricate (skipped when the plug was lubricated beforehand)
    dashboard.phase("lubricate", "dip" if args.lubricate else "skipped (pre-lubricated)")
    log["lubricated"] = bool(args.lubricate)
    if args.lubricate:
        if confirm_phases:
            wait_enter("phase 2/4: move to the lubricant and dip the plug")
        lubricate(ur_left, setup["lube_joints"], log)
    else:
        print("[lube] skipped (--no-lubricate): straight to home and the tag search")

    # 3. home + look for the sheet
    if confirm_phases:
        wait_enter("phase 3/4: go home and look for the big tag")
    log["unreachable_attempts"] = []
    out_dir = Path(out_dir) if out_dir is not None else Path(LOG_DIR) / time.strftime("%Y%m%d_%H%M%S")
    by_map = getattr(args, "sheet_pose", "map") == "map"
    asks = []

    last = [None]  # the last good look's hole pose, after an ask (a failed look in between keeps it: run 47)

    def ask(problem):
        """The panel has to move: say so on the dashboard (once per problem), look again in ASK_LOOK_S (or Enter at a
        terminal). False: ASK_LOOKS looks without success."""
        if not asks or asks[-1] != problem:
            print(f"[sheet] {problem}")
            dashboard.phase("attention", f"{problem}. Please move the panel a little; I go on once it holds still")
        asks.append(problem)
        log["sheet_asks"] = asks
        if len(asks) > ASK_LOOKS:
            dashboard.phase("stopped", f"{problem}; looked {ASK_LOOKS} times, the plug stays in the gripper")
            return False
        if confirm_phases:
            wait_enter("panel moved: look again")
        else:
            time.sleep(ASK_LOOK_S)
        return True

    while True:
        if by_map:
            hole_pose, problem = locate_by_map(ur_left, camera, setup, log, out_dir, at_home=at_home)
            if hole_pose is None:
                if not ask(problem):
                    return False
                continue
            if asks and not confirm_phases:  # after an ask: the same pose twice in a row (hands off the panel)
                prev, last[0] = last[0], hole_pose
                if prev is None or np.linalg.norm(prev[:3, 3] - hole_pose[:3, 3]) > STILL_M:
                    dashboard.phase("sheet", "panel found: checking that it holds still")
                    time.sleep(ASK_LOOK_S)
                    continue
        else:
            dashboard.phase("tag search", "home, find the big tag")
            big_pose = find_sheet(
                ur_left, camera, setup["registry"], tcp_to_camera, setup["viewpoints"], hole_index, at_home=at_home,
                accept_found=not confirm_phases,
            )  # fmt: skip
            if big_pose is None:
                print("aborted, not moving")
                return False
            log["big_marker_pose_in_base"] = big_pose.tolist()
            hole_pose = sheet_holes.hole_pose_from_sheet(big_pose, hole)
            dashboard.phase("tag search", f"hole {hole_index} at {np.round(hole_pose[:3, 3] * 100, 1).tolist()} cm")

        # 4. hover, if the robot can get there; otherwise the operator moves the sheet and the tag is found again
        try:
            target = hover_hole.plan_hover(ur_left, hole, hole_pose, args.height, TRANSIT_JOINT_SPEED)
            break
        except hover_hole.HoverUnreachable as error:
            reach = float(np.linalg.norm(hole_pose[:2, 3]))
            log["unreachable_attempts"].append({"hole_pose_in_base": hole_pose.tolist(), "reason": str(error)})
            if by_map:
                if not ask(f"hole {hole_index} is out of reach ({reach * 100:.0f} cm from the robot): move it closer"):
                    return False
                continue
            print(
                f"\n[hover] hole {hole_index} cannot be reached: {error}. It is {reach * 100:.0f} cm from the "
                f"robot base horizontally (a UR5e reaches ~85 cm, less for a hover above it). Move the metal "
                "sheet so the hole is closer to ur_left (the arm stays where it is, holding the plug)."
            )
            wait_enter("sheet moved: go home and find it again")

    if confirm_phases and not grasp_plug.confirm("phase 4/4: move ur_left to the hover pose?"):
        print("not moving")
        return False
    dashboard.phase("hover", f"move above hole {hole_index}")
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert

    q_ref = log.pop("closer_look_q_ref", None)
    if q_ref is not None and plug_tool_insert.ik_near(target, q_ref):  # from the closer look, same arm configuration
        plug_tool_insert.move_near(ur_left, target, q_ref)
    else:
        if q_ref is not None:  # no IK near the hole's reference: the usual move, from home
            ur_left.move_to_joint_configuration(LEFT_HOME_JOINTS, joint_speed=TRANSIT_JOINT_SPEED).wait()
            target = hover_hole.plan_hover(ur_left, hole, hole_pose, args.height, TRANSIT_JOINT_SPEED)
        ur_left.move_to_tcp_pose(target, joint_speed=TRANSIT_JOINT_SPEED).wait()
    reached = ur_left.get_tcp_pose()  # flange
    dashboard.phase("hover", f"{np.linalg.norm(reached[:3, 3] - target[:3, 3]) * 1000:.1f} mm from the target")
    log["hole_pose_in_base"] = hole_pose.tolist()
    log["hover_tcp_pose"] = reached.tolist()
    print(f"hovering above hole {hole_index}, {np.linalg.norm(reached[:3, 3] - target[:3, 3]) * 1000:.1f} mm from "
          "the target")  # fmt: skip
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--auto", action="store_true", help="no confirmations (run_to_hover confirm_phases=False)")
    parser.add_argument("--rerun", action=argparse.BooleanOptionalAction, default=True, help="log to the Rerun dashboard")
    args = parser.parse_args()
    setup = load_setup(args)
    print(f"plan: pick a {args.type} plug -> lubricate -> hover {args.height * 100:.0f} cm above hole "
          f"{setup['hole']['index']}; {len(setup['viewpoints'])} recorded tag viewpoint(s) besides home")  # fmt: skip

    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    from robot_imitation_glue.ur5station.plugs import gripper as gripper_module

    grasp_plug.load_detector()
    ur_left = URrtde(ip_address=args.robot_ip)
    if args.rerun:
        dashboard.start()
    camera, close_camera = register_holes.open_wrist_camera(
        args.record_wrist_video, on_frame=dashboard.wrist_frame if args.rerun else None
    )
    stop_follow = threading.Event()
    dashboard.follow_robot(ur_left, stop_follow)
    gripper = gripper_module.make_gripper()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = Path(LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    log = {"stamp": stamp}
    try:
        if run_to_hover(ur_left, camera, gripper, setup, args, log, confirm_phases=not args.auto):
            print("done")
    finally:
        stop_follow.set()
        close_camera()
        with open(log_dir / f"{stamp}.json", "w") as f:
            json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
