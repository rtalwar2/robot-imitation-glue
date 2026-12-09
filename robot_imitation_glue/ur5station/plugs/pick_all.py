"""
Pick every plug on the tray, one after another, for the robustness test and the fingertip analysis.

    python -m robot_imitation_glue.ur5station.plugs.pick_all [--max-picks N]

Each round picks the known plug with the most finger clearance (grasp_plug.pick, auto), then waits until the wrist
camera sees the gripper empty for REMOVED_FOR_S (the operator takes the plug out). Stops when no plug is left, after
MAX_FAILURES failed picks in a row, or on q in the plan window. Per pick, outputs/plugs/pick_all/<session>/pick_NN.npz
holds the wrist force/TCP, every fingertip reading the publisher delivered and the robot phases; session.json lists
the picks with their grasp logs.
"""

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from robot_imitation_glue.ur5station.plugs import dashboard, grasp_plug, register_holes
from robot_imitation_glue.ur5station.plugs.finger_ipc import BASES, FingerReader, mic_since

OUT_DIR = "outputs/plugs/pick_all"
RECORD_HZ = 100
REMOVED_FOR_S = 2.0
LATE_FRAMES_S = 4.0  # an empty grasp is saved this long after the hold check
MAX_FAILURES = 3
STOP_MESSAGES = ("no usable plug", "no plug can be grasped")


class Recorder:
    """Thread: wrist TCP + force at RECORD_HZ and each new fingertip reading, buffered until take()."""

    def __init__(self, ur_left, finger):
        self.ur_left, self.finger = ur_left, finger
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.matrix_seen, self.tof_seen, self.camera_seen = np.zeros(len(BASES)), 0.0, 0.0
        self.mic_count = None
        self._clear()
        self.thread = threading.Thread(target=self._run, name="pick_all recorder", daemon=True)
        self.thread.start()

    def _clear(self):
        self.robot, self.matrix, self.tof, self.camera, self.phases = [], [], [], [], []
        self.mic, self.mic_blocks = [], []  # audio (2, n) blocks; (host time of the newest sample, samples so far)
        self.mic_total = 0

    def phase(self, t, name, detail):
        with self.lock:
            self.phases.append((t, name, detail))

    def _run(self):
        receive = self.ur_left.rtde_receive
        while not self.stop.is_set():
            t = time.time()
            row = [t, *receive.getActualTCPPose(), *receive.getActualTCPForce()]
            frame = self.finger.latest() if self.finger is not None else None
            with self.lock:
                self.robot.append(row)
                if frame is not None:
                    self._add_finger(frame)
            self.stop.wait(1 / RECORD_HZ)

    def _add_finger(self, frame):
        for i in range(len(BASES)):
            if frame.matrix_time[i] > self.matrix_seen[i]:
                self.matrix_seen[i] = frame.matrix_time[i]
                self.matrix.append((frame.matrix_time[i], i, frame.matrix[i].ravel().copy()))
        if frame.tof_time[0] > self.tof_seen:
            self.tof_seen = frame.tof_time[0]
            self.tof.append((frame.tof_time[0], frame.tof_mm.copy()))
        if frame.camera_time[0] > self.camera_seen:
            self.camera_seen = frame.camera_time[0]
            self.camera.append((frame.camera_time[0], frame.camera.copy()))
        if self.mic_count is None:
            self.mic_count = int(frame.mic_count[0])
        audio, self.mic_count = mic_since(frame, self.mic_count)
        if audio.shape[1]:
            self.mic.append(audio)
            self.mic_total += audio.shape[1]
            self.mic_blocks.append((frame.mic_time[0], self.mic_total))

    def take(self, path):
        """Save everything since the last take() to `path` (.npz) and start a new buffer."""
        with self.lock:
            robot, matrix, tof, camera = self.robot, self.matrix, self.tof, self.camera
            mic, mic_blocks, phases = self.mic, self.mic_blocks, self.phases
            self._clear()
        np.savez_compressed(
            path,
            robot=np.array(robot, np.float64).reshape(-1, 13),  # t, TCP pose (x y z rx ry rz), force (Fx..Tz)
            matrix_time=np.array([m[0] for m in matrix]),
            matrix_base=np.array([m[1] for m in matrix], np.int8),  # index into bases
            matrix=np.array([m[2] for m in matrix], np.uint16).reshape(-1, 16),  # taxel p at row p//4, col p%4
            bases=np.array(BASES),
            tof_time=np.array([x[0] for x in tof]),
            tof_mm=np.array([x[1] for x in tof], np.float32).reshape(-1, 8, 8),
            camera_time=np.array([x[0] for x in camera]),
            camera=np.array([x[1] for x in camera], np.uint8).reshape(-1, 320, 320),
            mic=np.concatenate(mic, axis=1) if mic else np.zeros((2, 0), np.int16),  # 16 kHz, left/right
            mic_block_time=np.array([b[0] for b in mic_blocks]),  # host time of the block's last sample
            mic_block_end=np.array([b[1] for b in mic_blocks], np.int64),  # samples in `mic` up to that block
            phase_time=np.array([p[0] for p in phases]),
            phase=np.array([f"{p[1]}: {p[2]}" if p[2] else p[1] for p in phases]),
        )

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)


def wait_until_removed(camera, color):
    dashboard.phase("handover", "take the plug out of the gripper")
    empty_since = None
    while True:
        now = time.time()
        if grasp_plug.plug_in_gripper(camera.get_bgr(), color):
            empty_since = None
        elif empty_since is None:
            empty_since = now
        elif now - empty_since >= REMOVED_FOR_S:
            break
        time.sleep(0.1)
    dashboard.phase("handover", "plug removed")


def picked_centers(session_dir):
    """Base positions of the plugs a pick_all session picked (now empty tray spots)."""
    session = json.loads((session_dir / "session.json").read_text())
    logs = [Path(grasp_plug.LOG_DIR) / f"{p['grasp']}.json" for p in session["picks"] if p["held"] and not p.get("miss")]
    return [json.loads(log.read_text())["plug_center_base"] for log in logs if log.exists()]


def newest_grasp_log():
    logs = sorted(p for p in Path(grasp_plug.LOG_DIR).glob("*.json") if len(p.stem) == 15)  # YYYYmmdd_HHMMSS.json
    return json.loads(logs[-1].read_text()) if logs else {}


def main():  # noqa: C901
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-picks", type=int, default=20)
    parser.add_argument("--miss-every", type=int, default=0, help="every Nth round closes on the empty tray (0 = never)")
    parser.add_argument("--spots-from", nargs="*", default=[], help="pick_all session dirs whose picked plug positions "
                        "are known-empty tray spots for misses (this run's own picks are added as it goes)")  # fmt: skip
    parser.add_argument("--finger", action=argparse.BooleanOptionalAction, default=True, help="record the fingertip")
    parser.add_argument("--rerun", action=argparse.BooleanOptionalAction, default=True, help="log to the Rerun dashboard")
    parser.add_argument("--robot-ip", default=grasp_plug.LEFT_ROBOT_IP)
    args = parser.parse_args()

    from airo_dataset_tools.data_parsers.pose import Pose
    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    from robot_imitation_glue.ur5station.plugs import gripper as gripper_module

    with open(register_holes.CAMERA_POSE_PATH) as f:
        tcp_to_camera = Pose.model_validate_json(f.read()).as_homogeneous_matrix()
    with open(Path(grasp_plug.PLATE_VIEW_DIR) / "robot_pose.json") as f:
        plate_view_joints = np.array(json.load(f)["joint_configuration"])

    session = time.strftime("%Y%m%d_%H%M%S")
    out = Path(OUT_DIR) / session
    out.mkdir(parents=True, exist_ok=True)
    grasp_plug.load_detector()
    ur_left = URrtde(ip_address=args.robot_ip)
    if args.rerun:
        dashboard.start()
    camera, close_camera = register_holes.open_wrist_camera(on_frame=dashboard.wrist_frame if args.rerun else None)
    stop_follow = threading.Event()
    dashboard.follow_robot(ur_left, stop_follow)
    gripper = gripper_module.make_gripper()
    recorder = Recorder(ur_left, FingerReader() if args.finger else None)
    dashboard.phase_listeners.append(recorder.phase)
    picks, failures, rounds = [], 0, 0
    spots = [center for d in args.spots_from for center in picked_centers(Path(d))]
    summary = {"session": session, "picks": picks}
    try:
        while len(picks) < args.max_picks and failures < MAX_FAILURES:
            n, rounds = rounds, rounds + 1
            dashboard.phase("pick_all", f"round {n + 1}: {sum(p['held'] for p in picks)} plugs picked so far")
            try:
                held = grasp_plug.pick(
                    ur_left, camera, gripper, tcp_to_camera, plate_view_joints, grasp_plug.ANY_TYPE, None,
                    grasp_plug.LIFT_BLACK_M, grasp_plug.LIFT_WHITE_M, auto=True,
                    miss=args.miss_every > 0 and n % args.miss_every == args.miss_every - 1, miss_spots=spots,
                    finger=recorder.finger,
                )  # fmt: skip
            except SystemExit as error:
                message = str(error)
                if message.startswith(STOP_MESSAGES):
                    dashboard.phase("pick_all", f"stop: {message}")
                    recorder.take(out / f"end_{n:02d}.npz")
                    break
                failures += 1
                dashboard.phase("pick_all", f"pick failed: {message}")
                recorder.take(out / f"failed_{n:02d}.npz")
                continue
            if held is None:
                dashboard.phase("pick_all", "aborted")
                break
            log = newest_grasp_log()
            miss = log.get("miss_offset_m") is not None
            entry = {"round": n, "grasp": log.get("stamp"), "type": log.get("plug_type"), "held": bool(held), "miss": miss}
            if miss:  # a deliberate empty grasp is not a failure; a plug grabbed anyway is removed like any other
                dashboard.phase("pick_all", "miss on purpose: " + ("plug held anyway" if held else "empty, as planned"))
                if held:
                    wait_until_removed(camera, "white" if log.get("plug_type") == "white" else "black")
            elif held:
                spots.append(log["plug_center_base"])
                failures = 0
                wait_until_removed(camera, "white" if log.get("plug_type") == "white" else "black")
            else:
                failures += 1
                dashboard.phase("pick_all", "plug not held")
            if not held:  # fingertip camera frames arrive ~2-3 s after capture: keep recording the closed gripper
                time.sleep(LATE_FRAMES_S)
            entry["recording"] = f"pick_{n:02d}.npz"
            recorder.take(out / entry["recording"])
            picks.append(entry)
            (out / "session.json").write_text(json.dumps(summary, indent=2))
    finally:
        recorder.close()
        recorder.take(out / f"last_{rounds:02d}.npz")  # the unfinished round, if stopped mid-way
        stop_follow.set()
        close_camera()
        (out / "session.json").write_text(json.dumps(summary, indent=2))
        held = [p for p in picks if p["held"] and not p["miss"]]
        print(f"pick_all {session}: {len(held)}/{sum(not p['miss'] for p in picks)} picks held, {sum(p['miss'] for p in picks)} misses "
              f"({', '.join(p['type'] or '?' for p in held)}); recordings in {out}")  # fmt: skip


if __name__ == "__main__":
    main()
