"""
Register the holes of the car sheet in front of ur_left, relative to the big ArUco tag on the sheet.

Only an operator at the station runs this (it opens the wrist camera and puts ur_left in freedrive):

    python -m robot_imitation_glue.ur5station.plugs.register_holes --big-size <side length in m>

Tags: 4x4_250 ArUco. The big sheet tag is a negative print (white ring); the small one is a normal tag.

Procedure:
  1. g  -> freedrive ur_left, point the wrist camera at the big tag, let go of the arm, press b (captures the big tag).
  2. Put the small tag (the bottle tag) flat on a hole, centred. Freedrive the camera over it (closer is more
     accurate, ~15-30 cm), let go, press Enter. Repeat for every hole; the hole number is printed and drawn.
  3. q  -> quit. The registry is saved after every capture, so a crash loses nothing; rerunning appends.

Each capture averages N_CAPTURE_FRAMES frames and is rejected if the marker is missed too often or the arm moved
(let go of it before pressing a key). Hole poses are stored in ur_left's base frame (via the hand-eye calibration)
and in the big tag's frame; when the big tag is also in view, a hand-eye-free same-image estimate is stored too.
The plug of each hole is filled in later (`plug` field, one of sheet_holes.PLUG_TYPES).

Keys: g freedrive on/off | b capture big tag | Enter capture hole | u undo last hole | q/Esc quit
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import sheet_holes


def ask(prompt):
    """input() after dropping keys typed meanwhile (e.g. window keys that also reached the terminal)."""
    import sys
    import termios

    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return input(prompt)

LEFT_ROBOT_IP = "10.42.0.163"  # arm with the gripper and the wrist camera
# flange -> wrist camera (pendant TCP must stay 0), OpenCV Park eye-in-hand on 14 samples of
# calibration_2026-12-08_wrist6; the fixed board lands within 1.5 mm mean / 3.3 mm max in the base frame.
CAMERA_POSE_PATH = Path(__file__).parent / "camera_pose_left_wrist.json"
# the wrist RealSense by serial: another RealSense (the instrumentation scene camera) may be connected too
WRIST_CAMERA_SERIAL = "817612070315"
REGISTRY_PATH = "outputs/plugs/sheet_holes.json"
DEBUG_FRAME_PATH = "outputs/plugs/last_rejected_capture.png"
SMALL_MARKER_SIZE = 0.031  # m, the bottle-cap tag
# Pinned ids. Unpinned, a plain detector reads the big tag's black frame + white inside as a (nearly all-white)
# phantom id 190 and lets it take a role (seen 2026-10-28), so only these ids are ever accepted.
BIG_MARKER_ID = 1
SMALL_MARKER_ID = 8
# m, the big sheet tag: outer edge of its WHITE 6x6-block square (negative print), not the black frame around it
BIG_MARKER_SIZE = 0.077

N_CAPTURE_FRAMES = 15
MIN_DETECTED_FRAMES = 10
MAX_TCP_MOTION_M = 0.001  # arm must stand still during a capture
MAX_POSITION_STD_MM = 1.5
MAX_ROTATION_SPREAD_DEG = 3.0

CAMERA_RECONNECT_TIMEOUT_S: float = 60  # the demo (plug_tool_insert --demo) waits without a limit
camera_lost_listeners = []  # f(message): the camera is lost / back (the demo's dashboard)
LOCK_EXPOSURE = False  # see configure_exposure: a locked exposure flickers under the lab lights
POWER_LINE_HZ = 50
POWER_LINE_OPTION = {50: 1, 60: 2}  # librealsense's power_line_frequency values

ENTER_KEYS = (10, 13)


def configure_exposure(realsense, lock=None, exposure_gain=None, warmup_frames=30, name="camera"):
    """Exposure of an opened airo Realsense. Anti-flicker is set to POWER_LINE_HZ either way.

    lock=False (LOCK_EXPOSURE, the default): auto-exposure. lock=True: auto-exposure off at `exposure_gain` =
    (exposure, gain), or at the values auto-exposure settles on over `warmup_frames` if None. Returns the locked
    values, or None with auto-exposure.

    2026-11-05: locked at 16.6 ms the wrist frames beat against the lab's mains-powered lights (mean brightness
    117..171 over 45 frames, auto-exposure 115..116), so locking is off by default."""
    import pyrealsense2 as rs

    lock = LOCK_EXPOSURE if lock is None else lock
    color_sensor = realsense.pipeline.get_active_profile().get_device().first_color_sensor()
    if color_sensor.supports(rs.option.power_line_frequency):
        color_sensor.set_option(rs.option.power_line_frequency, POWER_LINE_OPTION[POWER_LINE_HZ])
    if not lock:
        color_sensor.set_option(rs.option.enable_auto_exposure, 1)
        print(f"[{name}] auto-exposure, anti-flicker {POWER_LINE_HZ} Hz")
        return None
    if exposure_gain is None:
        for _ in range(warmup_frames):
            realsense.grab_images()
        exposure_gain = (color_sensor.get_option(rs.option.exposure), color_sensor.get_option(rs.option.gain))
    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
    color_sensor.set_option(rs.option.exposure, exposure_gain[0])
    color_sensor.set_option(rs.option.gain, exposure_gain[1])
    print(f"[{name}] auto-exposure locked at exposure={exposure_gain[0]} gain={exposure_gain[1]}")
    return exposure_gain


class WristCamera:
    """The wrist RealSense, reopened after a USB dropout (freedriving the arm can tug the cable) instead of
    crashing. Exposure: configure_exposure (auto-exposure by default; with LOCK_EXPOSURE the values locked at
    the first open are reapplied after a reconnect). With depth=True the depth stream is aligned to the
    colour frame (airo's Realsense does the alignment) and get_depth() returns metres. `serial` picks the camera
    (default the wrist one); the class also serves other RealSenses (`name` is used in messages)."""

    def __init__(self, depth=False, serial=WRIST_CAMERA_SERIAL, fps=15, name="wrist camera"):
        self.depth = depth
        self.serial = serial
        self.fps = fps
        self.name = name
        self.exposure_gain = None
        self._open()

    def _open(self, warmup_frames=30):
        from airo_camera_toolkit.cameras.realsense.realsense import Realsense

        self.camera = Realsense(
            resolution=Realsense.RESOLUTION_720,
            fps=self.fps,
            enable_depth=self.depth,
            enable_pointcloud=False,
            serial_number=self.serial,
        )
        self.exposure_gain = configure_exposure(
            self.camera, exposure_gain=self.exposure_gain, warmup_frames=warmup_frames, name=self.name
        )

    def _grab(self):
        from airo_camera_toolkit.utils.image_converter import ImageConverter

        self.camera.grab_images()
        return ImageConverter.from_numpy_int_format(self.camera.retrieve_rgb_image_as_int()).image_in_opencv_format

    def get_depth(self):
        """Depth (m) of the frame grabbed by the last get_bgr()."""
        return self.camera.retrieve_depth_map()

    def intrinsics_matrix(self):
        return self.camera.intrinsics_matrix()

    def get_bgr(self):
        try:
            return self._grab()
        except RuntimeError as error:
            print(
                f"[{self.name}] lost: {error} -- check its USB cable; reconnecting for up to "
                f"{CAMERA_RECONNECT_TIMEOUT_S} s"
            )
        try:
            self.camera.pipeline.stop()
        except RuntimeError:
            pass
        for listener in camera_lost_listeners:
            listener(f"{self.name} lost: check its USB cable; I wait here and go on once it is back")
        deadline = time.monotonic() + CAMERA_RECONNECT_TIMEOUT_S
        said = time.monotonic()
        while True:
            time.sleep(1.0)
            try:
                self._open()
                print(f"[{self.name}] reconnected")
                for listener in camera_lost_listeners:
                    listener(f"{self.name} back")
                return self._grab()
            except Exception:  # noqa: BLE001  a missing camera also raises ValueError/IndexError in airo's Realsense
                if time.monotonic() > deadline:
                    raise
                if time.monotonic() - said > 30:  # a heartbeat for demo_loop's no-progress watchdog
                    said = time.monotonic()
                    print(f"[{self.name}] still waiting for the camera")


def is_inverted_marker(gray_image, marker_corners):
    """True if the marker's border ring is white (a negative print, like the big sheet tag), False if black.

    The detected corners are the outer corners of the border ring; the marker is warped to 6x6 cells of 10 px and
    the ring's mean is compared with the patch's Otsu threshold."""
    cell = 10
    side = 6 * cell
    target = np.array([[0, 0], [side, 0], [side, side], [0, side]], np.float32)
    warp = cv2.getPerspectiveTransform(np.asarray(marker_corners, np.float32).reshape(4, 2), target)
    patch = cv2.warpPerspective(gray_image, warp, (side, side))
    threshold, _ = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ring = np.ones((side, side), bool)
    ring[cell + 2 : side - cell - 2, cell + 2 : side - cell - 2] = False
    ring[: cell // 2 - 2, :] = ring[:, : cell // 2 - 2] = False  # stay off the edge, where the outside bleeds in
    ring[side - cell // 2 + 2 :, :] = ring[:, side - cell // 2 + 2 :] = False
    return bool(patch[ring].mean() > threshold)


class MarkerReader:
    """Detects the big and small tag (4x4_250 ArUco) in a frame. They are told apart by polarity: the big sheet
    tag is printed in negative (white border ring, OpenCV's "inverted marker"), the small bottle tag is a normal
    black-bordered tag. --big-id/--small-id additionally filter by id. A role seen more than once is skipped.

    Two detectors: with detectInvertedMarker on, OpenCV 4.10 places a NORMAL tag's corners ~10% inside its real
    edge (checked on synthetic tags; that would make every hole ~10% too far away), while a negative tag's corners
    are exact. So normal tags come from a plain detector, and only negative tags are taken from the inverted one."""

    def __init__(self, intrinsics, big_size, small_size, big_id=None, small_id=None):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
        inverted_params = cv2.aruco.DetectorParameters()
        inverted_params.detectInvertedMarker = True
        self.detectors = {
            "small": cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters()),
            "big": cv2.aruco.ArucoDetector(dictionary, inverted_params),
        }
        self.intrinsics = intrinsics
        self.sizes = {"big": big_size, "small": small_size}
        self.wanted_ids = {"big": big_id, "small": small_id}
        self.ids = dict(self.wanted_ids)  # id last seen per role, recorded in the registry

    def read(self, image_bgr):
        """Returns ({"big": pose_in_camera or None, "small": ...}, detection result or None)."""
        from airo_camera_toolkit.calibration.fiducial_markers import (
            ArucoMarkerDetectionResult,
            get_poses_of_aruco_markers,
            refine_corner_detection,
        )

        poses = {"big": None, "small": None}
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        kept_corners, kept_ids = [], []
        for role, detector in self.detectors.items():
            corners, ids, _ = detector.detectMarkers(image_bgr)
            if ids is None or len(corners) == 0:
                continue
            corners = refine_corner_detection(image_bgr, np.stack(corners))
            indices = [
                k
                for k, marker_id in enumerate(int(i) for i in ids.flatten())
                if is_inverted_marker(gray, corners[k]) == (role == "big")
                and self.wanted_ids[role] in (None, marker_id)
            ]
            kept_corners += [corners[k] for k in indices]
            kept_ids += [ids[k] for k in indices]
            if len(indices) != 1:
                continue
            k = indices[0]
            single = ArucoMarkerDetectionResult(corners[k : k + 1], ids[k : k + 1], image_bgr)
            marker_poses = get_poses_of_aruco_markers(single, self.sizes[role], self.intrinsics)
            if marker_poses:
                poses[role] = marker_poses[0]
                self.ids[role] = int(ids[k, 0])
        if not kept_ids:
            return poses, None
        return poses, ArucoMarkerDetectionResult(np.stack(kept_corners), np.stack(kept_ids), image_bgr)


def draw_axes(image_bgr, pose_in_camera, intrinsics, length):
    rvec, _ = cv2.Rodrigues(sheet_holes.project_to_rotation(pose_in_camera[:3, :3]))
    cv2.drawFrameAxes(image_bgr, intrinsics, None, rvec, pose_in_camera[:3, 3], length, 2)


def project(point_in_base, camera_pose_in_base, intrinsics):
    p = np.linalg.inv(camera_pose_in_base) @ np.append(point_in_base, 1.0)
    if p[2] <= 0:
        return None
    uv = intrinsics @ p[:3]
    return int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))


def put_big_tag_check(vis, big_marker, camera_pose_in_base, big_in_camera, big_size):
    """Live consistency check: the big tag seen now vs its stored pose (both in the base frame). With a correct tag
    size and hand-eye calibration these agree to a few mm from any viewpoint. A gap that grows as the camera moves
    away from where b was pressed means a wrong tag size; the implied size is shown once the views are 5 cm apart."""
    stored = np.asarray(big_marker["pose_in_base"])
    live = camera_pose_in_base @ big_in_camera
    gap_mm = np.linalg.norm(live[:3, 3] - stored[:3, 3]) * 1000
    text = f"big tag live vs stored: {gap_mm:.0f} mm, {sheet_holes.rotation_angle_deg(live[:3, :3], stored[:3, :3]):.1f} deg"
    if big_marker.get("camera_position_in_base") is not None:
        scale = sheet_holes.implied_scale(
            big_marker["camera_position_in_base"], stored[:3, 3], camera_pose_in_base[:3, 3], live[:3, 3]
        )
        if scale is not None:
            text += f" | implied tag size {scale * big_size * 100:.1f} cm (set {big_size * 100:.1f})"
    color = (0, 255, 0) if gap_mm < 5 else (0, 0, 255)
    cv2.putText(vis, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


class RecordedCamera:
    """A WristCamera whose whole stream is also written to a video (--record-wrist-video), e.g. to show the pick,
    lubricant and tag search views next to an external recording. The camera can only be opened by one process, so
    the script that uses it has to record it.

    One thread grabs every frame and hands it to ffmpeg (H.264 .mkv at the camera's nominal fps; the real time of
    each frame, as unix time, is in `<path>.times.txt`, one line per frame). get_bgr() returns the next frame that thread grabs after the call, get_depth() the
    depth of that same frame. close() ends the video."""

    FRAME_TIMEOUT_S: float | None = 60.0  # > WristCamera's reconnect timeout: a lost camera raises there first

    def __init__(self, camera, path=None, on_frame=None):
        import threading

        self.camera = camera
        self.depth = camera.depth
        self.on_frame = on_frame  # on_frame(bgr, unix time), from the grabbing thread (the Rerun dashboard)
        first = camera.get_bgr()
        self._size = first.shape[1], first.shape[0]
        self.path, self._video = None, None  # _video: (ffmpeg process, frame times file)
        self._video_lock = threading.Lock()
        self._new_frame = threading.Condition()
        self._frame = (0, first, camera.get_depth() if self.depth else None)
        self._error = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="wrist camera recorder", daemon=True)
        self._thread.start()
        if path is not None:
            self.record(path)

    def record(self, path):
        """Write the stream to a new video at `path` (the previous one is closed first), until stop_recording()."""
        import subprocess

        self.stop_recording()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        video = (self._start_ffmpeg(subprocess, *self._size, path), open(f"{path}.times.txt", "w"))
        with self._video_lock:
            self.path, self._video = path, video
        print(f"[{self.camera.name}] recording to {path}")

    def stop_recording(self):
        with self._video_lock:
            video, self._video = self._video, None
        if video is None:
            return
        ffmpeg, times = video
        times.close()
        try:
            ffmpeg.stdin.close()
        except BrokenPipeError:
            pass
        ffmpeg.wait(timeout=30.0)
        print(f"[{self.camera.name}] recording saved: {self.path}")

    def alive(self):
        """False once the grabbing thread stopped on an error (reopen the camera)."""
        return self._error is None and self._thread.is_alive()

    def _start_ffmpeg(self, subprocess, width, height, path):
        return subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
             "-framerate", str(getattr(self.camera, "fps", 15)), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE,
            start_new_session=True,  # a Ctrl-C at the terminal must not end the video (and the recorder) mid-run
        )  # fmt: skip

    def _run(self):
        try:
            while not self._stop:
                image = self.camera.get_bgr()
                depth = self.camera.get_depth() if self.depth else None
                t = time.time()
                with self._video_lock:
                    if self._video is not None:
                        ffmpeg, times = self._video
                        times.write(f"{t:.4f}\n")
                        ffmpeg.stdin.write(image.tobytes())
                if self.on_frame is not None:
                    self.on_frame(image, t)
                with self._new_frame:
                    self._frame = (self._frame[0] + 1, image, depth)
                    self._new_frame.notify_all()
        except Exception as error:  # noqa: BLE001 -- handed to the caller of get_bgr()
            with self._new_frame:
                self._error = error
                self._new_frame.notify_all()

    def get_bgr(self):
        with self._new_frame:
            seen = self._frame[0]
            arrived = self._new_frame.wait_for(
                lambda: self._frame[0] > seen or self._error is not None, self.FRAME_TIMEOUT_S
            )
            if self._error is not None:
                raise RuntimeError(f"{self.camera.name} recorder stopped: {self._error}") from self._error
            if not arrived:
                raise RuntimeError(f"no {self.camera.name} frame for {self.FRAME_TIMEOUT_S:.0f} s")
            _, image, self._depth_of_last = self._frame
            return image

    def get_depth(self):
        """Depth (m) of the frame returned by the last get_bgr()."""
        return self._depth_of_last

    def intrinsics_matrix(self):
        return self.camera.intrinsics_matrix()

    def close(self):
        self._stop = True
        self._thread.join(timeout=5.0)
        self.stop_recording()
        try:
            self.camera.camera.pipeline.stop()
        except Exception:  # noqa: BLE001  already gone (unplugged)
            pass


def open_wrist_camera(record_path=None, depth=True, on_frame=None):
    """The wrist camera, recorded to `record_path` and/or streamed to `on_frame` if given. Returns (camera, close)."""
    camera = WristCamera(depth=depth)
    if not record_path and on_frame is None:
        return camera, lambda: None
    recorded = RecordedCamera(camera, record_path or None, on_frame)
    return recorded, recorded.close


def capture(camera, ur_left, reader, tcp_to_camera, role, window_name):
    """Averages N_CAPTURE_FRAMES detections of `role` in the base frame. Returns (mean_pose, info) or (None, reason).
    For a hole capture, info also holds the same-image pose in the big tag's frame when the big tag was in view."""
    in_base, in_big, tcp_positions, seen_ids = [], [], [], set()
    for _ in range(N_CAPTURE_FRAMES):
        image_bgr = camera.get_bgr()
        tcp_pose = ur_left.get_tcp_pose()
        tcp_positions.append(tcp_pose[:3, 3])
        poses, result = reader.read(image_bgr)
        if result is not None:
            seen_ids.update(int(i) for i in result.ids.flatten())
        cv2.imshow(window_name, image_bgr)
        cv2.waitKey(1)
        if poses[role] is None:
            continue
        in_base.append(tcp_pose @ tcp_to_camera @ poses[role])
        if role == "small" and poses["big"] is not None:
            in_big.append(sheet_holes.relative_pose(poses["big"], poses["small"]))

    tcp_motion = float(np.linalg.norm(np.ptp(np.asarray(tcp_positions), axis=0)))
    if tcp_motion > MAX_TCP_MOTION_M:
        return None, f"the arm moved {tcp_motion * 1000:.1f} mm during the capture -- let go of it and retry"
    if len(in_base) < MIN_DETECTED_FRAMES:
        debug_path = Path(DEBUG_FRAME_PATH)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path), image_bgr)
        return None, (
            f"{role} tag seen in only {len(in_base)}/{N_CAPTURE_FRAMES} frames; tag ids detected: "
            f"{sorted(seen_ids) or 'none'} (the big tag must be the negative one, the small tag a normal one); "
            f"last frame saved to {debug_path}"
        )
    mean, position_std_mm, rotation_spread_deg = sheet_holes.average_poses(in_base)
    if position_std_mm > MAX_POSITION_STD_MM or rotation_spread_deg > MAX_ROTATION_SPREAD_DEG:
        return None, (
            f"{role} tag pose too noisy ({position_std_mm:.2f} mm, {rotation_spread_deg:.1f} deg) "
            f"-- move the camera closer / more head-on and retry"
        )
    camera_pose_in_base = ur_left.get_tcp_pose() @ tcp_to_camera
    camera_distance_m = float(np.linalg.norm((np.linalg.inv(camera_pose_in_base) @ mean)[:3, 3]))
    info = {
        "n_frames": len(in_base),
        "position_std_mm": position_std_mm,
        "rotation_spread_deg": rotation_spread_deg,
        "camera_distance_m": camera_distance_m,
        "camera_position_in_base": camera_pose_in_base[:3, 3].tolist(),
    }
    info["same_image"] = sheet_holes.average_poses(in_big)[0] if len(in_big) >= MIN_DETECTED_FRAMES else None
    return mean, info


def main():  # noqa: C901
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--big-size", type=float, default=BIG_MARKER_SIZE, help="big tag side length in metres")
    parser.add_argument("--small-size", type=float, default=SMALL_MARKER_SIZE)
    parser.add_argument("--big-id", type=int, default=BIG_MARKER_ID)
    parser.add_argument("--small-id", type=int, default=SMALL_MARKER_ID)
    parser.add_argument("--registry", default=REGISTRY_PATH)
    parser.add_argument("--camera-pose", default=str(CAMERA_POSE_PATH))
    parser.add_argument("--robot-ip", default=LEFT_ROBOT_IP)
    args = parser.parse_args()
    if args.big_size is None:
        parser.error("measure the outer edge of the big tag's white 6x6 square and pass --big-size (metres)")

    from airo_dataset_tools.data_parsers.pose import Pose
    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    with open(args.camera_pose) as f:
        tcp_to_camera = Pose.model_validate_json(f.read()).as_homogeneous_matrix()

    registry_path = Path(args.registry)
    if registry_path.exists():
        registry = sheet_holes.load_registry(registry_path)
        print(f"[registry] appending to {registry_path}: {len(registry['holes'])} holes already registered")
        if registry["big_marker"]["size_m"] != args.big_size or registry["small_marker"]["size_m"] != args.small_size:
            raise SystemExit("[registry] marker sizes differ from the existing file; use a new --registry path")
        if (registry["big_marker"]["id"], registry["small_marker"]["id"]) != (args.big_id, args.small_id):
            raise SystemExit("[registry] marker ids differ from the existing file; use a new --registry path")
    else:
        registry = sheet_holes.new_registry(
            args.big_id, args.big_size, args.small_id, args.small_size, args.camera_pose
        )

    camera = WristCamera()
    intrinsics = camera.intrinsics_matrix()
    reader = MarkerReader(intrinsics, args.big_size, args.small_size, args.big_id, args.small_id)
    ur_left = URrtde(ip_address=args.robot_ip)
    freedrive = False

    window_name = "register holes (g freedrive, b big tag, Enter hole, u undo, q quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    print(__doc__)

    def save():
        sheet_holes.update_sheet_poses(registry)
        sheet_holes.save_registry(registry, registry_path)

    try:
        while True:
            image_bgr = camera.get_bgr()
            camera_pose_in_base = ur_left.get_tcp_pose() @ tcp_to_camera
            poses, result = reader.read(image_bgr)
            vis = image_bgr.copy()

            if result is not None:
                from airo_camera_toolkit.calibration.fiducial_markers import visualize_aruco_detections

                vis = visualize_aruco_detections(vis, result)
            for role in ("big", "small"):
                if poses[role] is not None:
                    draw_axes(vis, poses[role], intrinsics, reader.sizes[role] * 0.75)
            if poses["small"] is not None:
                cv2.putText(
                    vis,
                    f"small tag at {np.linalg.norm(poses['small'][:3, 3]) * 100:.0f} cm",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            # registered holes and the stored big tag, projected from their base poses
            for hole in registry["holes"]:
                px = project(np.asarray(hole["pose_in_base"])[:3, 3], camera_pose_in_base, intrinsics)
                if px is not None:
                    cv2.circle(vis, px, 8, (0, 0, 255), 2)
                    label = f"{hole['index']}" + (f" {hole['plug']}" if hole["plug"] else "")
                    cv2.putText(vis, label, (px[0] + 10, px[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if registry["big_marker"]["pose_in_base"] is not None:
                big_in_camera = np.linalg.inv(camera_pose_in_base) @ np.asarray(registry["big_marker"]["pose_in_base"])
                if big_in_camera[2, 3] > 0:
                    draw_axes(vis, big_in_camera, intrinsics, args.big_size)
                if poses["big"] is not None:
                    put_big_tag_check(vis, registry["big_marker"], camera_pose_in_base, poses["big"], args.big_size)

            status = (
                f"big tag: {'captured' if registry['big_marker']['pose_in_base'] is not None else 'NOT captured'}"
                f" | holes: {len(registry['holes'])} | freedrive: {'ON' if freedrive else 'off'}"
                f" | ids big={reader.ids['big']} small={reader.ids['small']}"
            )
            cv2.putText(vis, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(window_name, vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            elif key == ord("g"):
                if freedrive:
                    ur_left.rtde_control.endTeachMode()
                else:
                    ur_left.rtde_control.teachMode()
                freedrive = not freedrive
                print(f"[freedrive] {'ON' if freedrive else 'off'}")
            elif key == ord("b"):
                pose, info = capture(camera, ur_left, reader, tcp_to_camera, "big", window_name)
                if pose is None:
                    print(f"[big] rejected: {info}")
                    continue
                if registry["big_marker"]["pose_in_base"] is not None:
                    old = np.asarray(registry["big_marker"]["pose_in_base"])
                    print(
                        f"[big] re-captured: moved {np.linalg.norm(pose[:3, 3] - old[:3, 3]) * 1000:.1f} mm, "
                        f"{sheet_holes.rotation_angle_deg(pose[:3, :3], old[:3, :3]):.2f} deg vs the stored pose"
                    )
                registry["big_marker"]["pose_in_base"] = pose.tolist()
                stats = (
                    "n_frames",
                    "position_std_mm",
                    "rotation_spread_deg",
                    "camera_distance_m",
                    "camera_position_in_base",
                )
                registry["big_marker"].update({k: info[k] for k in stats})
                save()
                print(
                    f"[big] captured at {np.round(pose[:3, 3], 4)} m (base), {info['n_frames']} frames, "
                    f"std {info['position_std_mm']:.2f} mm, spread {info['rotation_spread_deg']:.2f} deg, "
                    f"camera {info['camera_distance_m'] * 100:.0f} cm away"
                )
            elif key in ENTER_KEYS:
                pose, info = capture(camera, ur_left, reader, tcp_to_camera, "small", window_name)
                if pose is None:
                    print(f"[hole] rejected: {info}")
                    continue
                for hole in registry["holes"]:
                    distance = np.linalg.norm(np.asarray(hole["pose_in_base"])[:3, 3] - pose[:3, 3])
                    if distance < 0.01:
                        print(
                            f"[hole] warning: {distance * 1000:.1f} mm from hole {hole['index']} -- same hole twice? "
                            f"(press u to undo)"
                        )
                index = max((h["index"] for h in registry["holes"]), default=-1) + 1
                hole = sheet_holes.make_hole(
                    index,
                    pose,
                    info["n_frames"],
                    info["position_std_mm"],
                    info["rotation_spread_deg"],
                    info["same_image"],
                )
                hole["camera_distance_m"] = info["camera_distance_m"]
                registry["holes"].append(hole)
                save()
                msg = (
                    f"[hole {index}] at {np.round(pose[:3, 3], 4)} m (base), {info['n_frames']} frames, "
                    f"std {info['position_std_mm']:.2f} mm, spread {info['rotation_spread_deg']:.2f} deg, "
                    f"camera {info['camera_distance_m'] * 100:.0f} cm away"
                )
                if registry["big_marker"]["pose_in_base"] is not None:
                    big = np.asarray(registry["big_marker"]["pose_in_base"])
                    in_sheet = np.asarray(hole["pose_in_sheet"])
                    msg += (
                        f"\n           in sheet frame {np.round(in_sheet[:3, 3], 4)} m, normal "
                        f"{sheet_holes.normal_angle_deg(big, pose):.1f} deg from the big tag's"
                    )
                    if info["same_image"] is not None:
                        gap = np.linalg.norm(info["same_image"][:3, 3] - in_sheet[:3, 3]) * 1000
                        msg += f"\n           same-image cross-check differs by {gap:.1f} mm"
                print(msg)
            elif key == ord("u"):
                if registry["holes"]:
                    removed = registry["holes"].pop()
                    save()
                    print(f"[undo] removed hole {removed['index']}")
    finally:
        if freedrive:
            ur_left.rtde_control.endTeachMode()
        cv2.destroyAllWindows()
        print(f"[registry] {len(registry['holes'])} holes in {registry_path}")


if __name__ == "__main__":
    main()
