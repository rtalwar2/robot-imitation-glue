"""
Collect teleoperated plug insertion demonstrations with ur_left (Meta Quest VR or an Android phone, TELEOP / --teleop).

Only an operator at the station runs this (it moves the robot and the gripper, opens the wrist and scene cameras
and the headset). Start ~/SensorCommDDS/run_sensors.sh first (the microphone spectrogram):

    python -m robot_imitation_glue.ur5station.plugs.collect_plug_demos                       # PLUG_TYPE, DATASET_DIR
    python -m robot_imitation_glue.ur5station.plugs.collect_plug_demos --dataset datasets/plugs_test

Each cycle:
1. Enter starts the cycle; the robot picks a PLUG_TYPE plug off the plate (the plan window shows for a moment, q
   aborts), lubricates it only if LUBRICATE / --lubricate (by default the plugs are lubricated beforehand), finds the
   sheet and hovers above the plug's hole (pick_lube_hover.run_to_hover) without
   further prompts. It still asks if the hold is not confirmed, the big tag is not found (manual window) or the hover
   is unreachable. CONFIRM_EACH_PHASE / --confirm-each-phase: Enter before every phase instead.
2. Takeover: you teleoperate from the hover pose. The arm and gripper start exactly where they are (holding the
   plug); nothing moves until you hold the clutch.
   --teleop vr (Meta Quest):
     right controller: GRIP = move (clutch), + TRIGGER = precision mode, B = open gripper, A = close gripper
     left controller:  X = start recording / stop and save the episode
                       Y = cancel the episode being recorded; when not recording: end the takeover without an episode
   --teleop phone (Android, airo-teleop web UI over the USB tether: https://<laptop IP on the tether>:4443, accept
   the certificate warning, enter AR, then touch MOVE once to calibrate; the phone top points along
   PHONE_FORWARD_AXIS):
     hold MOVE = move (clutch), "precision" toggle = precision mode, hold A = close / B = open gripper
     START = start recording, STOP = save the episode, CANCEL = cancel it; q (keyboard) ends the takeover
     keyboard (with the wrist camera window focused): Enter = X, d = cancel, q = end the takeover
   After a saved episode (or Y / q when not recording) the takeover ends.
3. Enter: the arm lifts LIFT_AFTER_M straight up (release the plug first, B). Then reset the sheet (take the plug
   out): the next cycle's Enter starts it, q stops.

Recorded per step (FREQUENCY Hz), as a LeRobot dataset (appended to if DATASET_DIR exists):
  wrist_image  wrist RealSense RGB, resized to WRIST_IMAGE_SIZE (aspect kept)
  scene_image  the instrumentation RealSense (SCENE_CAMERA_SERIAL) RGB, resized to SCENE_IMAGE_SIZE
  scene_depth  only with --scene-depth: its depth map aligned to scene_image, (height, width) float32 metres,
               0 = no depth (stored as lerobot's 12-bit depth video; lerobot decodes it in millimetres). Off by
               default: under the sheet the camera is ~17 cm from shiny aluminium, closer than the D435's minimum
               range, and only ~6% of the pixels had a depth (2026-11-06).
               The scene camera runs in its own process (hardware/ipc_camera.py); each step takes its latest frame
               (--no-scene-camera to collect without it)
  state        [x, y, z, euler xyz, gripper width] (as UR5eStation)
  robot_pose, gripper_state, joints
  wrench       the UR's internal TCP force/torque (N, Nm), raw; wrench_bias the reading captured at the home pose
               (holding the plug, after zeroFtSensor) this episode; wrench_corrected = wrench - wrench_bias, the
               drift-corrected value to train on (e.g. prepare_dataset --state-extras wrench_corrected hole_in_tcp)
  hole         the target hole [x, y, z, normal x, y, z] in the robot base frame (from the big tag, localised just
               before the takeover; constant within an episode), hole_in_tcp the same in the TCP frame of each step
  spectogram_values  the microphone's Kaldi spectrogram (SensorCommDDS), (time, 128 mel, 3) as (fbank + 20) / 60 --
               exactly the bottle experiment's format (an image / video key); spectrogram_age_s how old it is
  tof_distance_mm, tof_target_status, tof_nb_target  the plug puck's three 8x8 ToF frames (sensors 0x46, 0x4c,
               0x7c, 192 values each, raw: the range calibration is applied downstream); tof_age_s per sensor.
               Off by default (RECORD_TOF; --tof); --no-spectrogram to collect without run_sensors.sh
  target_pose  the absolute target sent to the robot [xyz, rot x-axis, rot y-axis], target_gripper its gripper width,
               as collect_data records them: lerobot_dataset/prepare_dataset.py turns a dataset into other action
               spaces (UMI-style relative, delta, joints) and drops the idle steps (clutch released)
  action       10-dim absolute [xyz, rotation x-axis, rotation y-axis, gripper width] in the base frame
               (preprocessing.abs_se3_to_policy_action_converter, the UR5 raw collection format)
Targets go through UR5eStation's safety checks (z < 0, reach, gripper pointing up, MAX_TRANSLATION clip); a refused
target is not executed and not recorded.
"""

import argparse
import functools
import json
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import pick_lube_hover, register_holes
from robot_imitation_glue.ur5station.ur5_robot_env import UR5eStation

PLUG_TYPE = "big_round_black"
LUBRICATE = True  # the plugs are dipped in the soapy solution beforehand; --lubricate adds the dip after the pick
DATASET_DIR = f"datasets/plugs_{PLUG_TYPE}_{date.today().isoformat()}_sensors_light"  # with the SensorCommDDS streams
LOG_DIR = "outputs/plugs/demos"
FREQUENCY = 10  # Hz, control and recording
WRIST_IMAGE_SIZE = (320, 180)  # (width, height): the 1280x720 wrist frame, aspect kept
# the instrumentation RealSense (the wrist one is register_holes.WRIST_CAMERA_SERIAL)
RECORD_SCENE_CAMERA = True
RECORD_SCENE_DEPTH = False
SCENE_CAMERA_SERIAL = "231122072220"
SCENE_CAMERA_FPS = 30
SCENE_IMAGE_SIZE = (320, 180)  # (width, height): the 1280x720 frame, aspect kept; also the depth map's size
SCENE_RGB_TOPIC, SCENE_RESOLUTION_TOPIC = "plugs_scene_rgbd", "plugs_scene_resolution"
LIFT_AFTER_M = 0.10
LIFT_SPEED = 0.02  # m/s
# False: one Enter per cycle starts pick -> lubricant -> find sheet -> hover (an unconfirmed hold, a tag that is not
# found and an unreachable hover still ask); True / --confirm-each-phase: Enter before every phase, as pick_lube_hover
CONFIRM_EACH_PHASE = False

# VR settings (airo-teleop Vr4PositionManipulator_ParallelGripper), as tuned in vr4ur_schunk_example.py
VR_HAND = "right"
OPERATOR_FORWARD_AXIS = "+y"  # robot base axis the headset faces after recentering
TRANSLATION_SCALE = 1.0
ROTATION_SCALE = 1.0
PRECISION_SCALE = 0.25  # trigger held: motion scaled by this too
HEADSET_IP = None  # None = USB

# teleop device: "vr" (Meta Quest, settings above) or "phone" (Android web UI of airo-teleop, settings below)
TELEOP = "phone"
PHONE_FORWARD_AXIS = "+y"  # robot base axis the top of the phone points to at the start (as OPERATOR_FORWARD_AXIS)
PHONE_TRANSLATION_SCALE = 0.5  # airo-teleop's default for the phone
PHONE_ROTATION_SCALE = 1.0
PHONE_PRECISION_SCALE = 0.25  # "precision" toggle on: motion scaled by this too

# left-controller buttons in VrTeleopDevice's raw state
X_INDEX, Y_INDEX, ENABLED_INDEX = 22, 23, 26
GRIPPER_COMMAND_TOL_M = 0.0005
# the Schunk EGK sometimes stops short when a close is re-targeted while the fingers move (a policy re-targets every
# step): eval 2026-11-10 stopped at 11.8 / 5.2 mm for 1.0 / 0.8 mm commanded, with nothing between the fingers, and
# since the target did not change it was never sent again (in teleop: "open slightly, then close"). An EMPTY close
# that stalls short is re-sent, alternating with a small opening nudge; never while the plug can be in the gripper.
STALL_EMPTY_TARGET_M = 0.015  # only targets below this (the plug grip is ~24 mm)
STALL_EMPTY_WIDTH_M = 0.020  # and only while the fingers are already narrower than this: nothing is held
STALL_TOL_M = 0.001  # "short of the target" / "not moving"
STALL_RETRY_S = 0.5  # stalled this long before each retry
STALL_NUDGE_M = 0.003  # the opening nudge
STALL_MAX_RETRIES = 6
# SensorCommDDS (run_sensors.sh): record the microphone spectrogram and the plug puck's ToF sensors
RECORD_SPECTROGRAM = True
RECORD_TOF = False  # the plug puck's ToF topic is not used in these demos
SENSOR_STARTUP_TIMEOUT_S = 15.0  # wait this long for each stream's first data at start
SENSOR_STALE_S = 1.0  # warn when a stream's latest data is older than this during a takeover
FT_BIAS_SAMPLES = 20
FT_BIAS_SETTLE_S = 0.5  # gripper targets closer than this to the last command are not sent
ENTER_KEYS = register_holes.ENTER_KEYS


def create_scene_camera(depth=False):
    """The instrumentation RealSense, with aligned depth if `depth` (exposure: register_holes.configure_exposure);
    runs in the ipc publisher's process (a module-level function, bound with functools.partial, so it can be
    handed to that process)."""
    from airo_camera_toolkit.cameras.realsense.realsense import Realsense

    camera = Realsense(
        resolution=Realsense.RESOLUTION_720,
        fps=SCENE_CAMERA_FPS,
        enable_depth=depth,
        enable_pointcloud=False,
        serial_number=SCENE_CAMERA_SERIAL,
    )
    register_holes.configure_exposure(camera, name="scene camera")
    return camera


def start_scene_camera(depth=False):
    """(publisher process, subscriber) of the scene camera, RGB-D if `depth` else RGB only; the subscriber waits
    for the first frame."""
    from robot_imitation_glue.hardware import ipc_camera

    publisher_class, subscriber_class = (
        (ipc_camera.RGBDCameraPublisher, ipc_camera.RGBDCameraSubscriber)
        if depth
        else (ipc_camera.RGBCameraPublisher, ipc_camera.RGBCameraSubscriber)
    )
    create = functools.partial(create_scene_camera, depth)
    publisher = publisher_class(create, SCENE_RGB_TOPIC, SCENE_RESOLUTION_TOPIC, 100)
    publisher.start()
    subscriber = subscriber_class(SCENE_RESOLUTION_TOPIC, SCENE_RGB_TOPIC)
    while getattr(subscriber, "_depth" if depth else "_rgb", None) is None:
        subscriber.grab_images()
        time.sleep(0.05)
    return publisher, subscriber


def scene_observation(scene_camera, depth=False):
    """scene_image (RGB), and scene_depth (metres) if `depth`, at SCENE_IMAGE_SIZE from a camera / ipc subscriber."""
    scene_camera.grab_images()
    rgb = cv2.resize(scene_camera.retrieve_rgb_image_as_int(), SCENE_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    if not depth:
        return {"scene_image": rgb}
    # nearest: averaging would blend foreground and background depths, and invalid (0) pixels into valid ones
    depth = cv2.resize(
        np.asarray(scene_camera.retrieve_depth_map(), np.float32), SCENE_IMAGE_SIZE, interpolation=cv2.INTER_NEAREST
    )
    return {"scene_image": rgb, "scene_depth": depth}


class PlugStation(UR5eStation):
    """UR5eStation's action path (safety checks, servoing) on the arm, gripper and wrist camera this script already
    holds. Deliberately skips UR5eStation.__init__: no move to HOME_JOINTS, no ipc cameras, no second gripper
    connection. Observations: the wrist camera, the scene camera if given, the SensorCommDDS streams if given."""

    def __init__(self, robot, gripper, camera, spectrogram=None, tof=None, scene_camera=None, scene_depth=False):
        self.robot = robot
        self.gripper = gripper
        self.camera = camera
        self.scene_camera = scene_camera  # ipc subscriber, None = not recorded
        self.scene_depth = scene_depth  # also record its depth map (needs an RGB-D subscriber)
        # SensorCommDDS readers (hardware/sensor_comm_dds.py), None = not recorded
        self.spectrogram = spectrogram
        self.tof = tof
        self.wrench_bias = np.zeros(6, dtype=np.float32)
        self.wrench_bias_captured = False

    def capture_wrench_bias(self, n_samples=FT_BIAS_SAMPLES, settle_seconds=FT_BIAS_SETTLE_S):
        """Zero the internal F/T sensor and record its residual reading as this episode's `wrench_bias`.

        The internal sensor drifts thermally over tens of minutes; uncorrected, episodes recorded close together
        share an offset the policy can latch onto (the bottle experiment's lesson). Call it at a FIXED joint
        configuration with nothing in contact: the reading includes the payload's (gripper + plug) gravity, so a
        baseline at a varying pose would add a varying offset instead of removing one. pick_lube_hover calls it
        at LEFT_HOME_JOINTS, holding the plug, before the tag search."""
        time.sleep(settle_seconds)  # the arm still rings after the move
        self.robot.rtde_control.zeroFtSensor()
        time.sleep(0.2)
        samples = []
        for _ in range(n_samples):
            samples.append(np.asarray(self.robot.rtde_receive.getActualTCPForce(), dtype=np.float32))
            time.sleep(0.01)
        samples = np.stack(samples)
        self.wrench_bias = samples.mean(axis=0).astype(np.float32)
        self.wrench_bias_captured = True
        print(f"[ft] bias at home: {np.round(self.wrench_bias, 2).tolist()} (peak-to-peak "
              f"{np.round(np.ptp(samples, axis=0), 2).tolist()})")  # fmt: skip
        return self.wrench_bias

    def get_observations(self):
        bgr = self.camera.get_bgr()
        wrist_original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        wrist = cv2.resize(wrist_original, WRIST_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        robot_pose = self.get_robot_pose_euler().astype(np.float32)
        gripper_state = self.get_gripper_opening().astype(np.float32)
        wrench = np.asarray(self.robot.rtde_receive.getActualTCPForce(), dtype=np.float32)
        scene = scene_observation(self.scene_camera, self.scene_depth) if self.scene_camera is not None else {}
        return {
            "wrist_image": wrist,
            **scene,
            "state": np.concatenate((robot_pose, gripper_state)),
            "robot_pose": robot_pose,
            "gripper_state": gripper_state,
            "joints": self.robot.get_joint_configuration().astype(np.float32),
            "wrench": wrench,
            "wrench_bias": self.wrench_bias.copy(),
            "wrench_corrected": wrench - self.wrench_bias,
            **self.sensor_observations(),
        }

    def sensor_observations(self):
        """The latest SensorCommDDS data: spectrogram (as stored in the bottle experiment) and the ToF puck."""
        from robot_imitation_glue.hardware.sensor_comm_dds import spectrogram_to_stored, tof_observation

        out = {}
        if self.spectrogram is not None:
            self.spectrogram.poll()
            out["spectogram_values"] = spectrogram_to_stored(self.spectrogram.fbank)
            out["spectrogram_age_s"] = np.array([min(self.spectrogram.age_s(), 1e3)], dtype=np.float32)
        if self.tof is not None:
            self.tof.poll()
            out.update(tof_observation(self.tof.frames, self.tof.ages_s()))
        return out

    def servo_gripper(self, width):
        """Only command the gripper when its target changes: re-sending MOVE_POS to the width it is already at
        every cycle would end the force-limited grip on the compliant plug (it then just holds position)."""
        last = getattr(self, "_last_gripper_command", None)
        if last is not None and abs(width - last) < GRIPPER_COMMAND_TOL_M:
            self._retry_stalled_close(last)
            return
        self._last_gripper_command = width
        self._stall_retries, self._stall_width, self._stall_since = 0, None, None
        super().servo_gripper(width)

    def _retry_stalled_close(self, target, now=None):
        """Re-send an empty close that stalled short of `target` (see STALL_*), alternating with an opening nudge."""
        if target > STALL_EMPTY_TARGET_M or getattr(self, "_stall_retries", 0) >= STALL_MAX_RETRIES:
            return
        now = time.monotonic() if now is None else now
        width = float(np.asarray(self.gripper.get_current_width()).ravel()[0])
        if width - target <= STALL_TOL_M or width > STALL_EMPTY_WIDTH_M:
            self._stall_width = None  # arrived, or something may be between the fingers
            return
        if self._stall_width is None or abs(width - self._stall_width) > STALL_TOL_M:
            self._stall_width, self._stall_since = width, now  # still moving: (re)start the stall clock
            return
        if now - self._stall_since < STALL_RETRY_S:
            return
        self._stall_retries += 1
        nudge = self._stall_retries % 2 == 0  # 1st retry: re-send the close; 2nd: open a little; 3rd: close; ...
        command = min(width + STALL_NUDGE_M, STALL_EMPTY_WIDTH_M) if nudge else target
        print(f"[gripper] stalled at {width * 1000:.1f} mm for a {target * 1000:.1f} mm close: "
              f"{'opening to' if nudge else 're-sending'} {command * 1000:.1f} mm "
              f"(retry {self._stall_retries}/{STALL_MAX_RETRIES})")  # fmt: skip
        self._stall_width, self._stall_since = None, now
        super().servo_gripper(command)

    def close(self):
        pass  # the robot, gripper and camera belong to the caller


def hole_observation(hole_pose, tcp_pose):
    """The target hole as [x, y, z, normal x, y, z]: `hole` in the robot base frame, `hole_in_tcp` in the TCP frame.

    The hole frame's z axis is the sheet normal at the hole (sheet_holes: the plug goes in along -normal)."""
    hole_pose, tcp_pose = np.asarray(hole_pose, float), np.asarray(tcp_pose, float)
    in_tcp = np.linalg.inv(tcp_pose) @ hole_pose
    return {
        "hole": np.concatenate([hole_pose[:3, 3], hole_pose[:3, 2]]).astype(np.float32),
        "hole_in_tcp": np.concatenate([in_tcp[:3, 3], in_tcp[:3, 2]]).astype(np.float32),
    }


_rerun = None  # the rerun module once start_rerun() ran; logging is a no-op otherwise (tests, no viewer)


def rerun_blueprint(scene=True, scene_depth=False, spectrogram=True, tof=False):
    """The viewer layout: every stream log_step writes gets its own view (rerun's automatic layout shows only
    the entities that exist when it first lays out, and stacks the rest in tabs)."""
    import rerun.blueprint as rrb

    images = [rrb.Spatial2DView(origin="wrist_image", name="wrist camera")]
    if scene:
        images.append(rrb.Spatial2DView(origin="scene_image", name="scene camera"))
    if scene_depth:
        images.append(rrb.Spatial2DView(origin="scene_depth", name="scene depth"))
    sensors = []
    if spectrogram:
        sensors.append(rrb.Spatial2DView(origin="spectrogram", name="spectrogram"))
    if tof:
        sensors += [rrb.Spatial2DView(origin=f"tof/sensor{i}_mm", name=f"ToF {i} (mm)") for i in range(3)]
    left = [rrb.Horizontal(*images)] + ([rrb.Horizontal(*sensors)] if sensors else [])
    plots = rrb.Vertical(
        rrb.TimeSeriesView(origin="force_N", name="force (N)"),
        rrb.TimeSeriesView(origin="torque_Nm", name="torque (Nm)"),
        rrb.TimeSeriesView(origin="hole_in_tcp_cm", name="hole in TCP frame (cm)"),
        rrb.TimeSeriesView(origin="gripper_mm", name="gripper (mm)"),
        rrb.TimeSeriesView(origin="recording", name="recording"),
        row_shares=[3, 3, 3, 2, 1],
    )
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(*left, rrb.TextLogView(origin="status", name="status"), row_shares=[4] * len(left) + [1]),
            plots,
            column_shares=[3, 2],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )


def start_rerun(memory_limit="4GB", **streams):
    """Open a rerun viewer for the live overview (as the bottle collection); collection works without it.
    `streams` (scene, scene_depth, spectrogram, tof) pick the views of rerun_blueprint."""
    global _rerun
    try:
        import rerun as rr

        rr.init("robot_imitation_glue_plugs")
        rr.spawn(memory_limit=memory_limit)
        rr.send_blueprint(rerun_blueprint(**streams))
        _rerun = rr
    except Exception as error:  # noqa: BLE001 -- the viewer is optional
        print(f"[rerun] no viewer: {error}")


def log_status(text):
    print(f"[status] {text}")
    if _rerun is not None:
        _rerun.log("status", _rerun.TextLog(text))


def log_step(observation, recording, n_episodes, label, gripper_target=None):
    """One takeover step in rerun: wrist feed with a recording banner, and the signals that go into the dataset."""
    if _rerun is None:
        return
    rr = _rerun
    vis = np.ascontiguousarray(observation["wrist_image"].copy())
    banner, color = ("RECORDING", (255, 0, 0)) if recording else ("not recording", (200, 200, 200))
    cv2.putText(vis, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.putText(vis, f"episodes: {n_episodes}  {label}", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    rr.log("wrist_image", rr.Image(vis, rr.ColorModel.RGB))
    if "scene_image" in observation:
        rr.log("scene_image", rr.Image(np.ascontiguousarray(observation["scene_image"]), rr.ColorModel.RGB))
    if "scene_depth" in observation:
        rr.log("scene_depth", rr.DepthImage(np.ascontiguousarray(observation["scene_depth"]), meter=1.0))
    wrench = observation["wrench_corrected"]
    for i, axis in enumerate("xyz"):
        rr.log(f"force_N/{axis}", rr.Scalars(float(wrench[i])))
        rr.log(f"torque_Nm/{axis}", rr.Scalars(float(wrench[3 + i])))
        if "hole_in_tcp" in observation:
            rr.log(f"hole_in_tcp_cm/{axis}", rr.Scalars(float(observation["hole_in_tcp"][i]) * 100))
    rr.log("gripper_mm/measured", rr.Scalars(float(observation["gripper_state"][0]) * 1000))
    if gripper_target is not None:
        rr.log("gripper_mm/target", rr.Scalars(float(np.asarray(gripper_target).ravel()[0]) * 1000))
    rr.log("recording", rr.Scalars(float(recording)))
    if "spectogram_values" in observation:
        rr.log("spectrogram", rr.Image(np.ascontiguousarray(observation["spectogram_values"][:, :, 0].T[::-1])))
    if "tof_distance_mm" in observation:
        for i, grid in enumerate(observation["tof_distance_mm"].reshape(-1, 8, 8)):
            rr.log(f"tof/sensor{i}_mm", rr.Image(np.ascontiguousarray(np.nan_to_num(grid).astype(np.float32))))


def start_sensors(record_spectrogram, record_tof):
    """The SensorCommDDS readers, after their first data (raises if run_sensors.sh is not publishing)."""
    from robot_imitation_glue.hardware import sensor_comm_dds as dds

    spectrogram = tof = None
    if record_spectrogram:
        spectrogram = dds.SpectrogramSubscriber()
        dds.wait_for_first(spectrogram, lambda: spectrogram.fbank is not None, SENSOR_STARTUP_TIMEOUT_S, "spectrogram")
        print(f"[sensors] spectrogram {spectrogram.fbank.shape} (time x mel)")
    if record_tof:
        tof = dds.TofPuckSubscriber()
        dds.wait_for_first(tof, tof.complete, SENSOR_STARTUP_TIMEOUT_S, "frames of all three ToF sensors")
        print(f"[sensors] ToF puck: sensors {[hex(a) for a in sorted(tof.frames)]}")
    return spectrogram, tof


def stale_sensors(observation):
    """Names of the SensorCommDDS streams whose latest data is older than SENSOR_STALE_S."""
    stale = []
    if "spectrogram_age_s" in observation and observation["spectrogram_age_s"][0] > SENSOR_STALE_S:
        stale.append("spectrogram")
    if "tof_age_s" in observation and np.any(observation["tof_age_s"] > SENSOR_STALE_S):
        stale.append("ToF")
    return stale


def left_buttons(raw_state):
    """(X, Y) pressed, only while the headset stream is fresh and valid."""
    if raw_state[ENABLED_INDEX] < 0.5:
        return False, False
    return bool(raw_state[X_INDEX] > 0.5), bool(raw_state[Y_INDEX] > 0.5)


# the record controls of each teleop device, for the status messages
CONTROLS = {
    "vr": {"move": "hold GRIP to move", "start": "X", "stop": "X", "cancel": "Y", "end": "Y"},
    "phone": {"move": "hold MOVE to move", "start": "START", "stop": "STOP", "cancel": "CANCEL", "end": "q"},
}


def teleop_kind(device):
    """The device type: "phone" (the airo-teleop phone keeps its buttons in a `last_raw_inputs` dict) or "vr" (the
    Quest's buttons are in its raw state vector). Every airo-teleop device has get_raw_state(); the phone's is its
    7-dim pose, without buttons."""
    return "phone" if hasattr(device, "last_raw_inputs") else "vr"


def record_buttons(device):
    """(start, stop, cancel) held on the teleop device. VR: X is start and stop, Y cancel (left_buttons). Phone: the
    web UI's START / STOP / CANCEL buttons."""
    if teleop_kind(device) == "vr":
        x, y = left_buttons(device.get_raw_state())
        return x, x, y
    raw_inputs = getattr(device, "last_raw_inputs", None) or {}
    return tuple(bool(raw_inputs.get(name)) for name in ("startRecording", "stopRecording", "cancelRecording"))


def show(window, observation, recording, n_episodes, status):
    vis = cv2.cvtColor(observation["wrist_image"], cv2.COLOR_RGB2BGR)
    if "scene_image" in observation:
        scene = cv2.cvtColor(observation["scene_image"], cv2.COLOR_RGB2BGR)
        scene = cv2.resize(scene, (int(scene.shape[1] * vis.shape[0] / scene.shape[0]), vis.shape[0]))
        vis = np.hstack((vis, scene))
    vis = cv2.resize(vis, (vis.shape[1] * 2, vis.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    color = (0, 0, 255) if recording else (255, 255, 255)
    cv2.putText(vis, ("REC  " if recording else "") + status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(vis, f"episodes: {n_episodes}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow(window, vis)
    return cv2.waitKey(1) & 0xFF


def takeover(env, agent, recorder, hole_pose, frequency=FREQUENCY):  # noqa: C901
    """Teleop (VR or phone) from the current pose until an episode is saved or the operator ends it.

    `hole_pose`: the target hole (4x4, base frame, z = sheet normal), recorded with every step (hole_observation).

    Returns "saved" or "ended" (no episode). Mirrors collect_data's EEF loop: targets via airo_teleop_se3_action_to_pose,
    env.act, and a step is only recorded if env.act executed it."""
    from robot_imitation_glue.agents.airo_teleop_agent import airo_teleop_se3_action_to_pose
    from robot_imitation_glue.collect_data import target_observation
    from robot_imitation_glue.preprocessing import abs_se3_to_policy_action_converter, euler_state_to_se3

    agent.reset()  # forget the previous clutch stroke and gripper target: hold the current pose and width
    # the gripper already holds the plug at this width (force-limited grip): do not re-send it as a position target
    env._last_gripper_command = float(np.asarray(env.get_gripper_opening()).ravel()[0])
    device = agent.teleop_device
    c = CONTROLS[teleop_kind(device)]
    window = "takeover (Enter: record start/stop, d: cancel, q: end)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    control_period = 1.0 / frequency
    target_pose, target_gripper = env.get_robot_pose_se3(), env.get_gripper_opening()
    recording, n_steps, previous_buttons, warned_stale = False, 0, (True, True, True), False
    status = f"{c['move']}; {c['start']} starts recording"
    print(f"\n[takeover] {status}")
    try:
        while True:
            cycle_end = time.time() + control_period
            observation = env.get_observations()
            action = agent.get_action(observation)
            buttons = record_buttons(device)
            start_pressed, stop_pressed, cancel_pressed = (
                b and not before for b, before in zip(buttons, previous_buttons)
            )
            previous_buttons = buttons  # starts as pressed: a button held when the takeover starts does not count
            key = show(window, observation, recording, recorder.n_recorded_episodes, status)
            stale = stale_sensors(observation)
            if stale and not warned_stale:
                log_status(f"WARNING: {', '.join(stale)} data older than {SENSOR_STALE_S:.0f} s (run_sensors.sh?)")
            warned_stale = bool(stale)
            if _rerun is not None:
                view = {**observation, **hole_observation(hole_pose, euler_state_to_se3(observation["robot_pose"]))}
                log_step(view, recording, recorder.n_recorded_episodes, status, gripper_target=action[-1])

            if (start_pressed and not recording) or (stop_pressed and recording) or key in ENTER_KEYS:
                if not recording:
                    recorder.start_episode()
                    recording, n_steps, status = True, 0, f"recording: {c['stop']} saves, {c['cancel']} cancels"
                    log_status(f"episode {recorder.n_recorded_episodes}: recording")
                elif n_steps == 0:
                    recorder.delete_episode()  # nothing recorded yet: an empty episode cannot be saved
                    recording, status = False, f"empty episode dropped; {c['start']} records again, {c['end']} ends"
                else:
                    recording = False
                    recorder.save_episode()
                    log_status(f"episode saved: {n_steps} steps, {recorder.n_recorded_episodes} this session")
                    print(f"[takeover] episode saved: {n_steps} steps ({recorder.n_recorded_episodes} this session)")
                    return "saved"
                print(f"[takeover] {status}")
            elif cancel_pressed or key == ord("d") or key == ord("q"):
                if recording:
                    recorder.delete_episode()
                    recording, status = False, f"episode cancelled; {c['start']} records again, {c['end']} ends"
                    print(f"[takeover] {status}")
                    if key == ord("q"):
                        return "ended"
                else:
                    return "ended"

            new_pose, new_gripper = airo_teleop_se3_action_to_pose(target_pose, target_gripper, action)
            executed = env.act(
                robot_pose_se3=new_pose, gripper_pose=new_gripper, timestamp=time.time() + control_period
            )
            if executed is False:
                # refused by the safety checks: not executed, not recorded; continue from the measured pose
                target_pose, target_gripper = env.get_robot_pose_se3(), env.get_gripper_opening()
            else:
                previous_pose, previous_gripper = target_pose, target_gripper
                target_pose, target_gripper = new_pose, new_gripper
                if recording:
                    # (the previous target, as collect_data: only relative converters use it)
                    policy_action = abs_se3_to_policy_action_converter(
                        previous_pose, previous_gripper, new_pose, float(new_gripper)
                    )
                    # the absolute target next to the action, as collect_data (lerobot_dataset/prepare_dataset.py)
                    targets = target_observation(new_gripper, target_pose=new_pose)
                    # the hole relative to the TCP pose of this observation (its `robot_pose`)
                    hole = hole_observation(hole_pose, euler_state_to_se3(observation["robot_pose"]))
                    recorder.record_step({**observation, **targets, **hole}, policy_action)
                    n_steps += 1
            time.sleep(max(0.0, cycle_end - time.time()))
    finally:
        env.robot.rtde_control.servoStop()
        cv2.destroyWindow(window)
        if recording:  # left by an exception: drop the half episode
            recorder.delete_episode()


def make_teleop_agent(env, teleop):
    """The VR (Meta Quest) or phone (Android web UI) agent for the arm and gripper of `env`; both return
    [absolute pose (9), gripper width]."""
    from robot_imitation_glue.agents.airo_teleop_agent import make_phone_agent, make_vr_agent

    if teleop == "vr":
        return make_vr_agent(
            env, hand=VR_HAND, operator_forward_axis=OPERATOR_FORWARD_AXIS, translation_scale=TRANSLATION_SCALE,
            rotation_scale=ROTATION_SCALE, precision_scale=PRECISION_SCALE, ip_address=HEADSET_IP,
        )  # fmt: skip
    from airo_teleop_phone.config_phone import PhoneConfig, PhoneOS

    from robot_imitation_glue.ur5station.plugs import gripper as gripper_module

    print(
        "[phone] open https://<this laptop's IP on the USB tether>:4443 on the phone (accept the certificate "
        "warning), start AR, then touch MOVE once: that calibrates the phone. The top of the phone points along "
        f"the robot's {PHONE_FORWARD_AXIS} axis."
    )
    return make_phone_agent(
        env, PhoneConfig(phone_os=PhoneOS.ANDROID), phone_forward_axis=PHONE_FORWARD_AXIS,
        gripper_speed=gripper_module.GRIPPER_SPEED, translation_scale=PHONE_TRANSLATION_SCALE,
        rotation_scale=PHONE_ROTATION_SCALE, precision_scale=PHONE_PRECISION_SCALE,
    )  # fmt: skip


def lift(ur_left, height=LIFT_AFTER_M):
    pose = ur_left.get_tcp_pose()
    pose[2, 3] += height
    if not ur_left.is_tcp_pose_reachable(pose):
        print("[lift] the lift target is not reachable; move the arm up by hand (freedrive) before the next cycle")
        return
    ur_left.move_linear_to_tcp_pose(pose, linear_speed=LIFT_SPEED).wait()


def main():  # noqa: C901
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pick_lube_hover.add_arguments(parser, plug_type=PLUG_TYPE, target_hole=None, lubricate=LUBRICATE)
    parser.add_argument("--dataset", default=DATASET_DIR, help="LeRobot dataset dir (appended to if it exists)")
    parser.add_argument("--frequency", type=float, default=FREQUENCY)
    parser.add_argument("--teleop", choices=("vr", "phone"), default=TELEOP)
    parser.add_argument("--spectrogram", action=argparse.BooleanOptionalAction, default=RECORD_SPECTROGRAM)
    parser.add_argument("--tof", action=argparse.BooleanOptionalAction, default=RECORD_TOF)
    parser.add_argument("--scene-camera", action=argparse.BooleanOptionalAction, default=RECORD_SCENE_CAMERA)
    parser.add_argument("--scene-depth", action=argparse.BooleanOptionalAction, default=RECORD_SCENE_DEPTH)
    parser.add_argument(
        "--confirm-each-phase", action="store_true", default=CONFIRM_EACH_PHASE,
        help="ask before every phase (pick, lubricant, tag search, hover) instead of once per cycle",
    )  # fmt: skip
    args = parser.parse_args()
    setup = pick_lube_hover.load_setup(args)
    hole = setup["hole"]
    print(f"plug demos: {args.type} -> hole {hole['index']}, dataset {args.dataset}")

    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    from robot_imitation_glue.collect_data import example_recording_observation
    from robot_imitation_glue.dataset_recorder import LeRobotDatasetRecorder
    from robot_imitation_glue.ur5station.plugs import gripper as gripper_module

    start_rerun(
        scene=args.scene_camera, scene_depth=args.scene_camera and args.scene_depth, spectrogram=args.spectrogram,
        tof=args.tof,
    )  # fmt: skip
    ur_left = URrtde(ip_address=args.robot_ip)
    camera, close_camera = register_holes.open_wrist_camera(args.record_wrist_video)
    scene_publisher = scene_camera = None
    if args.scene_camera:
        scene_publisher, scene_camera = start_scene_camera(args.scene_depth)
    gripper = gripper_module.make_gripper()
    spectrogram, tof = start_sensors(args.spectrogram, args.tof)
    env = PlugStation(
        ur_left, gripper, camera, spectrogram=spectrogram, tof=tof, scene_camera=scene_camera,
        scene_depth=args.scene_camera and args.scene_depth,
    )  # fmt: skip
    agent = make_teleop_agent(env, args.teleop)
    # + target_pose / target_gripper (collect_data) and hole / hole_in_tcp
    example = {**example_recording_observation(env, agent), **hole_observation(np.eye(4), np.eye(4))}
    recorder = LeRobotDatasetRecorder(
        example_obs_dict=example,
        example_action=np.zeros(10, dtype=np.float32),
        root_dataset_dir=Path(args.dataset),
        dataset_name=Path(args.dataset).name,
        fps=int(args.frequency),
    )
    # appending to an older dataset silently drops keys it does not have (e.g. the sensor streams): refuse instead
    dropped = sorted(set(example) - set(recorder.image_keys) - set(recorder.state_keys))
    if dropped:
        recorder.finish_recording()
        raise SystemExit(
            f"{args.dataset} has no {dropped} features, they would not be recorded: use a new --dataset "
            f"(e.g. {args.dataset}_v2), or --no-spectrogram / --no-tof / --no-scene-camera to match the old one"
        )
    log_dir = Path(LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        cycle = 0
        while True:
            cycle += 1
            stamp = time.strftime("%Y%m%d_%H%M%S")
            log = {"stamp": stamp, "cycle": cycle, "dataset": args.dataset}
            print(
                f"\n========== cycle {cycle}: {recorder.n_recorded_episodes} episode(s) saved this session =========="
            )
            log_status(
                f"cycle {cycle}: pick -> lubricant -> find sheet -> hover ({recorder.n_recorded_episodes} saved)"
            )
            prompt = "plate and sheet ready (plug out of the hole)? Enter starts the cycle, q + Enter stops: "
            if input(f"\n=== cycle {cycle}: {prompt}").strip().lower() == "q":
                break
            try:
                env.wrench_bias_captured = False  # captured again at home this cycle
                if not pick_lube_hover.run_to_hover(
                    ur_left, camera, gripper, setup, args, log, at_home=env.capture_wrench_bias,
                    confirm_phases=args.confirm_each_phase,
                ):  # fmt: skip
                    break
                if not env.wrench_bias_captured:
                    raise SystemExit("[ft] no F/T bias captured at home this cycle; not recording uncorrected F/T")
                log["wrench_bias"] = env.wrench_bias.tolist()
                hole_pose = np.asarray(log["hole_pose_in_base"])
                log_status(
                    f"cycle {cycle}: hovering above hole {hole['index']} -- {args.teleop} takeover "
                    f"({CONTROLS[args.teleop]['start']} records)"
                )
                result = takeover(env, agent, recorder, hole_pose, args.frequency)
                log_status(f"cycle {cycle}: takeover ended ({result}), {recorder.n_recorded_episodes} saved")
                log.update({"takeover": result, "episodes_this_session": recorder.n_recorded_episodes})
            finally:
                with open(log_dir / f"{stamp}.json", "w") as f:
                    json.dump(log, f, indent=2)

            pick_lube_hover.wait_enter(
                f"lift the arm {LIFT_AFTER_M * 100:.0f} cm straight up (release the plug first)"
            )
            lift(ur_left)
    finally:
        recorder.finish_recording()
        agent.close()
        close_camera()
        if scene_publisher is not None:
            scene_publisher.stop()
        gripper.shutdown()
        print(f"done: {recorder.n_recorded_episodes} episode(s) saved this session in {args.dataset}")


if __name__ == "__main__":
    main()
