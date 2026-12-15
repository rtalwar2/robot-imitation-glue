"""
Pick a plug, hover it above its hole, drop it on the hole, seat it by pushing with the tool stick, put the tool back.

Only an operator at the station runs this (it moves the robot and the gripper, opens the camera):

    python -m robot_imitation_glue.ur5station.plugs.plug_tool_insert                   # big_round_black, --auto
    python -m robot_imitation_glue.ur5station.plugs.plug_tool_insert --seat-force 60

1. pick_lube_hover.run_to_hover (no lubrication, no confirmations): pick, home, big tag, hover above the hole.
2. Check the hole: the wrist camera looks straight down at the hole the tag predicts and finds the 20 mm hole
   (HoughCircles near the prediction). Off by more than HOLE_MAX_CORRECTION_M or not found: stop. Otherwise the hole
   pose is shifted to the detection and the arm hovers again.
3. Drop: straight down along the hole normal until the fingertips are DROP_HEIGHT_M above the sheet (force-guarded),
   open, back up to the hover pose.
4. Tool: the camera looks straight down at the holder (TOOL_XY), SAM 3 segments the stick, its box gives the centre
   and the flange's long axis. Pre-close (fingers along that axis), descend until the fingertips touch
   the flaps, lift 1 mm, close on the handle, check the taxels, pull the stick out (taxel slip guard).
   Pre-close TOOL_PRECLOSE_M (23 mm, Raman 2026-12-09: mid-flap; 29 mm slid off the flange's chamfered ends).
5. Seat: above the hole with the tool tip PUSH_START_M above the sheet, push the plug's centre along the hole normal
   at PUSH_SPEED until the force reaches --seat-force (80 N; teleop demos peaked at 57-97 N, median 75) or drops by
   SNAP_DROP_N (the snap). Then the camera looks at the hole again (image saved, logged).
6. Back: above the holder, down slowly until the pin touches the holder (TOOL_BACK_TOUCH_N), open (the stick drops
   in), up, home.
Everything is logged to the Rerun dashboard (phases, wrist camera, TCP, wrist force; fingertip via finger_ipc rerun).
"""

import argparse
import json
import sys
import signal
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robot_imitation_glue.ur5station.plugs import (
    dashboard,
    grasp_plug,
    grasp_planning,
    pick_lube_hover,
    register_holes,
    sheet_holes,
    status_bus,
    tcp,
)

LOG_DIR = "outputs/plugs/tool_runs"
TRANSIT_JOINT_SPEED = 0.6  # rad/s (Raman 2026-12-10: faster transits; contact moves unchanged)
LINEAR_SPEED = 0.03  # m/s, straight moves in free space
# Raman 2026-12-15: faster when the gripper holds nothing (plug or stick: the speeds above), and the slow guarded
# speeds only for the last 2 cm of the stick grasp and the drop (the stick return: slow from 60 mm, the pin enters)
EMPTY_JOINT_SPEED = 1.0  # rad/s
EMPTY_LINEAR_SPEED = 0.06  # m/s
SLOW_LAST_M = 0.02
FAST_GUARD_SPEED = 0.02  # m/s, the guarded move down to the slow zone next to the stick holder
# a white plug in hand (Raman 2026-12-15: they rolled out at the start of transits): slower, softer joint moves
WHITE_TRANSIT_SPEED = 0.25  # rad/s (0.4 / 0.6)
WHITE_TRANSIT_ACC = 0.4  # rad/s^2, the leading joint (1.2)
_normal_transit: dict = {}  # the speeds gentle_transits replaced, while a white plug is in hand
holding = "plug"  # what the gripper holds: "plug", "stick" or None (set by run, drop, stick grasp/return)
# drop
DROP_HEIGHT_M = 0.006  # fingertips above the sheet when the plug is let go (plug bottom ~2 mm below the fingertips)
DROP_SPEED = 0.01
DROP_MAX_N = 10.0
DROP_OPEN_M = 0.045
# tool stick v3, yellow (32x20x4 flange, 16x20x30 handle, 54 mm shaft to a slotted 12 mm tip), 2026-12-10
TOOL_XY = (-0.3493, 0.0185)  # the stick in its holder: SAM 3 box from straight above (robot moved, 2026-12-15; was -0.3106, 0.0608)
# The grasp uses this fixed centre; the camera gives the angle (a partly seen stick biased its box centre by 4 mm)
TABLE_Z = -0.0102  # table top under the holder (fingertip tray contacts)
TOOL_VIEW_HEIGHT_M = 0.32  # camera above the table for the holder view
TOOL_FLANGE_TOP_Z = 0.048  # box corners are back-projected onto this plane
TOOL_PROMPT = "white plastic block"  # SAM 3: the stick (0.86 on the white stick, 2026-12-11; was yellow until then)
TOOL_MAX_OFFSET_M = 0.010  # detected stick centre further than this from TOOL_XY: stop
TOOL_LONG_RANGE_M, TOOL_SHORT_RANGE_M = (0.024, 0.040), (0.014, 0.026)  # detected box sides (flange 32 x 20: 31.8 x
# 22.2 mm seen, 2026-12-10)
TOOL_MIN_ASPECT = 1.25
ARROW_MAX_M = 0.040  # the long-axis arrow drawn on the kiosk's tool view frame: at most the stick's length
FLAP_LONG_RANGE_M, FLAP_SHORT_RANGE_M = (0.012, 0.028), (0.004, 0.013)  # the flange ends beside the handle: 20 x 8 mm
FLAP_SEPARATION_M = (0.018, 0.032)  # their centres, ~24 mm apart and symmetric about the holder centre (2026-12-10)
HOLDER_LONG_RANGE_M = (0.040, 0.070)  # stick + holder merged (64 x 24 base): the stick lies along the holder
TOOL_FLAP_LONG_M, TOOL_HANDLE_M, TOOL_SQUEEZE_M = 0.032, 0.016, 0.003
TOOL_PRE_Z = 0.105  # fingertip z above the holder before the flap descent (handle top ~80 mm)
TOOL_PRECLOSE_M = 0.023  # fingertips ~11.5 mm from the centre, mid-flap (flap top 8-15 mm; 29 mm slid off the chamfer)
TOOL_FLOOR_Z = 0.040  # flap descent limit
TOOL_FLAP_Z = 0.0484  # flaps measured at 48.3-48.4 mm after the holder recalibration (2026-12-15): slow from 2 cm above
TOOL_MIN_CONTACT_Z, TOOL_MAX_CONTACT_Z = 0.045, 0.062  # flaps at 47.7-50.0 mm; lower: the tips slid past the flange
TOOL_CONTACT_N = 3.0
TOOL_LIFT_M = 0.001
TOOL_GRIP_N = 25.0
TOOL_PULL_M = 0.075
TOOL_MIN_TAXEL_RISE = 40.0  # base-0 mean rise on closing that confirms the grip
TOOL_SLIP_FRACTION = 0.25  # pull stops if the median of 5 base-0 means falls below open + this * (closed - open)
TOOL_TIP_BELOW_FINGERTIPS_M = 0.055  # tip 54 mm below the flange top + 1 mm lift
# the tip vs the gripper axis (fingertip frame x, y). Yellow stick: (-1.0, -3.5) mm from the wrist video at the push
# start (2026-12-10). White stick: (-1.45, -2.0) mm, +-0.05 over 3 wrist photos of the tip resting on the tray,
# head outline fitted, ~0.6 mm systematic (head centre ~4 mm above the tray) (tool_tip_touch 20261211_125636)
TOOL_TIP_OFFSET_XY_M = (-0.0015, -0.0020)
TOOL_BACK_TOUCH_N = 3.0  # put back: open as soon as the pin touches the holder (Raman: dropping it is fine)
TOOL_BACK_SPEED = 0.005
TOOL_BACK_SEAT_ZONE_M = 0.012  # the pin seats at 0.5-3 mm above the flap height (4-5 N); 3 N stops higher up (88-105
TOOL_BACK_JAM_N = 15.0  # mm) were false and dropped the stick from ~50 mm (it fell over, 2026-12-11): 3 N only in this zone
TOOL_BACK_FREE_ABOVE_M = 0.060  # fast down to this far above the flap height (tip ~9 mm above the holder)
# --tool: the constants that differ per stick (the defaults above are v3); v2 values from 2026-12-09 (2f65cce^)
TOOLS = {
    "v3": {},
    "v2": {  # white, 32x16x5 flange, 16x16x15 handle, 50 mm pin; its own holder
        "TOOL_XY": (-0.3291, -0.0204),
        "TOOL_FLANGE_TOP_Z": 0.049,
        "TOOL_PROMPT": "white plastic block",
        "TOOL_LONG_RANGE_M": (0.022, 0.038),
        "TOOL_SHORT_RANGE_M": (0.012, 0.023),
        "HOLDER_LONG_RANGE_M": (0.040, 0.066),
        "TOOL_PRE_Z": 0.095,
        "Q_HOLDER": np.array([-2.419, -1.198, -2.202, -1.438, 1.442, 2.301]),
    },
}
# hole check
HOLE_VIEW_HEIGHT_M = 0.25  # camera above the hole
HOLE_RADIUS_M = 0.010
HOLE_RADIUS_BY_TYPE = {"white": 0.0062}  # round holes: hole 5 is 11.9 x 12.6 mm (SAM 3, 2026-12-10)
HOLE_SEARCH_PX = 90
HOLE_MAX_CORRECTION_M = 0.025  # ~ the search window (90 px); hole 4 2.4-4.1 mm, hole 3 6.7 mm, hole 2 11.3 and 18.6 mm
OVAL_TYPES = ("small_oval_black", "big_oval_black")
RIB_TYPES = ("big_oval_black",)  # rubber bar across the opening along the minor axis: the tip's slot goes along it
HOLE_PROMPT, HOLE_MIN_SCORE = "hole", 0.5  # SAM 3; screw holes and the raised rings scored <= 0.43 (2026-12-10)
OVAL_AREA_MM2 = (90.0, 600.0)  # small oval hole: 12.6 x 16.1 mm, 164 mm2 (hole3_view); big (hole 1): 20.9 x 24.4
OVAL_MIN_ASPECT, OVAL_MAX_ASPECT = 1.1, 1.6
# measured (minor, major) mm: big oval hole 1 20.2-20.7 x 24.0-24.6 over runs 33-47; small oval hole 3 (hole3_view)
OVAL_HOLE_MM = {"big_oval_black": (20.4, 24.3), "small_oval_black": (12.6, 16.1)}
OVAL_SIZE_TOL = 0.10  # each axis; run 48's half hole (a cable across it) was 16.1 x 23.9
ROUND_AREA_RATIO, ROUND_MAX_ASPECT = (0.5, 1.6), 1.25  # SAM 3 round holes, area vs the nominal circle
# push
PUSH_START_M = 0.04  # tool tip above the sheet before the push
PUSH_SPEED = 0.003
# --align-push (white hole 2, 2026-12-10: tilted plug seated by following its axis)
ALIGN_PUSH_SPEED, ALIGN_PUSH_TRAVEL_M, ALIGN_TOUCH_N, ALIGN_BACK_OFF_M = 0.002, 0.020, 5.0, 0.004
ALIGN_LEVEL_FROM_DEG, ALIGN_FINAL_TRAVEL_M = 2.0, 0.008  # level under load if still tilted; then straight
ALIGN_TILT_AT_N = 35.0  # with a plug_pose aim: along the plug axis to this force, then level holding it
ALIGN_GRIP_DROP, ALIGN_GRIP_MAX_N = 80.0, 50.0  # sensitive taxel pair below its pre-touch mean: the stick turning
ALIGN_GRIP_CHECK = False  # off: the pad dips -175 for 0.3 s on any loading (run 20261210_185108), no grip-turn signal
SEAT_FORCE_N = 80.0  # stop pushing at this wrist force; --seat-force (demos: 57-97 N peak, median 75)
# per plug type (Raman 2026-12-10: may differ per type); the UR protective-stopped at 69 N (round) and 76 N (oval)
SEAT_FORCE_BY_TYPE = {"white": 65.0, "small_oval_black": 65.0, "big_round_black": 65.0, "big_oval_black": 75.0}  # oval: Raman "press harder" (68 N: not in)
PUSH_MAX_TRAVEL_M = 0.08  # position limit of the push from its start: only a backstop, the fingertips give way
SNAP_MIN_N, SNAP_DROP_N = 15.0, 4.0  # after reaching SNAP_MIN_N, a drop of SNAP_DROP_N below the peak = snap
PLATEAU_MIN_N, PLATEAU_WINDOW_M, PLATEAU_RISE_N = 30.0, 0.0015, 1.0  # above 30 N, < 1 N rise over 1.5 mm = seated
# (run 20261209_153607: ~2 N/mm while compressing, flat at ~52 N for ~1 mm where the plug went in)
CLICK_RATIO, CLICK_MIN_RMS = 6.0, 300.0  # mic: 20 ms RMS above this many times the pre-contact median = click
# the seat snap (round plug, 2026-12-10: Raman heard it; 49-51 N): the force drops ~3 N while the mic bursts 3.5-5x
# baseline. Either alone is not enough (mic bursts of 3-3.6x while still pushing; the drop is small)
FUSED_MIN_N, FUSED_DROP_N, FUSED_PEAK_WINDOW_S = 30.0, 2.0, 0.5  # drop below the peak of the last 0.5 s
# big oval: the pop comes with the seating drop (-0.02..+0.14 s of the drop cue: runs 41/42/46 at 23/17/19x the
# quiet level; stops at the force limit 1.5-1.9x): too late to trigger the stop, it confirms it afterwards
POP_BEFORE_S, POP_AFTER_S = 0.3, 0.6
FUSED_MIC_RATIO, FUSED_MIC_WINDOW_S = 3.0, 0.4  # a 20 ms mic RMS this many times baseline within the last 0.4 s
# fused-snap-only, per plug: (fall N below the 0.5 s peak, that peak at least N, travel past the touch m) also means
# seated. Big round, 2026-12-12 (runs 19-26): it seats at ~10 mm with a 3-4.5 N fall at 24-30 N, below the 30 N gate
# (24 and 26 ground on to the 60 N cap); every run dips 2-3 N at ~7 mm before that, hence the 9 mm
SEAT_DROP_BY_TYPE = {"big_round_black": (3.0, 22.0, 0.009)}
# the fused snap gate per plug (Raman 2026-12-15: round at 40 N; it snapped at 31-34 N today, plugs touching ~5 mm lower)
FUSED_MIN_N_BY_TYPE = {"big_round_black": 40.0}
# no 2 N + mic snap: the big oval seats on a 6-7 N drop at 52-69 N (runs 33-47); run 50 a background sound with a
# 2.6 N wobble at 43 N stopped the push early
NO_MIC_SNAP_TYPES = ("big_oval_black",)
DROP_ONLY_N = 6.0  # fused-snap-only: this force fall above FUSED_MIN_N also means seated (runs 15/16: real pops 9-14 N, rise ripple <= 2.1 N)
EXTRA_PUSH_SPEED, EXTRA_PUSH_MAX_N = 0.001, 60.0  # --extra-push: slow, well below the UR protective stop (~69 N)
GRACE_M = 0.003  # force stops only count after the TCP has moved this far (start-of-motion spike, 2026-12-09)
FORCE_SAMPLES = 3  # and only after this many samples in a row
PUSH_TOUCH_N = 3.0
# wiggle push (Raman, 2026-12-10, for the big oval): the tool tip still moves straight along the hole normal, but the
# stick's axis circles a cone around it (tip fixed at the cone's apex), no spin about the stick itself
WIGGLE_DT = 0.008  # servoL period
# big oval: push straight to this force, then wiggle (Raman 2026-12-10: wiggling from the touch was too soon). Its
# middle rubber ridge may click into the tip's slot on the way (only with a slight misalignment: mic 22x, |F| 22 -> 2 N)
# - not the seat, and no cue counts before the wiggle
WIGGLE_FROM_N_RIB = 30.0
# near the force limit the tip stops advancing but keeps wiggling (Raman 2026-12-10: the big oval snaps in one side
# at ~53 N, the other needs more; just continue the motion): |F| averaged over a period held at this far below the
# limit, for at most WIGGLE_HOLD_S; the plateau cue is off while holding (the force is flat by design)
WIGGLE_HOLD_BELOW_N, WIGGLE_HOLD_S = 5.0, 6.0
WIGGLE_HOLD_GAIN = 0.1  # advance speed factor per N below the hold force (1 = full speed at 10 N below)
WIGGLE_HOLD_WINDOW_S = 0.2  # the hold's |F| average (a whole period lags ~15 N at 20 N/s: 68 N cap hit, 2026-12-10)
# border pushes after the centre push (Raman 2026-12-10: the big oval was almost in; 4 edges at 60 N seated it): a
# ring of straight pushes along an oval near the plug's border (tip centre over the hole's edge: hole 1 ~24 x 21 mm),
# EDGE_STEP_M apart, lighter than the first try
EDGE_OFFSETS_M = (0.010, 0.009)  # the ring's half axes, along the plug's long and short axis
EDGE_STEP_M = 0.005
EDGE_FORCE_N = 50.0  # 60 seated but too hard, 40 not enough (Raman 2026-12-10)
EDGE_START_M = 0.012  # tool tip above the sheet at the start of each push
# side pushes (Raman 2026-12-10, instead of the ring): after the centre push, the same wiggle push at both ends of the
# rubber bar (along the plug's short axis); 7 mm keeps the 12 mm tip on the plug (the ring at 9 mm slid off once)
SIDE_OFFSET_M = 0.007
EDGE_LIFT_M = 0.025  # and between the pushes: straight up, across, straight down (12 mm dragged over the rubber)
WIGGLE_SNAP_DROP_N = 6.0  # fused snap on the raw |F| during the wiggle (ripple 2-4 N; the round seat snap: 12 N)
WIGGLE_RAMP_PERIODS = 1.0  # the cone angle grows from 0 over this many periods (no jump at the start)
CHECK_VIEW_HEIGHT_M = 0.30  # camera above the hole after the push (tool still in hand)
FINGER_TIMEOUT_S = 5.0
# joint moves: IK is solved next to a recorded configuration of the same region and refused if it strays from it
# (moveJ_IK chose a shoulder-down branch near the table on 2026-12-09 15:24: e-stop)
Q_HOLDER = np.array([-3.077, -1.232, -2.221, -1.235, 1.757, -1.449])  # camera 0.32 m above the holder (2026-12-15)
Q_HOLES = {  # per hole: camera 0.25 m above it
    4: np.array([-0.259, -2.093, -1.316, -1.303, 1.395, 1.535]),  # hole4_top
    3: np.array([-0.404, -1.569, -2.198, -0.888, 1.403, 1.219]),  # hole3_view
    1: np.array([-2.117, -1.997, -1.47, -1.215, 1.398, 1.375]),  # IK seeded at home, elbow-up like hole 4 (2026-12-10)
    5: np.array([-0.315, -1.534, -2.232, -0.775, 1.634, -0.345]),  # white; IK seeded at hole 3 (0.23 rad), 2026-12-10
    2: np.array([-0.696, -1.576, -2.289, -0.762, 1.736, -1.09]),  # white, 38 mm below hole 5; IK seeded at hole 3 (0.33 rad)
}
MAX_JOINT_DEV_RAD = 1.0  # base..wrist 2 vs the reference; wrist 3 (the gripper's yaw) is free


def guarded_linear(ur_left, target, speed, max_n, taxel_floor=None, reader=None, trace=None, seat=None, zero=True,
                   grace=GRACE_M):  # fmt: skip
    """moveL to `target`, stopped when |F| > max_n (FORCE_SAMPLES in a row, after `grace` of motion), when the taxel
    median drops below taxel_floor, or when `seat(t, f, depth)` returns a reason. Returns (why, peak). `zero=False`
    under load (zeroing there would offset every reading by the load)."""
    control, receive = ur_left.rtde_control, ur_left.rtde_receive
    if zero:
        control.zeroFtSensor()
        time.sleep(0.2)
    start = ur_left.get_tcp_pose()[:3, 3]
    control.moveL([float(v) for v in ur_left._convert_homegeneous_pose_to_rotvec_pose(target)], speed, 0.1, True)
    peak, why, hist, over = 0.0, None, [], 0
    try:
        while control.getAsyncOperationProgress() >= 0:
            if not control.isProgramRunning():  # e-stop / protective stop: the progress never ends (hung 2026-12-11)
                raise SystemExit("robot stopped during a guarded move (emergency or protective stop): not moving")
            wrench = list(receive.getActualTCPForce())
            f = float(np.linalg.norm(wrench[:3]))
            xyz = ur_left.get_tcp_pose()[:3, 3]
            depth = float(np.linalg.norm(xyz - start))
            if trace is not None:
                trace.append((time.time(), f, *xyz, *wrench))
            if depth < grace:
                observe = getattr(seat, "observe", None)  # SeatCues: the touch can come within the grace
                if observe is not None:
                    observe(depth, f)
                time.sleep(0.004)
                continue
            peak = max(peak, f)
            over = over + 1 if f > max_n else 0
            if over >= FORCE_SAMPLES:
                why = f"force {f:.1f} N"
            elif seat is not None:
                why = seat(time.time(), f, depth)
            elif taxel_floor is not None:
                hist = (hist + [taxel_mean(reader)])[-5:]
                if len(hist) == 5 and np.median(hist) < taxel_floor:
                    why = "taxel pressure dropped (slip)"
            if why:
                control.stopL(0.5)
                break
            time.sleep(0.004)
    except BaseException:
        control.stopL(0.5)
        raise
    if not control.isProgramRunning():  # the move never started (e-stop before it): no progress at all
        raise SystemExit("robot stopped during a guarded move (emergency or protective stop): not moving")
    return why, peak


class FingerRecorder:
    """Records every new fingertip frame (taxels per base, ToF) and the raw mic audio in a thread; keeps the latest
    20 ms mic RMS for the click cue."""

    def __init__(self, reader):
        self.reader, self.stop_event = reader, threading.Event()
        self.matrix: list[np.ndarray] = []
        self.matrix_time: list[np.ndarray] = []
        self.tof: list[np.ndarray] = []
        self.tof_time: list[float] = []
        self.audio: list[np.ndarray] = []
        self.audio_time: list[float] = []
        self.rms = 0.0
        self.rms_history: list[float] = []
        self.rms_times: list[float] = []  # host time of each rms_history entry
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        from robot_imitation_glue.ur5station.plugs.finger_ipc import mic_since

        last_matrix, last_tof, count = None, 0.0, None
        while not self.stop_event.is_set():
            frame = self.reader.latest()
            if frame is not None:
                if last_matrix is None or (frame.matrix_time != last_matrix).any():
                    last_matrix = frame.matrix_time.copy()
                    self.matrix.append(frame.matrix.copy())
                    self.matrix_time.append(frame.matrix_time.copy())
                if frame.tof_time[0] != last_tof:
                    last_tof = float(frame.tof_time[0])
                    self.tof.append(frame.tof_mm.copy())
                    self.tof_time.append(last_tof)
                if count is None:
                    count = int(frame.mic_count[0])
                new, count = mic_since(frame, count)
                if new.shape[1]:
                    self.audio.append(new.copy())
                    self.audio_time.append(float(frame.mic_time[0]))
                    rate = max(int(frame.mic_rate[0]), 1)
                    # every 20 ms window of the new audio (a snap is short), the newest window last
                    w = max(1, rate // 50)
                    audio = new.astype(np.float64)
                    n = max(1, audio.shape[1] // w)
                    end = float(frame.mic_time[0])
                    for k in range(n):
                        chunk = audio[:, audio.shape[1] - (n - k) * w : audio.shape[1] - (n - k - 1) * w]
                        self.rms = float(np.sqrt(np.mean(chunk**2))) if chunk.size else 0.0
                        self.rms_history.append(self.rms)
                        self.rms_times.append(end - (n - k - 1) * w / rate)
            time.sleep(0.005)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self._thread.join(timeout=2.0)

    def save(self, path, robot_trace):
        np.savez_compressed(
            path, robot=np.array(robot_trace),  # t, |F|, x, y, z, Fx, Fy, Fz, Mx, My, Mz
            matrix=np.array(self.matrix), matrix_time=np.array(self.matrix_time), tof=np.array(self.tof),
            tof_time=np.array(self.tof_time),
            audio=np.concatenate(self.audio, axis=1) if self.audio else np.zeros((2, 0), np.int16),
            audio_block_time=np.array(self.audio_time), audio_block_len=np.array([a.shape[1] for a in self.audio]),
        )  # fmt: skip


class SeatCues:
    """The push's stop rule beyond the force limit: snap (force drop), plateau (force stops rising), mic click."""

    def __init__(self, recorder, fused_only=False, seat_drop=None, mic_snap=True, fused_min_n=FUSED_MIN_N):
        self.recorder, self.peak, self.baseline = recorder, 0.0, None
        self.fused_min_n = fused_min_n  # FUSED_MIN_N_BY_TYPE
        self.mic_snap = mic_snap  # False: only DROP_ONLY_N stops a fused-snap-only push (NO_MIC_SNAP_TYPES)
        self.fused_only = fused_only  # the pop AND the force drop must come together; the other cues stay off
        self.seat_drop = seat_drop if fused_only else None  # SEAT_DROP_BY_TYPE entry
        self.touch: float | None = None  # push depth (m) of the first FORCE_SAMPLES samples >= PUSH_TOUCH_N in a row
        self.touching, self.touch_candidate = 0, 0.0
        self.history: list[tuple[float, float]] = []  # (depth, |F|)
        self.plateau_on = True
        self.forces: deque[tuple[float, float]] = deque()  # (t, |F|) of the last FUSED_PEAK_WINDOW_S

    def observe(self, depth, f):
        """Every sample, also within guarded_linear's grace: where the stick touched the plug."""
        self.touching = self.touching + 1 if f >= PUSH_TOUCH_N else 0
        if self.touch is None and self.touching == 1:
            self.touch_candidate = depth
        if self.touch is None and self.touching >= FORCE_SAMPLES:
            self.touch = self.touch_candidate

    def quiet(self):
        """Before contact: the mic baseline."""
        if len(self.recorder.rms_history) > 20:
            self.baseline = float(np.median(self.recorder.rms_history[-200:]))

    def __call__(self, t, f, depth, raw=None):
        """`raw`: the unsmoothed |F| when `f` is averaged (wiggle): the fused snap uses it, with WIGGLE_SNAP_DROP_N."""
        rec = self.recorder
        self.observe(depth, f)
        self.peak = max(self.peak, f)
        self.history.append((depth, f))
        snap_f, drop_n = (f, FUSED_DROP_N) if raw is None else (raw, WIGGLE_SNAP_DROP_N)
        self.forces.append((t, snap_f))
        while self.forces[0][0] < t - FUSED_PEAK_WINDOW_S:
            self.forces.popleft()
        if f < PUSH_TOUCH_N:
            self.quiet()
        recent_peak = max(g for _, g in self.forces)
        if self.seat_drop is not None and self.touch is not None:
            fall, min_peak, travel = self.seat_drop
            past = depth - self.touch
            if recent_peak >= min_peak and past >= travel and recent_peak - snap_f >= fall:
                return f"drop: force {recent_peak:.1f} -> {snap_f:.1f} N, {past * 1000:.1f} mm past the touch (seated)"
        # the gate is the 0.5 s peak, not the sample: the pop's own fall below 30 N may not disarm the cue
        if recent_peak >= self.fused_min_n and self.baseline is not None:
            mic, i = 0.0, len(rec.rms_times) - 1
            while i >= 0 and rec.rms_times[i] >= t - FUSED_MIC_WINDOW_S:
                mic, i = max(mic, rec.rms_history[i]), i - 1
            if self.mic_snap and recent_peak - snap_f >= drop_n and mic >= FUSED_MIC_RATIO * self.baseline:
                return (f"snap: force {recent_peak:.1f} -> {snap_f:.1f} N with a mic burst {mic:.0f} "
                        f"({mic / self.baseline:.1f}x baseline)")  # fmt: skip
            if self.fused_only and recent_peak - snap_f >= DROP_ONLY_N:
                return f"drop: force {recent_peak:.1f} -> {snap_f:.1f} N (seated without an audible pop)"
        if self.fused_only:
            return None
        if self.peak >= SNAP_MIN_N and f < self.peak - SNAP_DROP_N:
            return f"snap: force dropped {self.peak:.1f} -> {f:.1f} N"
        if f >= PLATEAU_MIN_N and self.plateau_on:
            earlier = [g for d, g in self.history if d <= depth - PLATEAU_WINDOW_M]
            recent = float(np.median([g for _, g in self.history[-5:]]))
            if earlier and recent - earlier[-1] < PLATEAU_RISE_N:
                return (
                    f"plateau: force {earlier[-1]:.1f} -> {recent:.1f} N over the last {PLATEAU_WINDOW_M * 1000:.1f} mm"
                )
        if (
            self.baseline is not None
            and f >= PUSH_TOUCH_N
            and rec.rms > max(CLICK_RATIO * self.baseline, CLICK_MIN_RMS)
        ):
            return f"click: mic RMS {rec.rms:.0f} (baseline {self.baseline:.0f}) at {f:.1f} N"
        return None


def wait_finger(reader, before):
    """--demo: hold at this safe point until the fingertip streams (never push without it); the publisher is
    restarted by demo_loop once the board is back."""
    if reader.fresh():
        return
    dashboard.phase("attention", f"no fingertip data: plug the fingertip back in; I wait here before {before}")
    said = time.time()
    while not reader.fresh():
        time.sleep(0.5)
        if time.time() - said > 30:  # a heartbeat for demo_loop's no-progress watchdog
            said = time.time()
            print(f"[finger] still waiting for the fingertip before {before}")
    dashboard.phase("resume", f"fingertip back: {before}")


DEMO = False  # --demo (demo_mode)


def demo_mode():
    """--demo (demo_loop): no OpenCV windows over the kiosk, and the wrist camera waits for a re-plug without a limit
    (at the next photo, where the arm stands still) with the reason on the dashboard."""
    global DEMO
    DEMO = True
    for name in ("imshow", "namedWindow", "destroyWindow", "destroyAllWindows"):
        setattr(cv2, name, lambda *a, **k: None)
    setattr(cv2, "waitKey", lambda delay=0: (time.sleep(max(delay, 1) / 1000), -1)[1])
    register_holes.CAMERA_RECONNECT_TIMEOUT_S = float("inf")
    register_holes.RecordedCamera.FRAME_TIMEOUT_S = None  # Condition.wait_for: no limit (inf overflows)
    register_holes.camera_lost_listeners.append(
        lambda msg: dashboard.phase("resume" if msg.endswith("back") else "attention", msg)
    )


def taxel_mean(reader, timeout_s=FINGER_TIMEOUT_S):
    """Base-0 taxel mean of the latest fingertip frame; raises if the publisher sends nothing."""
    end = time.time() + timeout_s
    while (frame := reader.latest()) is None:
        if time.time() > end:
            raise SystemExit("no fingertip data: is `finger_ipc publish` running (board on capybara)?")
        time.sleep(0.05)
    return float(frame.matrix[0].astype(float).mean())


def taxel_average(reader, n=10):
    if DEMO:  # a frozen stream (fingertip unplugged) read as "no grip" and stopped the run (demo 2026-12-12)
        wait_finger(reader, "the taxel check")
    values = []
    for _ in range(n):
        values.append(taxel_mean(reader))
        time.sleep(0.05)
    return float(np.mean(values))


def gripper_to(gripper, width, force=None, tries=3):
    """move_gripper_to, retried: the URCap socket sometimes answers '?' (2026-12-09 15:24)."""
    from robot_imitation_glue.ur5station.plugs.gripper import move_gripper_to

    for attempt in range(1, tries):
        try:
            return move_gripper_to(gripper, width, force=force)
        except ValueError as error:
            print(f"[gripper] {error}; retry {attempt}/{tries - 1}")
            time.sleep(0.5)
    return move_gripper_to(gripper, width, force=force)


def along_normal(pose, hole_pose, distance):
    shifted = np.array(pose, float)
    shifted[:3, 3] += hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2]) * distance
    return shifted


def transit_speed():
    if holding is None:
        return EMPTY_JOINT_SPEED
    return WHITE_TRANSIT_SPEED if holding == "plug" and _normal_transit else TRANSIT_JOINT_SPEED


def gentle_transits(ur_left, on):
    """Slower, softer joint moves (also the shared pick/hover code's) while a white plug is in hand; off restores."""
    if on and not _normal_transit:
        _normal_transit.update(acc=ur_left.default_leading_axis_joint_acceleration,
                               speed=pick_lube_hover.TRANSIT_JOINT_SPEED)  # fmt: skip
        ur_left.default_leading_axis_joint_acceleration = WHITE_TRANSIT_ACC
        pick_lube_hover.TRANSIT_JOINT_SPEED = WHITE_TRANSIT_SPEED
    elif not on and _normal_transit:
        ur_left.default_leading_axis_joint_acceleration = _normal_transit.pop("acc")
        pick_lube_hover.TRANSIT_JOINT_SPEED = _normal_transit.pop("speed")


def free_speed():
    return EMPTY_LINEAR_SPEED if holding is None else LINEAR_SPEED


def go_home(ur_left):
    dashboard.phase("transit", "home")
    up = ur_left.get_tcp_pose()
    up[2, 3] = max(up[2, 3], 0.30)
    ur_left.move_linear_to_tcp_pose(up, linear_speed=0.10).wait()
    ur_left.move_to_joint_configuration(pick_lube_hover.LEFT_HOME_JOINTS, joint_speed=transit_speed()).wait()


REF_OWN_MAX_M = 0.10  # a hole keeps its own reference while that reference's camera is this close to it


def ik_near(target, q_ref):
    """Whether the flange pose `target` has an analytic IK solution within MAX_JOINT_DEV_RAD of q_ref (base..wrist 2).
    Checked before the controller's IK: on an unreachable pose that stops the RTDE control script (2026-12-10)."""
    from ur_analytic_ik import ur5e  # ty: ignore[missing-module-member]

    solutions = ur5e.inverse_kinematics(np.asarray(target, float))
    ref = np.asarray(q_ref, float)[:5]
    # the solver returns angles in [-pi, pi]; a reference may lie past them (Q_HOLDER's base -3.2 rad, 2026-12-12)
    return any(np.abs(np.angle(np.exp(1j * (np.asarray(q)[:5] - ref)))).max() <= MAX_JOINT_DEV_RAD for q in solutions)


def reference_for(point, hole_index, tcp_to_camera):
    """(name, joints) of the recorded look-down configuration to move near for a hole at `point` (base): the hole's own
    Q_HOLES entry while its camera stays within REF_OWN_MAX_M, else the entry whose camera is nearest. The panel can
    move or turn (2026-12-12, turned end for end: hole 4 lay where hole 1 was recorded)."""
    from ur_analytic_ik import ur5e  # ty: ignore[missing-module-member]

    def camera_xy(q):
        return (np.asarray(ur5e.forward_kinematics(*[float(v) for v in q]), float) @ tcp_to_camera)[:2, 3]

    point = np.asarray(point, float)[:2]
    if hole_index in Q_HOLES and np.linalg.norm(camera_xy(Q_HOLES[hole_index]) - point) <= REF_OWN_MAX_M:
        return hole_index, Q_HOLES[hole_index]
    name = min(Q_HOLES, key=lambda k: float(np.linalg.norm(camera_xy(Q_HOLES[k]) - point)))
    return name, Q_HOLES[name]


def move_near(ur_left, target, q_ref):
    """Joint move to the IK solution of `target` closest to the reference configuration `q_ref`; refused (SystemExit)
    if base..wrist 2 would be more than MAX_JOINT_DEV_RAD from it."""
    if not ik_near(target, q_ref):
        raise SystemExit(f"no IK solution near the reference configuration {np.round(q_ref, 2).tolist()}: not moving")
    q = np.asarray(ur_left.inverse_kinematics(target, [float(v) for v in q_ref]), float)
    # wrist 3 (same pose every 360 deg): the equivalent nearest to where it is now, so the cable does not wind up
    now = float(ur_left.get_joint_configuration()[5])
    turns = [float(q[5] + k * 2 * np.pi) for k in (-2, -1, 0, 1, 2)]
    q[5] = min((w for w in turns if abs(w) <= 2 * np.pi), key=lambda w: abs(w - now))
    deviation = np.abs(q - q_ref)
    if q.shape != (6,) or deviation[:5].max() > MAX_JOINT_DEV_RAD:
        raise SystemExit(f"no IK solution near the reference configuration (joints {np.round(q, 2).tolist()}, "
                         f"reference {np.round(q_ref, 2).tolist()}): not moving")  # fmt: skip
    ur_left.move_to_joint_configuration(q, joint_speed=transit_speed()).wait()


class _Done:
    def wait(self, *args, **kwargs):
        return True


def guard_joint_moves(ur_left):
    """Replace ur_left.move_to_tcp_pose (moveJ_IK, used by the shared pick/hover code) by IK from the current joints
    that refuses a branch change (shoulder, elbow or wrist 2 changing sign) and keeps wrist 3 within one turn."""

    def move_to_tcp_pose(tcp_pose, joint_speed=None):
        now = np.asarray(ur_left.get_joint_configuration(), float)
        q = np.asarray(ur_left.inverse_kinematics(tcp_pose, [float(v) for v in now]), float)
        turns = [float(q[5] + k * 2 * np.pi) for k in (-2, -1, 0, 1, 2)]
        q[5] = min((w for w in turns if abs(w) <= 2 * np.pi), key=lambda w: abs(w - now[5]))
        if q.shape != (6,) or q[1] > 0 or np.sign(q[2]) != np.sign(now[2]) or np.sign(q[4]) != np.sign(now[4]):
            raise SystemExit(f"joint move refused: IK {np.round(q, 2).tolist()} from {np.round(now, 2).tolist()} "
                             "changes the arm's configuration")  # fmt: skip
        ur_left.move_to_joint_configuration(q, joint_speed=joint_speed or TRANSIT_JOINT_SPEED).wait()
        return _Done()

    ur_left.move_to_tcp_pose = move_to_tcp_pose


def retry_tag_capture(tries=3):
    """register_holes.capture (used by the tag search) retried: one capture right after arriving at home was noisy
    (3.9 mm, 2026-12-09 16:20), the next three were 0.13-0.31 mm."""
    single = register_holes.capture

    def capture(camera, ur_left, reader, tcp_to_camera, role, window_name):
        args = (camera, ur_left, reader, tcp_to_camera, role, window_name)
        pose, info = single(*args)
        for attempt in range(1, tries):
            if pose is not None:
                break
            print(f"[search] {info}; retry {attempt}/{tries - 1}")
            time.sleep(1.0)
            pose, info = single(*args)
        return pose, info

    setattr(register_holes, "capture", capture)  # module function patched for the shared tag search


def approach(ur_left, target, q_ref, clearance=0.08):
    """Joint move (near q_ref) to `target` raised by `clearance` (base z), then straight down to it."""
    high = np.array(target, float)
    high[2, 3] += clearance
    move_near(ur_left, high, q_ref)
    ur_left.move_linear_to_tcp_pose(target, linear_speed=free_speed()).wait()


def look_down_pose(cam_pose, tcp_to_camera, point, height):
    """The flange pose with the wrist camera straight down at `point` from `height` above it, keeping the heading of
    the camera at `cam_pose`."""
    heading = cam_pose[:3, 0].copy()
    heading[2] = 0.0
    heading /= np.linalg.norm(heading)
    down = np.array([0.0, 0.0, -1.0])
    target_cam = np.eye(4)
    target_cam[:3, :3] = np.column_stack([heading, np.cross(down, heading), down])
    target_cam[:3, 3] = np.asarray(point, float) + [0.0, 0.0, height]
    return target_cam @ np.linalg.inv(tcp_to_camera)


def look_down(ur_left, camera, tcp_to_camera, point, height, name, out_dir, q_ref):
    """Joint move so the wrist camera looks straight down at `point` from `height` above it (camera heading kept);
    returns (image, camera pose in base). The image is saved and logged."""
    target = look_down_pose(ur_left.get_tcp_pose() @ tcp_to_camera, tcp_to_camera, point, height)
    move_near(ur_left, target, q_ref)
    time.sleep(0.5)
    image = camera.get_bgr()
    cv2.imwrite(str(out_dir / f"{name}.png"), image)
    dashboard.image("robot/wrist", image)
    dashboard.image(f"step/{name}", image)  # the kiosk dashboard keeps the step frames side by side
    return image, ur_left.get_tcp_pose() @ tcp_to_camera


def back_project(camera_pose, intrinsics, uv, plane_point, plane_normal):
    ray = camera_pose[:3, :3] @ np.linalg.solve(intrinsics, [uv[0], uv[1], 1.0])
    origin = camera_pose[:3, 3]
    return origin + ray * float(plane_normal @ (plane_point - origin)) / float(plane_normal @ ray)


def project(camera_pose, intrinsics, point):
    """Pixel (u, v) of a base-frame point, or None behind the camera (inverse of back_project)."""
    p = camera_pose[:3, :3].T @ (np.asarray(point, float) - camera_pose[:3, 3])
    return None if p[2] <= 0 else (np.asarray(intrinsics, float) @ p)[:2] / p[2]


def locate_tool(image, camera_pose, intrinsics, out_dir=None):
    """Stick centre (x, y) and flange long-axis angle (deg) from SAM 3's box of the stick, or SystemExit. If only the
    stick and holder merged into one box are found, the stick lies along the holder: that box's axis is used."""
    from robot_imitation_glue.ur5station.plugs import plug_sam3

    plane_point, up = np.array([0.0, 0.0, TOOL_FLANGE_TOP_Z]), np.array([0.0, 0.0, 1.0])
    sticks, merged, flaps = [], [], []
    for mask, score in plug_sam3.masks(image, TOOL_PROMPT, 0.3):
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        box = cv2.boxPoints(cv2.minAreaRect(max(contours, key=cv2.contourArea)))
        corners = np.array([back_project(camera_pose, intrinsics, c, plane_point, up)[:2] for c in box])
        sides = [corners[1] - corners[0], corners[2] - corners[1]]
        long_side, short_side = sorted(sides, key=np.linalg.norm, reverse=True)
        length, width = float(np.linalg.norm(long_side)), float(np.linalg.norm(short_side))
        centre = corners.mean(axis=0)
        if FLAP_LONG_RANGE_M[0] < length < FLAP_LONG_RANGE_M[1] and FLAP_SHORT_RANGE_M[0] < width < FLAP_SHORT_RANGE_M[1]:
            flaps.append((score, centre))
        if (
            np.linalg.norm(centre - TOOL_XY) > TOOL_MAX_OFFSET_M
            or not TOOL_SHORT_RANGE_M[0] < width < TOOL_SHORT_RANGE_M[1]
        ):
            continue
        candidate = (score, centre, float(np.degrees(np.arctan2(long_side[1], long_side[0]))), length, width)
        if TOOL_LONG_RANGE_M[0] < length < TOOL_LONG_RANGE_M[1] and length / width >= TOOL_MIN_ASPECT:
            sticks.append(candidate)
        elif HOLDER_LONG_RANGE_M[0] < length < HOLDER_LONG_RANGE_M[1]:
            merged.append(candidate)
    pairs = [(a[0] + b[0], (a[1] + b[1]) / 2, b[1] - a[1]) for i, a in enumerate(flaps) for b in flaps[i + 1 :]
             if FLAP_SEPARATION_M[0] < np.linalg.norm(b[1] - a[1]) < FLAP_SEPARATION_M[1]
             and np.linalg.norm((a[1] + b[1]) / 2 - TOOL_XY) < TOOL_MAX_OFFSET_M]  # fmt: skip
    if sticks:
        score, centre, deg, length, width = max(sticks, key=lambda f: f[0])
        how = "stick"
    elif pairs:  # the stick's box is near square when the handle hides the flange: the two flange ends give the axis
        score, centre, axis = max(pairs, key=lambda f: f[0])
        score, deg, length, width = score / 2, float(np.degrees(np.arctan2(axis[1], axis[0]))), float(np.linalg.norm(axis)), 0.0
        how = "the two flange ends"
    elif singles := [(sc, c - np.asarray(TOOL_XY)) for sc, c in flaps
                     if FLAP_SEPARATION_M[0] / 2 < np.linalg.norm(c - np.asarray(TOOL_XY)) < FLAP_SEPARATION_M[1] / 2]:
        # one flange end (the other blends into the handle): the axis runs from the fixed holder centre to it
        score, axis = max(singles, key=lambda f: f[0])
        centre = np.asarray(TOOL_XY, float)
        deg, length, width = float(np.degrees(np.arctan2(axis[1], axis[0]))), 2 * float(np.linalg.norm(axis)), 0.0
        how = "one flange end and the holder centre"
    elif merged:
        score, centre, deg, length, width = max(merged, key=lambda f: f[0])
        how = "stick + holder merged: the stick lies along the holder"
    else:
        raise SystemExit("tool stick not found in the holder view (SAM 3 box near TOOL_XY with the flange's size)")
    deg = (deg + 90.0) % 180.0 - 90.0
    vis, (h, w) = image.copy(), image.shape[:2]
    centre3d = np.array([centre[0], centre[1], TOOL_FLANGE_TOP_Z])
    half = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0]) * min(length, ARROW_MAX_M) / 2
    uv = project(camera_pose, intrinsics, centre3d)
    if uv is not None and np.all(np.isfinite(uv)) and 0 <= uv[0] < w and 0 <= uv[1] < h:  # cosmetics: never stop
        c = (int(round(uv[0])), int(round(uv[1])))
        for end in (project(camera_pose, intrinsics, centre3d + s * half) for s in (1, -1)):  # double arrow: an axis
            if end is not None and np.all(np.isfinite(end)):
                end = tuple(int(round(v)) for v in np.clip(end, -1e5, 1e5))
                ok, p0, p1 = cv2.clipLine((0, 0, w, h), c, end)
                if ok:
                    cv2.arrowedLine(vis, p0, p1, (0, 0, 255), 3, cv2.LINE_AA, tipLength=0.25)
        org = (min(c[0] + 14, w - 150), max(c[1] - 56, 24))  # above the arrowheads, which reach ~50 px from the centre
        for colour, thickness in (((0, 0, 0), 5), ((0, 0, 255), 2)):
            cv2.putText(vis, f"{deg:+.1f} deg", org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, thickness, cv2.LINE_AA)
    if out_dir is not None:  # test_locate.py in the scratch dir calls this without an out_dir
        cv2.imwrite(str(out_dir / "tool_view_found.png"), vis)
    dashboard.image("step/tool_view", vis)
    dashboard.phase("tool", f"stick seen at {np.round(centre * 1000, 1).tolist()} mm, long axis {deg:.1f} deg "
                    f"(box {length * 1000:.0f} x {width * 1000:.0f} mm, {how}, SAM {score:.2f}); grasp at the holder "
                    "centre")  # fmt: skip
    return np.array(TOOL_XY), deg


def oval_fits(contours, predicted, mm_per_px, expected=None):
    """[(centre px, (minor, major) mm, major-axis angle deg)] of the contours that look like the oval hole: size,
    shape, within HOLE_SEARCH_PX of `predicted`, and each axis within OVAL_SIZE_TOL of `expected` (minor, major) mm."""
    found = []
    for contour in contours:
        area = cv2.contourArea(contour) * mm_per_px**2
        if not OVAL_AREA_MM2[0] < area < OVAL_AREA_MM2[1] or len(contour) < 5:
            continue
        (cx, cy), (w, h), angle = cv2.fitEllipse(contour)
        minor, major = sorted((w * mm_per_px, h * mm_per_px))
        if not OVAL_MIN_ASPECT <= major / minor <= OVAL_MAX_ASPECT:
            continue
        if expected is not None and any(abs(m / e - 1) > OVAL_SIZE_TOL for m, e in zip((minor, major), expected)):
            continue
        if np.hypot(cx - predicted[0], cy - predicted[1]) >= HOLE_SEARCH_PX:
            continue
        major_angle = angle + 90.0 if h > w else angle  # fitEllipse: `angle` is the direction of the w axis
        found.append((np.array([cx, cy]), (minor, major), major_angle))
    return found


def find_oval(image, predicted, mm_per_px, expected=None):
    """(centre px, (minor, major) mm, major-axis angle deg in the image) of the oval hole nearest `predicted`: SAM 3
    "hole" masks (0.95 on holes 1 and 3; no colour or brightness thresholds: hole 1 shows the bright floor, hole 3 is
    dark), filtered by size and shape (oval_fits). No single mask fits: the masks near the prediction merged (their
    convex hull), for a hole that something below it splits in two (run 48: a cable across hole 1)."""
    from robot_imitation_glue.ur5station.plugs import plug_sam3

    contours = []
    for mask, _ in plug_sam3.masks(image, HOLE_PROMPT, HOLE_MIN_SCORE):
        cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cs:
            contours.append(max(cs, key=cv2.contourArea))
    return pick_oval(contours, predicted, mm_per_px, expected)


def pick_oval(contours, predicted, mm_per_px, expected=None):
    """find_oval's choice among the contours (see there)."""
    found = oval_fits(contours, predicted, mm_per_px, expected)
    if not found and len(contours) > 1:
        near = [c for c in contours if np.hypot(*(c.reshape(-1, 2).mean(0) - predicted)) < HOLE_SEARCH_PX]
        for i in range(len(near)):
            for j in range(i + 1, len(near)):
                found += oval_fits([cv2.convexHull(np.vstack([near[i], near[j]]))], predicted, mm_per_px, expected)
    return min(found, key=lambda f: float(np.hypot(*(f[0] - predicted)))) if found else None


def find_round(image, predicted, mm_per_px, hole_radius):
    """Centre px of the round hole nearest `predicted`: SAM 3 "hole" masks of about the hole's area, nearly round.
    The circle fit missed a dirty hole 4 under a bare bulb and twice took a ring edge 8-9 mm off; on 53 saved checks
    SAM 3 found 53, within 0.25 mm (median) of the circle fit where both agreed (2026-12-12)."""
    from robot_imitation_glue.ur5station.plugs import plug_sam3

    nominal = np.pi * (hole_radius * 1000.0) ** 2
    found = []
    for mask, _ in plug_sam3.masks(image, HOLE_PROMPT, HOLE_MIN_SCORE):
        cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        contour = max(cs, key=cv2.contourArea)
        if len(contour) < 5:
            continue
        area = cv2.contourArea(contour) * mm_per_px**2
        (cx, cy), (w, h), _ = cv2.fitEllipse(contour)
        round_enough = max(w, h) / min(w, h) <= ROUND_MAX_ASPECT
        if ROUND_AREA_RATIO[0] * nominal < area < ROUND_AREA_RATIO[1] * nominal and round_enough:
            found.append(np.array([cx, cy]))
    found = [f for f in found if np.hypot(*(f - predicted)) < HOLE_SEARCH_PX]
    return min(found, key=lambda f: float(np.hypot(*(f - predicted)))) if found else None


def check_hole(image, camera_pose, intrinsics, hole_pose, oval=False, hole_radius=HOLE_RADIUS_M, oval_mm=None):
    """The hole's pose moved to the hole found nearest to the predicted one (round: 20 mm circle; oval: dark ellipse);
    SystemExit if not found or further than HOLE_MAX_CORRECTION_M. Returns (corrected pose, offset in base, vis,
    major axis in base or None)."""
    normal, centre = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2]), hole_pose[:3, 3]
    in_camera = np.linalg.inv(camera_pose) @ np.r_[centre, 1.0]
    predicted = (intrinsics @ in_camera[:3])[:2] / in_camera[2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    vis = image.copy()
    cv2.drawMarker(vis, (int(predicted[0]), int(predicted[1])), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    major_axis = None
    if oval:
        mm_per_px = in_camera[2] / intrinsics[0, 0] * 1000.0
        hit = find_oval(image, predicted, mm_per_px, oval_mm)
        if hit is None:
            size = f" of {oval_mm[0]:.0f} x {oval_mm[1]:.0f} mm" if oval_mm else ""
            raise SystemExit(f"hole check: no oval hole{size} near the predicted hole; stopped with the plug held")
        px, (minor, major), angle = hit
        a = np.radians(angle)
        tip = px + 30.0 * np.array([np.cos(a), np.sin(a)])
        p0, p1 = (back_project(camera_pose, intrinsics, q, centre, normal) for q in (px, tip))
        major_axis = (p1 - p0) / np.linalg.norm(p1 - p0)
        cv2.ellipse(vis, (int(px[0]), int(px[1])), (int(major / mm_per_px / 2), int(minor / mm_per_px / 2)), angle, 0,
                    360, (0, 0, 255), 2)  # fmt: skip
        print(f"[hole check] oval {minor:.1f} x {major:.1f} mm")
    else:
        radius = hole_radius * intrinsics[0, 0] / in_camera[2]
        mm_per_px = in_camera[2] / intrinsics[0, 0] * 1000.0
        px = find_round(image, predicted, mm_per_px, hole_radius)
        if px is not None:
            cv2.circle(vis, (int(px[0]), int(px[1])), int(radius), (0, 0, 255), 2)
        else:  # SAM 3 found nothing: the old circle fit
            blurred = cv2.medianBlur(gray, 5)
            half = int(HOLE_SEARCH_PX + 1.5 * radius)
            x0, y0 = max(0, int(predicted[0]) - half), max(0, int(predicted[1]) - half)
            roi = blurred[y0 : int(predicted[1]) + half, x0 : int(predicted[0]) + half]
            circles = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT, dp=1, minDist=radius, param1=80, param2=20,
                                       minRadius=int(radius * 0.8), maxRadius=int(radius * 1.25))  # fmt: skip
            if circles is None:
                raise SystemExit(f"hole check: no {2 * hole_radius * 1000:.0f} mm hole near the predicted hole; stopped")
            circles = circles[0] + [x0, y0, 0]
            best = min(circles, key=lambda c: float(np.hypot(*(c[:2] - predicted))))
            if np.hypot(*(best[:2] - predicted)) > HOLE_SEARCH_PX:
                raise SystemExit(f"hole check: no {2 * hole_radius * 1000:.0f} mm hole near the predicted hole; stopped")
            px = best[:2]
            cv2.circle(vis, (int(best[0]), int(best[1])), int(best[2]), (255, 0, 0), 2)
            print("[hole check] SAM 3 found no round hole; circle fit used")
    found = back_project(camera_pose, intrinsics, px, centre, normal)
    offset = found - centre
    dashboard.image("robot/wrist", vis)
    if np.linalg.norm(offset) > HOLE_MAX_CORRECTION_M:
        raise SystemExit(f"hole check: the hole is {np.linalg.norm(offset) * 1000:.1f} mm from the tag's prediction; "
                         "stopped")  # fmt: skip
    corrected = np.array(hole_pose, float)
    corrected[:3, 3] = found
    return corrected, offset, vis, major_axis


def align_yaw(pose, axis):
    """`pose` turned about its own z so its y axis lies along +-`axis` (the smaller turn): an oval plug, grasped across
    its minor axis, has its major axis along tool y."""
    z = pose[:3, 2]
    target_y = axis - (axis @ z) * z
    target_y /= np.linalg.norm(target_y)
    y = pose[:3, 1]
    if y @ target_y < 0:
        target_y = -target_y
    turned = np.array(pose, float)
    turned[:3, 1] = target_y
    turned[:3, 0] = np.cross(target_y, z)
    return turned


def tool_pose(ur_left, z_tips, xy, long_deg):
    a = np.radians(long_deg)
    current = ur_left.get_tcp_pose()[:3, :3]
    rot = min((grasp_planning.tool_rotation([s * np.cos(a), s * np.sin(a)], "x") for s in (1, -1)),
              key=lambda r: grasp_planning.rotation_angle(current, r))  # fmt: skip
    return grasp_planning.tcp_pose(rot, xy, z_tips + tcp.FLANGE_TO_FINGERTIPS_M)


PlugLost = grasp_plug.PlugLost  # defined there: this module runs as __main__ (white run 26)


# a white plug against the sheet: "grommet" (grasp_plug) finds nothing; this scores 0.41-0.56 on held plugs in the
# hole-check photos and nothing on the empty one (2026-12-10, 8 runs)
HELD_PROMPT_WHITE = "white round cap"
GRIPPER_LOG_HZ = 10.0  # gripper width + object flag through the run (gripper_log.npz), for a later drop watcher


def log_gripper(gripper, stop):
    """Thread: (t, width m, URCap OBJ 0-3) at GRIPPER_LOG_HZ until `stop` is set, plus every phase with its time.
    Returns (samples, phases), filled while it runs. OBJ: 1/2 = stopped on an object, 3 = at the target, no object."""
    samples: list[tuple[float, float, int]] = []
    phases: list[tuple[float, str]] = []
    listener = lambda t, name, detail: phases.append((t, f"{name}: {detail}"))  # noqa: E731
    dashboard.phase_listeners.append(listener)

    def run():
        while not stop.is_set():
            try:
                obj = int(gripper._communicate("GET OBJ").split()[1])
                samples.append((time.time(), float(gripper.get_current_width()), obj))
            except Exception:  # a missed sample must never stop the run
                pass
            stop.wait(1 / GRIPPER_LOG_HZ)
        dashboard.phase_listeners.remove(listener)  # the next run in this process logs its own phases

    threading.Thread(target=run, name="gripper width log", daemon=True).start()
    return samples, phases


def save_gripper_log(path, samples, phases):
    arr = np.array(samples, float).reshape(-1, 3)
    np.savez(path, t=arr[:, 0], width_m=arr[:, 1], obj=arr[:, 2].astype(int),
             phase_t=np.array([t for t, _ in phases], float), phase=np.array([x for _, x in phases], str))  # fmt: skip


LOST_PLUG_RETRIES = 0  # a lost plug: back to the tray for another this many times (0: no limit, Raman 2026-12-12)


BLACK_TYPES = ("big_round_black", "big_oval_black", "small_oval_black")
# lost check: a plug-sized SAM 3 mask between the fingertips at this low score (held black plugs >= 0.12 under changing
# light, the big oval down to 0.12 < the hold vote's 0.2; empty fingers never give such a mask: 0.00), 2026-12-15
LOST_SAM3_THRESHOLD = 0.08
# white: "white round cap" mask between the fingertips; held >= 0.053 (a blue LED panel beside the gripper), empty <= 0.018
# (225 frames at the white grip width); the pale-pixel test called 28 empty frames held (bright tray edge, lamps)
WHITE_LOST_SAM3_THRESHOLD = 0.035


def still_held(image, plug_type):
    """True if the plug sits between the fingertips in a wrist image (any arm pose: the fingers are rigid to the
    camera). Black plugs: SAM 3 between the fingertips, the hold vote's camera check (a fixed dark threshold dropped two
    held plugs after the robot move and called empty fingers held in dim light; SAM 3 made no error on 262 held and 201
    empty frames under changing light, 2026-12-15, ~/volvo_scratch/hold_rec_20261215_*); white: SAM 3 "white round cap";
    other types return True (not validated in this view)."""
    if plug_type in BLACK_TYPES:
        return bool(grasp_plug.plug_in_gripper(image, "black", threshold=LOST_SAM3_THRESHOLD))
    if plug_type != "white":
        return True
    from robot_imitation_glue.ur5station.plugs import plug_sam3

    x0, y0, x1, y1 = grasp_plug.HELD_ROI
    for mask, _ in plug_sam3.masks(image[y0:y1, x0:x1], HELD_PROMPT_WHITE, WHITE_LOST_SAM3_THRESHOLD):
        ys, xs = np.nonzero(np.asarray(mask))
        if len(xs) < grasp_plug.HELD_MIN_AREA_PX:
            continue
        if np.hypot(xs.mean() + x0 - grasp_plug.HELD_PLUG_PX[0], ys.mean() + y0 - grasp_plug.HELD_PLUG_PX[1]) <= \
                grasp_plug.HELD_MAX_OFFSET_PX:  # fmt: skip
            return True
    return False


def verify_hole(ur_left, camera, tcp_to_camera, hole_pose, height, out_dir, log, q_ref, oval=False,
                hole_radius=HOLE_RADIUS_M, plug_type=None):
    """Look straight down at the hole the tag predicts, move the hole pose onto the detected circle, hover again.
    PlugLost if the plug is no longer in the fingers (a white plug fell during the moves, run 20261210_193812)."""
    dashboard.phase("hole check", "camera straight above the predicted hole")
    image, camera_pose = look_down(ur_left, camera, tcp_to_camera, hole_pose[:3, 3], HOLE_VIEW_HEIGHT_M, "hole_check",
                                   out_dir, q_ref)  # fmt: skip
    if plug_type is not None and not still_held(image, plug_type):
        raise PlugLost("the plug is no longer between the fingertips (hole check photo)")
    corrected, offset, vis, major_axis = check_hole(image, camera_pose, camera.intrinsics_matrix(), hole_pose, oval,
                                                     hole_radius, OVAL_HOLE_MM.get(plug_type))  # fmt: skip
    cv2.imwrite(str(out_dir / "hole_check_found.png"), vis)
    dashboard.image("step/hole_check_found", vis)
    log["hole_check"] = {"offset_m": offset.tolist(), "corrected_hole_pose_in_base": corrected.tolist(),
                         "major_axis": None if major_axis is None else major_axis.tolist()}  # fmt: skip
    dashboard.phase("hole check", f"hole found {np.linalg.norm(offset) * 1000:.1f} mm from the tag's prediction "
                    f"({np.round(offset * 1000, 1).tolist()} mm); hover again")  # fmt: skip
    hover = sheet_holes.hover_pose(corrected, tcp.fingertips(ur_left.get_tcp_pose()), height)
    if major_axis is not None:
        hover = align_yaw(hover, major_axis)
        dashboard.phase("hole check", "gripper turned so the plug's major axis lies along the hole's")
    approach(ur_left, tcp.flange(hover), q_ref, clearance=0.05)
    return corrected


AFTER_DROP_TYPES = ("white",)  # the black recipes are locked (Raman 2026-12-12)
AFTER_DROP_HOLE_MM = 4.0  # an empty hole found this close to where it should be: the plug is not on it


def hole_still_empty(ur_left, camera, tcp_to_camera, hole_pose, q_ref, out_dir, log, hole_radius):
    """After the drop: the camera straight above the hole; True if the empty round hole is still visible there."""
    dashboard.phase("drop", "camera straight above the hole: is the plug on it?")
    image, camera_pose = look_down(ur_left, camera, tcp_to_camera, hole_pose[:3, 3], CHECK_VIEW_HEIGHT_M, "after_drop",
                                   out_dir, q_ref)  # fmt: skip
    intrinsics = np.asarray(camera.intrinsics_matrix())
    in_camera = np.linalg.inv(camera_pose) @ np.r_[hole_pose[:3, 3], 1.0]
    predicted = (intrinsics @ in_camera[:3])[:2] / in_camera[2]
    mm_per_px = in_camera[2] / intrinsics[0, 0] * 1000.0
    hit = find_round(image, predicted, mm_per_px, hole_radius)
    off_mm = None if hit is None else float(np.hypot(*(hit - predicted)) * mm_per_px)
    log["after_drop"] = {"empty_hole_mm": off_mm}
    return off_mm is not None and off_mm <= AFTER_DROP_HOLE_MM


def drop_plug(ur_left, gripper, hole_pose, log):
    dashboard.phase("drop", f"down to {DROP_HEIGHT_M * 1000:.0f} mm above the sheet")
    hover = ur_left.get_tcp_pose()
    tips = tcp.fingertips(hover)
    above = sheet_holes.height_above_hole(hole_pose, tips[:3, 3])
    target = tcp.flange(along_normal(tips, hole_pose, DROP_HEIGHT_M - above))
    why, peak = None, 0.0
    if above > DROP_HEIGHT_M + SLOW_LAST_M:
        slow_from = tcp.flange(along_normal(tips, hole_pose, DROP_HEIGHT_M + SLOW_LAST_M - above))
        why, peak = guarded_linear(ur_left, slow_from, LINEAR_SPEED, DROP_MAX_N)
    if why is None:
        why, last = guarded_linear(ur_left, target, DROP_SPEED, DROP_MAX_N)
        peak = max(peak, last)
    height = sheet_holes.height_above_hole(hole_pose, tcp.fingertips(ur_left.get_tcp_pose())[:3, 3])
    dashboard.phase("drop", f"{why or 'at drop height'}, fingertips {height * 1000:.1f} mm above the sheet; open")
    gripper_to(gripper, DROP_OPEN_M)
    global holding
    holding = None
    gentle_transits(ur_left, False)
    time.sleep(0.5)
    log["drop"] = {"stop": why, "peak_n": peak, "fingertips_above_sheet_m": height}
    ur_left.move_linear_to_tcp_pose(hover, linear_speed=free_speed()).wait()


def grasp_tool(ur_left, gripper, reader, camera, tcp_to_camera, out_dir, log):
    """Find the stick with the camera, grasp it on the flaps, pull it out. Returns (flap z, xy, long-axis deg)."""
    dashboard.phase("tool", "camera straight above the holder")
    image, camera_pose = look_down(ur_left, camera, tcp_to_camera, [*TOOL_XY, TABLE_Z], TOOL_VIEW_HEIGHT_M,
                                   "tool_view", out_dir, Q_HOLDER)  # fmt: skip
    xy, deg = locate_tool(image, camera_pose, camera.intrinsics_matrix(), out_dir)
    log["tool"] = {"xy_m": xy.tolist(), "long_deg": deg}
    dashboard.phase("tool", f"above the stick, pre-close to {TOOL_PRECLOSE_M * 1000:.0f} mm")
    gripper_to(gripper, TOOL_PRECLOSE_M)
    pre = tool_pose(ur_left, TOOL_PRE_Z, xy, deg)
    approach(ur_left, pre, Q_HOLDER)
    t_open = taxel_average(reader)
    dashboard.phase("tool", "descend onto the flaps")
    why, _ = guarded_linear(ur_left, tool_pose(ur_left, TOOL_FLAP_Z + SLOW_LAST_M, xy, deg), FAST_GUARD_SPEED,
                            TOOL_CONTACT_N)  # fmt: skip
    if why is None:  # a touch up there fails the flap height check below
        why, _ = guarded_linear(ur_left, tool_pose(ur_left, TOOL_FLOOR_Z, xy, deg), 0.005, TOOL_CONTACT_N)
    z = ur_left.get_tcp_pose()[2, 3] - tcp.FLANGE_TO_FINGERTIPS_M
    log["tool"].update({"flap_contact": why, "flap_z_m": z, "taxel_open": t_open})
    if why is None or not TOOL_MIN_CONTACT_Z <= z <= TOOL_MAX_CONTACT_Z:
        ur_left.move_linear_to_tcp_pose(pre, linear_speed=LINEAR_SPEED).wait()
        raise SystemExit(
            f"no flap contact where expected ({why}, fingertips at {z * 1000:.1f} mm, flaps expected "
            f"{TOOL_MIN_CONTACT_Z * 1000:.0f}-{TOOL_MAX_CONTACT_Z * 1000:.0f} mm); retracted"
        )
    dashboard.phase("tool", f"flaps at {z * 1000:.1f} mm; lift {TOOL_LIFT_M * 1000:.0f} mm, close on the handle")
    global holding
    holding = "stick"
    here = ur_left.get_tcp_pose()
    here[2, 3] += TOOL_LIFT_M
    ur_left.move_linear_to_tcp_pose(here, linear_speed=0.005).wait()
    gripper.speed = 0.02
    gripper_to(gripper, TOOL_HANDLE_M - TOOL_SQUEEZE_M, force=TOOL_GRIP_N)
    time.sleep(0.5)
    t_closed = taxel_average(reader)
    log["tool"]["taxel_closed"] = t_closed
    dashboard.phase("tool", f"taxel base-0 mean {t_open:.0f} -> {t_closed:.0f}")
    if t_closed - t_open < TOOL_MIN_TAXEL_RISE:
        raise SystemExit("the taxels do not show a grip on the tool: stopped (gripper stays closed)")
    dashboard.phase("tool", f"pull out {TOOL_PULL_M * 1000:.0f} mm")
    out = ur_left.get_tcp_pose()
    out[2, 3] += TOOL_PULL_M
    floor = t_open + TOOL_SLIP_FRACTION * (t_closed - t_open)
    why, peak = guarded_linear(ur_left, out, 0.01, 40.0, taxel_floor=floor, reader=reader)
    log["tool"].update({"pull_stop": why, "pull_peak_n": peak})
    if why:
        raise SystemExit(f"tool pull stopped: {why} (peak {peak:.1f} N)")
    dashboard.phase("tool", f"out, peak {peak:.1f} N")
    return z, xy, deg


def wiggle_pose(start_tips, normal, tip_offset, t, speed, deg, period, t_wiggle=None):
    """Fingertip pose at time t of the wiggle push: the tip (tip_offset along the fingertips' z) moves along -normal
    at `speed`; the fingertips' frame is tilted by `deg` about an axis that turns around the stick once per `period`.
    `t_wiggle`: time since the wiggle started (default t; negative or None before contact = no tilt)."""
    lever = np.array([*TOOL_TIP_OFFSET_XY_M, tip_offset])  # fingertips -> tip
    tip = start_tips[:3, 3] + start_tips[:3, :3] @ lever - normal * speed * t
    tw = max(0.0, t if t_wiggle is None else t_wiggle)
    ramp = min(1.0, tw / (WIGGLE_RAMP_PERIODS * period))
    phase = 2 * np.pi * tw / period
    x, y = start_tips[:3, 0], start_tips[:3, 1]
    axis = np.cos(phase) * x + np.sin(phase) * y
    rot = Rotation.from_rotvec(axis * np.radians(deg) * ramp).as_matrix() @ start_tips[:3, :3]
    pose = np.eye(4)
    pose[:3, :3] = rot
    pose[:3, 3] = tip - rot @ lever
    return pose


def guarded_wiggle(ur_left, start_tips, normal, tip_offset, travel, speed, max_n, deg, period, trace=None, seat=None,
                   wiggle_from_n=PUSH_TOUCH_N, zero=True):
    """The wiggle push with servoL, stopped like guarded_linear. Straight until the tip touches (PUSH_TOUCH_N,
    FORCE_SAMPLES in a row: in the air the wiggle alone gives ~3 N of inertia), then the cone grows over
    WIGGLE_RAMP_PERIODS (Raman 2026-12-10). Depth = the tip's progress along -normal (the flange circles); the cues get
    |F| averaged over the last wiggle period (the wiggle makes |F| ripple). The wiggle starts at `wiggle_from_n`
    (FORCE_SAMPLES in a row; default: the touch). `zero=False` keeps the F/T offset (started in contact, under load)."""
    control, receive = ur_left.rtde_control, ur_left.rtde_receive
    if zero:
        control.zeroFtSensor()
        time.sleep(0.2)
    normal = normal / np.linalg.norm(normal)
    tip0 = start_tips[:3, 3] + start_tips[:3, 2] * tip_offset
    peak, why, over, recent, touching, t_touch = 0.0, None, 0, [], 0, None
    hold_n, progress, held, last = max_n - WIGGLE_HOLD_BELOW_N, 0.0, 0.0, None
    t0 = time.time()
    try:
        while True:
            loop = control.initPeriod()
            t = time.time() - t0
            dt, last = (0.0 if last is None else t - last), t
            # the tip's advance: full speed, slowed to a stop (or a slight back-off) near the hold force once wiggling
            mean_f = float(np.mean([g for u, g in recent if u > t - WIGGLE_HOLD_WINDOW_S] or [0.0]))
            rate = 1.0 if t_touch is None else float(np.clip(WIGGLE_HOLD_GAIN * (hold_n - mean_f), -0.3, 1.0))
            progress += speed * dt * rate
            if rate < 0.2 and t_touch is not None:
                held += dt
                if seat is not None:
                    seat.plateau_on = False
                if held > WIGGLE_HOLD_S:
                    why = f"held {hold_n:.0f} N for {WIGGLE_HOLD_S:.0f} s while wiggling"
                    break
            if progress > travel:
                break
            tw = -1.0 if t_touch is None else t - t_touch
            target = tcp.flange(wiggle_pose(start_tips, normal, tip_offset, progress / speed, speed, deg, period, tw))
            ok = control.servoL([float(v) for v in ur_left._convert_homegeneous_pose_to_rotvec_pose(target)], 0.0, 0.0,
                                WIGGLE_DT, 0.1, 300)  # fmt: skip
            if not ok or not control.isProgramRunning():  # e-stop / protective stop: the control script is gone
                raise SystemExit("robot stopped during the wiggle push (emergency or protective stop): not moving")
            wrench = list(receive.getActualTCPForce())
            f = float(np.linalg.norm(wrench[:3]))
            pose = ur_left.get_tcp_pose()
            tips = tcp.fingertips(pose)
            depth = float((tip0 - (tips[:3, 3] + tips[:3, 2] * tip_offset)) @ normal)
            if trace is not None:
                trace.append((time.time(), f, *pose[:3, 3], *wrench))
            recent = [(u, g) for u, g in recent if u > t - period] + [(t, f)]
            if t_touch is None:
                if seat is not None and depth >= GRACE_M and f < PUSH_TOUCH_N:
                    seat.quiet()
                touching = touching + 1 if f > max(wiggle_from_n, PUSH_TOUCH_N) else 0
                if touching >= FORCE_SAMPLES:
                    t_touch = t
                    dashboard.phase("seat", f"{f:.1f} N: wiggle starts")
            if depth >= GRACE_M:
                peak = max(peak, f)
                over = over + 1 if f > max_n else 0
                if over >= FORCE_SAMPLES:
                    why = f"force {f:.1f} N"
                elif seat is not None and t_touch is not None and t - t_touch > WIGGLE_RAMP_PERIODS * period:
                    why = seat(time.time(), float(np.mean([g for _, g in recent])), depth, raw=f)
                elif seat is not None:  # before the wiggle and during its ramp: the plateau's history, no stop
                    seat.history.append((depth, f if t_touch is None else float(np.mean([g for _, g in recent]))))
                if why:
                    break
            control.waitPeriod(loop)
    finally:
        control.servoStop(0.5)
    return why, peak


def move_direct(ur_left, flange_pose, speed=None):
    """moveL without airo's reachability check (it refused short moves near the sheet on 2026-12-09)."""
    ok = ur_left.rtde_control.moveL([float(v) for v in ur_left._convert_homegeneous_pose_to_rotvec_pose(flange_pose)],
                                    speed or LINEAR_SPEED, 0.1)  # fmt: skip
    if not ok or not ur_left.rtde_control.isProgramRunning():  # e-stop: moveL fails silently (2026-12-11)
        raise SystemExit("robot stopped (emergency or protective stop): not moving")


def ring_points(a, b, step):
    """Points on the ellipse with half axes a, b, about `step` apart along it, in order around it."""
    th = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    pts = np.stack([a * np.cos(th), b * np.sin(th)], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1))])
    n = max(4, int(round(arc[-1] / step)))
    return [pts[int(np.searchsorted(arc, k * arc[-1] / n)) % len(pts)] for k in range(n)]


def push_edges(ur_left, hole_pose, start, rib_axis, log):
    """A ring of straight pushes near the plug's border (ring_points), each up to EDGE_FORCE_N; between them the tip
    lifts to EDGE_START_M above the sheet. `start`: the centre push's start (fingertips, tip PUSH_START_M up)."""
    normal = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    short = rib_axis - (rib_axis @ normal) * normal
    short /= np.linalg.norm(short)
    long = np.cross(short, normal)
    log["edges"] = []
    points = ring_points(EDGE_OFFSETS_M[0], EDGE_OFFSETS_M[1], EDGE_STEP_M)
    for k, (u, v) in enumerate(points):
        name = f"{k + 1}/{len(points)}"
        above = np.array(start, float)
        above[:3, 3] += long * u + short * v
        low = along_normal(above, hole_pose, -(PUSH_START_M - EDGE_START_M))
        high = along_normal(above, hole_pose, -(PUSH_START_M - EDGE_LIFT_M))
        move_direct(ur_left, tcp.flange(above if k == 0 else high))
        move_direct(ur_left, tcp.flange(low))
        end = tcp.flange(along_normal(low, hole_pose, -PUSH_MAX_TRAVEL_M))
        why, peak = guarded_linear(ur_left, end, PUSH_SPEED, EDGE_FORCE_N)
        tip = sheet_holes.height_above_hole(hole_pose, tcp.fingertips(ur_left.get_tcp_pose())[:3, 3]) \
            - TOOL_TIP_BELOW_FINGERTIPS_M  # fmt: skip
        dashboard.phase("seat", f"edge {name}: {why or 'travel limit'}, tip at {tip * 1000:.1f} mm, peak {peak:.1f} N")
        log["edges"].append({"edge": name, "xy_m": [float(u), float(v)], "stop": why, "peak_n": peak,
                             "tip_above_sheet_m": tip})  # fmt: skip
        move_direct(ur_left, tcp.flange(high))
    move_direct(ur_left, tcp.flange(along_normal(start, hole_pose, 0.0)))


def push_sides(ur_left, hole_pose, start, rib_axis, log, seat_force, wiggle, offset=SIDE_OFFSET_M,
               from_n=WIGGLE_FROM_N_RIB):
    """The centre push's wiggle push (to WIGGLE_FROM_N_RIB straight, then the wiggle and the hold) at both ends of the
    rubber bar, SIDE_OFFSET_M from the centre along the short axis; up to EDGE_LIFT_M between them. `wiggle` None: a
    straight push to `seat_force` instead (--sides-mm)."""
    normal = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    short = rib_axis - (rib_axis @ normal) * normal
    short /= np.linalg.norm(short)
    tip_offset = TOOL_TIP_BELOW_FINGERTIPS_M
    log["sides"] = []
    for name, sign in (("bar end +", 1.0), ("bar end -", -1.0)):
        above = np.array(start, float)
        above[:3, 3] += short * sign * offset
        low = along_normal(above, hole_pose, -(PUSH_START_M - EDGE_START_M))
        high = along_normal(above, hole_pose, -(PUSH_START_M - EDGE_LIFT_M))
        move_direct(ur_left, tcp.flange(high))
        move_direct(ur_left, tcp.flange(low))
        if wiggle is None:
            end = tcp.flange(along_normal(low, hole_pose, -PUSH_MAX_TRAVEL_M))
            why, peak = guarded_linear(ur_left, end, PUSH_SPEED, seat_force)
        else:
            why, peak = guarded_wiggle(ur_left, low, normal, tip_offset, PUSH_MAX_TRAVEL_M, PUSH_SPEED, seat_force,
                                       wiggle[0], wiggle[1], wiggle_from_n=from_n)  # fmt: skip
        tip = sheet_holes.height_above_hole(hole_pose, tcp.fingertips(ur_left.get_tcp_pose())[:3, 3]) - tip_offset
        dashboard.phase("seat", f"{name}: {why or 'travel limit'}, tip at {tip * 1000:.1f} mm, peak {peak:.1f} N")
        log["sides"].append({"side": name, "stop": why, "peak_n": peak, "tip_above_sheet_m": tip})
        move_direct(ur_left, tcp.flange(high))
    move_direct(ur_left, tcp.flange(start))


BAR_PROMPT, BAR_MIN_SCORE, BAR_CROP_PX, BAR_ZOOM = "opening", 0.4, 70, 3
BAR_HALF_SEPARATION_M = (0.005, 0.014)  # centres of the two half-openings either side of the bar (~8-10 mm apart)
BAR_MAX_CENTRE_OFFSET_M = 0.008  # their midpoint from the hole centre
BAR_HALF_AREA_RATIO, BAR_HALF_MAX_OVERLAP = (0.6, 1.6), 0.1


def bar_axis(ur_left, camera, tcp_to_camera, hole_pose, q_hole, out_dir, log):
    """After the drop, no tool: the camera straight above the plug; SAM 3 "opening" finds the two half-openings either
    side of the rubber bar; the bar runs square to the line between their centres (on the hole plane). Returns the
    bar direction (unit, base) or None (Raman 2026-12-11: the slot set from the hole's axis missed the bar)."""
    from robot_imitation_glue.ur5station.plugs import plug_sam3

    image, camera_pose = look_down(ur_left, camera, tcp_to_camera, hole_pose[:3, 3], CHECK_VIEW_HEIGHT_M, "bar_view",
                                   out_dir, q_hole)  # fmt: skip
    intrinsics = camera.intrinsics_matrix()
    centre_cam = np.linalg.inv(camera_pose) @ np.array([*hole_pose[:3, 3], 1.0])
    u, v = (intrinsics @ centre_cam[:3])[:2] / centre_cam[2]
    x0, y0 = max(int(u) - BAR_CROP_PX, 0), max(int(v) - BAR_CROP_PX, 0)
    crop = image[y0 : int(v) + BAR_CROP_PX, x0 : int(u) + BAR_CROP_PX]
    crop = cv2.resize(crop, None, fx=BAR_ZOOM, fy=BAR_ZOOM, interpolation=cv2.INTER_CUBIC)
    normal = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    found = []
    for mask, score in plug_sam3.masks(crop, BAR_PROMPT, BAR_MIN_SCORE):
        ys, xs = np.nonzero(mask)
        if len(xs):
            uv = np.array([xs.mean() / BAR_ZOOM + x0, ys.mean() / BAR_ZOOM + y0])
            found.append((float(score), back_project(camera_pose, intrinsics, uv, hole_pose[:3, 3], normal), uv,
                          mask > 0))  # fmt: skip
    pairs = []
    for i, (sa, a, ua, ma) in enumerate(found):
        for sb, b, ub, mb in found[i + 1 :]:
            # the two halves: similar size, apart (the whole opening holds both; its centre lies on the bar, 2026-12-11)
            area_ratio = ma.sum() / max(mb.sum(), 1)
            overlap = (ma & mb).sum() / max(min(ma.sum(), mb.sum()), 1)
            if not (BAR_HALF_AREA_RATIO[0] < area_ratio < BAR_HALF_AREA_RATIO[1]) or overlap > BAR_HALF_MAX_OVERLAP:
                continue
            gap = float(np.linalg.norm(b - a))
            if (BAR_HALF_SEPARATION_M[0] < gap < BAR_HALF_SEPARATION_M[1]
                    and np.linalg.norm((a + b) / 2 - hole_pose[:3, 3]) < BAR_MAX_CENTRE_OFFSET_M):  # fmt: skip
                pairs.append((sa + sb, a, b, ua, ub))
    if not pairs:
        dashboard.phase("seat", f"bar check: no pair of half-openings ({len(found)} masks): the hole's axis is used")
        log["bar"] = {"found": False, "masks": len(found)}
        return None
    score, a, b, ua, ub = max(pairs, key=lambda q: q[0])
    across = (b - a) - ((b - a) @ normal) * normal
    bar = np.cross(normal, across / np.linalg.norm(across))
    marked = image.copy()
    for q in (ua, ub):
        cv2.circle(marked, (int(q[0]), int(q[1])), 4, (0, 255, 0), -1)
    cv2.imwrite(str(out_dir / "bar_view_found.png"), marked)
    log["bar"] = {"found": True, "score": score / 2, "axis": bar.tolist(), "half_separation_m": float(np.linalg.norm(b - a))}
    return bar


def look_plug(ur_left, camera, tcp_to_camera, hole_pose, q_hole, out_dir, log, plug_type="white", major_axis=None):
    """After the drop: plug_pose's two oblique views from the hole's hover joints. Returns its summary if usable, else
    None (the push then aims at the hole, as before)."""
    from robot_imitation_glue.ur5station.plugs import plug_pose

    dashboard.phase("plug pose", "two oblique views of the dropped plug")
    ur_left.move_to_joint_configuration(q_hole, joint_speed=transit_speed()).wait()
    result = plug_pose.look(ur_left, camera, tcp_to_camera, hole_pose, q_hole, out_dir, plug_type, major_axis)
    log["plug_pose"] = result
    why = result.get("error") or plug_pose.usable(result)
    if why:
        dashboard.phase("plug pose", f"not used ({why}): push along the hole's normal")
        return None
    dashboard.phase("plug pose", f"tilt {result['tilt_deg']:.1f} deg (about hole x {result['tilt_xy_deg'][0]:.1f}, "
                    f"y {result['tilt_xy_deg'][1]:.1f}), head {np.round(result['offset_hole_xy_mm'], 1).tolist()} mm "
                    f"off the hole axis, {result['height_mm']:.1f} mm up, fit {result['rms_px']:.1f} px")  # fmt: skip
    return result


def align_push(ur_left, hole_pose, start, seat_force, reader, out_dir, log, aim=None, wiggle=None, then_manual=False):
    """The push distilled from the manual hole 2 run (2026-12-10): touch along the hole normal, then the align servo
    push (manual_push._align): the tool turns about its tip onto the reaction force (the plug's own axis) and back
    toward the hole normal as it goes in, until `seat_force`. A stick turning in the grip (the sensitive taxel pair
    ALIGN_GRIP_DROP below its pre-touch level under ALIGN_GRIP_MAX_N) backs off, levels and retries once. Ends backed
    off and level at `start`."""
    from robot_imitation_glue.ur5station.plugs import manual_push

    lever = np.array([*TOOL_TIP_OFFSET_XY_M, TOOL_TIP_BELOW_FINGERTIPS_M])
    n = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    trace, tries = [], []
    staged = aim is not None or wiggle is not None  # along the plug to ALIGN_TILT_AT_N, level, then the last stage
    dashboard.phase("seat", f"align push: touch, then follow the plug's axis at {ALIGN_PUSH_SPEED * 1000:.0f} mm/s "
                    f"until {seat_force:.0f} N")  # fmt: skip
    with FingerRecorder(reader) as recorder:
        time.sleep(1.0)
        ref = float(np.mean([m[:2].mean() for m in recorder.matrix[-10:]])) if recorder.matrix else None

        def grip_turning(f):
            if ref is None or not recorder.matrix or f > ALIGN_GRIP_MAX_N or f < PUSH_TOUCH_N:
                return None
            now = float(np.mean([m[:2].mean() for m in recorder.matrix[-3:]]))
            return "stick turning in the grip (taxels)" if now < ref - ALIGN_GRIP_DROP else None

        for attempt in range(2):
            # the touch along `aim`'s normal (the plug's, from plug_pose; else the hole's)
            touch = tcp.flange(along_normal(tcp.fingertips(ur_left.get_tcp_pose()), hole_pose if aim is None else aim,
                                            -PUSH_MAX_TRAVEL_M))  # fmt: skip
            why, _ = guarded_linear(ur_left, touch, PUSH_SPEED, ALIGN_TOUCH_N, trace=trace)
            tips = tcp.fingertips(ur_left.get_tcp_pose())
            first = sheet_holes.height_above_hole(hole_pose, tips[:3, 3] + tips[:3, :3] @ lever)
            if why is None:
                raise SystemExit("align push: no touch within the travel limit; stopped (tool in hand)")
            # 1. along the plug's axis (follow the reaction, no pull to the hole) to the seat force
            # (with a plug_pose aim only to ALIGN_TILT_AT_N: in run 22 the plug barely moved along its own axis at 65 N)
            why, peak, note = manual_push._align(ur_left, tips, lever, n, ALIGN_PUSH_TRAVEL_M,
                                                 ALIGN_TILT_AT_N if staged else seat_force,
                                                 0.0 if aim is not None else 1.0, trace, speed=ALIGN_PUSH_SPEED,
                                                 stop=grip_turning if ALIGN_GRIP_CHECK else None)  # fmt: skip
            tips = tcp.fingertips(ur_left.get_tcp_pose())
            tilt = np.degrees(np.arccos(np.clip(-tips[:3, 2] @ n, -1, 1)))
            if staged and why is not None and why.startswith("force"):
                lp = 0.0
                if tilt > ALIGN_LEVEL_FROM_DEG:
                    # 2. level to the hole normal holding that force (Raman: approach along the plug, then at a
                    # certain force tilt toward the hole normal)
                    lw, lp, ln = manual_push._level(ur_left, tips, lever, n, ALIGN_TILT_AT_N, seat_force + 5.0,
                                                    trace)  # fmt: skip
                    dashboard.phase("seat", f"align push: {note}; then {ln} ({lw})")
                    tips = tcp.fingertips(ur_left.get_tcp_pose())
                if wiggle is not None:  # 3. along the hole normal with the cone wiggle (ovals), from where it is
                    dashboard.phase("seat", f"align push: cone wiggle {wiggle[0]:.0f} deg / {wiggle[1]:.1f} s to "
                                    f"{seat_force:.0f} N")  # fmt: skip
                    why, p2 = guarded_wiggle(ur_left, tips, n, TOOL_TIP_BELOW_FINGERTIPS_M, ALIGN_FINAL_TRAVEL_M,
                                             PUSH_SPEED, seat_force, wiggle[0], wiggle[1], trace=trace, zero=False)
                    note = f"wiggle {wiggle[0]:.0f} deg"
                else:  # 3. straight along the hole normal to the seat force
                    why, p2, note = manual_push._align(ur_left, tips, lever, n, ALIGN_FINAL_TRAVEL_M, seat_force,
                                                       1.0, trace, speed=ALIGN_PUSH_SPEED, kp=0.0)  # fmt: skip
                peak = max(peak, lp, p2)
            tips = tcp.fingertips(ur_left.get_tcp_pose())
            end = sheet_holes.height_above_hole(hole_pose, tips[:3, 3] + tips[:3, :3] @ lever)
            tries.append({"stop": why, "peak_n": peak, "note": note, "touch_tip_mm": first * 1000, "end_tip_mm": end * 1000})
            dashboard.phase("seat", f"align push: {why or 'travel limit'}: touched at {first * 1000:.1f} mm, tip at "
                            f"{end * 1000:.1f} mm, {note}, peak {peak:.1f} N")  # fmt: skip
            back = np.array(tips)
            back[:3, 3] -= tips[:3, 2] * ALIGN_BACK_OFF_M  # off the plug along the tool (never force-stopped)
            move_direct(ur_left, tcp.flange(back), PUSH_SPEED * 3)
            level = np.array(start)
            level[:3, 3] = back[:3, 3] + (back[:3, :3] - start[:3, :3]) @ lever  # same tip, tool along the normal
            move_direct(ur_left, tcp.flange(level), LINEAR_SPEED)
            if why is None or not why.startswith("stick turning"):
                break
        time.sleep(0.5)
    recorder.save(out_dir / "push_sensors.npz", trace)
    log["push"] = {"mode": "align", "tries": tries, "trace_t_f_xyz": trace}
    move_direct(ur_left, tcp.flange(start), LINEAR_SPEED)
    if not then_manual and not (tries[-1]["stop"] or "").startswith(("force", "held")):
        raise SystemExit(f"align push ended without the seat force ({tries[-1]['stop']}): stopped (tool in hand)")


FINISH_SIDE_MM, FINISH_PRESS_N, FINISH_FINAL_N, FINISH_CONE_DEG = 4.0, 60.0, 68.0, 10.0
FINISH_CONE_FROM_N = 40.0  # --finish-sides: straight to this, then the cone (Raman: same speed as the central push)


def finish_script(hole_pose, rib_axis):
    """The finish Raman approved on the big oval (2026-12-10, manual): at FINISH_SIDE_MM along the short axis (the
    rubber bar, `rib_axis`; else hole x) on both sides: press to FINISH_PRESS_N, a FINISH_CONE_DEG cone about the tip
    (12 tilt steps), level, press to FINISH_FINAL_N, lift. manual_push commands (hole frame, mm/deg)."""
    axis = np.asarray(rib_axis if rib_axis is not None else hole_pose[:3, 0], float)
    sx, sy = float(axis @ hole_pose[:3, 0]), float(axis @ hole_pose[:3, 1])
    sx, sy = sx / np.hypot(sx, sy), sy / np.hypot(sx, sy)
    ring = [np.radians(a) for a in range(0, 361, 30)]
    pts = [(FINISH_CONE_DEG * np.cos(a), FINISH_CONE_DEG * np.sin(a)) for a in ring]
    cone = [f"tilt {FINISH_CONE_DEG / 2:.2f} 0", f"tilt {FINISH_CONE_DEG / 2:.2f} 0"]
    cone += [f"tilt {b[0] - a[0]:.2f} {b[1] - a[1]:.2f}" for a, b in zip(pts, pts[1:])]
    down = ["down 10 60"] * 5 + ["down 6 60"]

    def side(k):
        return [f"shift {k * sx * FINISH_SIDE_MM:.2f} {k * sy * FINISH_SIDE_MM:.2f}", *down, *cone, "level",
                f"down 4 {FINISH_FINAL_N:.0f}", *["up 10"] * 5]  # fmt: skip

    back = [f"shift {-sx * FINISH_SIDE_MM:.2f} {-sy * FINISH_SIDE_MM:.2f}"] * 2  # -4 mm in two (the shift limit)
    return [*side(1), *back, *[c for c in side(-1) if not c.startswith("shift")],
            f"shift {sx * FINISH_SIDE_MM:.2f} {sy * FINISH_SIDE_MM:.2f}"]


def pop_ratio(recorder, trace, baseline=None):
    """The loudest mic RMS from POP_BEFORE_S before to POP_AFTER_S after the push's last sample, over the quiet
    baseline (SeatCues', else the median before the trace). None without mic data."""
    times, rms = np.asarray(recorder.rms_times, float), np.asarray(recorder.rms_history, float)
    if not len(trace) or not len(rms):
        return None
    stop, start = float(trace[-1][0]), float(trace[0][0])
    if not baseline:
        quiet = rms[times < start]
        baseline = float(np.median(quiet)) if len(quiet) else None
    near = rms[(times >= stop - POP_BEFORE_S) & (times <= stop + POP_AFTER_S)]
    if not baseline or not len(near):
        return None
    return float(near.max() / baseline)


def push_plug(ur_left, hole_pose, seat_force, reader, out_dir, log, q_ref, rib_axis=None, cues=True, wiggle=None,
              edges=False, sides=False, manual=False, camera=None, align=False, plug=None, finish=False, extra=0.0,
              fused_only=False, plug_type=None, sides_mm=None, sides_always=False):
    dashboard.phase("seat", "tool above the hole")
    tip_offset = TOOL_TIP_BELOW_FINGERTIPS_M
    aim = hole_pose
    if plug is not None:  # plug_pose: the tool along the dropped plug's own normal, through its head centre
        aim = np.eye(4)
        aim[:3, 2], aim[:3, 3] = plug["normal"], plug["centre_m"]
        dashboard.phase("seat", f"tool along the plug's normal ({plug['tilt_deg']:.1f} deg off the hole's, "
                        f"head {np.round(plug['offset_hole_xy_mm'], 1).tolist()} mm off its axis)")  # fmt: skip
    start = sheet_holes.hover_pose(aim, tcp.fingertips(ur_left.get_tcp_pose()), PUSH_START_M + tip_offset)
    if rib_axis is not None and plug is not None and plug.get("major_axis") is not None:
        # the bar lies along the plug's minor axis: from its own fitted turn (the slot fits only within +-4 deg)
        rib_axis = np.cross(np.asarray(plug["normal"]), np.asarray(plug["major_axis"]))
    if rib_axis is not None:  # the slot (along tool y, across the fingers) along the plug's rubber bar
        start = align_yaw(start, rib_axis)
        dashboard.phase("seat", "gripper turned so the tip's slot lies along the plug's rubber bar")
    start[:3, 3] -= start[:3, :2] @ np.asarray(TOOL_TIP_OFFSET_XY_M)  # the tip, not the gripper axis, on the hole
    approach(ur_left, tcp.flange(start), q_ref)
    if align:
        align_push(ur_left, hole_pose, start, seat_force, reader, out_dir, log, aim=aim, wiggle=wiggle,
                   then_manual=manual or finish)  # fmt: skip
        if finish:  # both ends of the short axis: the wiggle push, level, at the central push's speed
            side_start = sheet_holes.hover_pose(hole_pose, start, PUSH_START_M + tip_offset)
            side_start[:3, 3] = hole_pose[:3, 3] + hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2]) * (
                PUSH_START_M + tip_offset)  # fmt: skip
            side_start[:3, 3] -= side_start[:3, :2] @ np.asarray(TOOL_TIP_OFFSET_XY_M)
            move_direct(ur_left, tcp.flange(start))
            move_direct(ur_left, tcp.flange(side_start))
            period = (wiggle[1] if wiggle else 1.5) * FINISH_CONE_DEG / (wiggle[0] if wiggle else 3.0)  # same rate
            push_sides(ur_left, hole_pose, side_start, rib_axis if rib_axis is not None else hole_pose[:3, 0], log,
                       FINISH_FINAL_N, (FINISH_CONE_DEG, period), offset=FINISH_SIDE_MM / 1000,
                       from_n=FINISH_CONE_FROM_N)  # fmt: skip
            return
        if not manual:
            return
    if manual:  # agent in the loop: one guarded step per command (manual_push)
        from robot_imitation_glue.ur5station.plugs import manual_push

        dashboard.phase("seat", f"manual push: waiting for commands in {manual_push.MANUAL_DIR}")
        trace = []
        with FingerRecorder(reader) as recorder:
            time.sleep(1.0)
            manual_push.run(ur_left, camera, hole_pose, start, [*TOOL_TIP_OFFSET_XY_M, tip_offset], recorder, trace, log,
                            script=None)
        recorder.save(out_dir / ("push_sensors_manual.npz" if align else "push_sensors.npz"), trace)
        move_direct(ur_left, tcp.flange(start))
        return
    # force-limited; the position limit is only a backstop (the soft fingertips give way under the load)
    end = tcp.flange(along_normal(start, hole_pose, -PUSH_MAX_TRAVEL_M))
    trace = []
    seat_drop = SEAT_DROP_BY_TYPE.get(plug_type) if fused_only else None
    cue_txt = "a seating force drop (6 N, or 2 N together with a mic pop)" if (cues and fused_only) else (
        "a snap, a force plateau or a click" if cues else "nothing but the force limit")  # fmt: skip
    mic_snap = plug_type not in NO_MIC_SNAP_TYPES
    fused_min_n = FUSED_MIN_N_BY_TYPE.get(plug_type, FUSED_MIN_N)
    if cues and fused_only and not mic_snap:
        cue_txt = f"a seating force drop of {DROP_ONLY_N:.0f} N (no mic snap for this plug)"
    if cues and seat_drop is not None:
        cue_txt = (f"a seating force drop ({seat_drop[0]:.0f} N once {seat_drop[2] * 1000:.0f} mm past the touch, "
                   f"6 N, or 2 N together with a mic pop above {fused_min_n:.0f} N)")  # fmt: skip
    dashboard.phase("seat", f"push the plug's centre at {PUSH_SPEED * 1000:.0f} mm/s until {seat_force:.0f} N or "
                    f"{cue_txt}")  # fmt: skip
    with FingerRecorder(reader) as recorder:
        time.sleep(1.0)  # mic baseline before the motion
        seat = SeatCues(recorder, fused_only=fused_only, seat_drop=seat_drop, mic_snap=mic_snap,
                        fused_min_n=fused_min_n) if cues else None  # fmt: skip
        if wiggle and rib_axis is not None:  # big oval: one continuous motion to the hold (Raman 2026-12-10: rib clicks
            seat = None  # and one-sided snaps stopped it early); ends at the force limit or after WIGGLE_HOLD_S held
        if wiggle:  # (cone half-angle deg, period s)
            why, peak = guarded_wiggle(ur_left, start, hole_pose[:3, 2], tip_offset, PUSH_MAX_TRAVEL_M, PUSH_SPEED,
                                       seat_force, wiggle[0], wiggle[1], trace=trace, seat=seat,
                                       wiggle_from_n=WIGGLE_FROM_N_RIB if rib_axis is not None else PUSH_TOUCH_N)  # fmt: skip
        else:
            why, peak = guarded_linear(ur_left, end, PUSH_SPEED, seat_force, trace=trace, seat=seat)
        time.sleep(0.5)  # what happens right after the stop
        if extra > 0 and why is not None:  # a little further after the stop, force-capped, no re-zero under load
            now = ur_left.get_tcp_pose()
            extra_why, extra_peak = guarded_linear(ur_left, along_normal(now, hole_pose, -extra), EXTRA_PUSH_SPEED,
                                                   min(EXTRA_PUSH_MAX_N, seat_force), trace=trace, zero=False,
                                                   grace=0.0)  # fmt: skip
            log["extra_push"] = {"mm": extra * 1000, "stop": extra_why, "peak_n": extra_peak}
            dashboard.phase("seat", f"extra push {extra * 1000:.1f} mm: {extra_why or 'full travel'}, "
                            f"peak {extra_peak:.1f} N")  # fmt: skip
            time.sleep(0.5)
    recorder.save(out_dir / "push_sensors.npz", trace)
    pop = pop_ratio(recorder, trace, seat.baseline if seat is not None else None)
    tip = sheet_holes.height_above_hole(hole_pose, tcp.fingertips(ur_left.get_tcp_pose())[:3, 3]) - tip_offset
    trace = np.array(trace)
    # tip height at the first touch (tool z along -normal: the flange is FLANGE_TO_FINGERTIPS_M + tip_offset above)
    touch = trace[trace[:, 1] > PUSH_TOUCH_N] if len(trace) else trace
    first = (sheet_holes.height_above_hole(hole_pose, touch[0, 2:5]) - tcp.FLANGE_TO_FINGERTIPS_M - tip_offset
             if len(touch) else None)  # fmt: skip
    log["push"] = {"stop": why, "peak_n": peak, "wiggle_deg_period": wiggle, "tip_above_sheet_m": tip, "first_touch_tip_above_sheet_m": first,
                   "trace_t_f_xyz": trace.tolist()}  # fmt: skip
    touched = f"touched at {first * 1000:.1f} mm, " if first is not None else "no touch, "
    dashboard.phase("seat", f"{why or 'travel limit'}: {touched}tip at {tip * 1000:.1f} mm (commanded), "
                    f"peak {peak:.1f} N")  # fmt: skip
    # straight back up along the hole normal (direct moveL: airo's reachability check refused this on 2026-12-09)
    back = tcp.flange(start)
    ur_left.rtde_control.moveL([float(v) for v in ur_left._convert_homegeneous_pose_to_rotvec_pose(back)], LINEAR_SPEED,
                               0.1)  # fmt: skip
    if why is None:
        raise SystemExit("push reached its travel limit without the seat force or a snap: stopped (tool in hand)")
    if edges:
        if rib_axis is None:
            raise SystemExit("edge pushes need the oval's axes (rib_axis): not run")
        push_edges(ur_left, hole_pose, start, rib_axis, log)
    if sides:
        if rib_axis is None or not wiggle:
            raise SystemExit("side pushes need the oval's rubber bar (rib_axis) and --wiggle: not run")
        push_sides(ur_left, hole_pose, start, rib_axis, log, seat_force, wiggle)
    # big oval 2026-12-11/12: the centre push ended on the seating drop -> seated by it (33, 36, 41, 42, 46); at the
    # force limit without one -> tilted or part way in (34, 38, 39, 43, 44; 43/44 seated by the first side push)
    # 2026-12-12 (Raman): a drop without a pop still gets the side pushes: a false drop on an
    # unseated plug must not skip them; a snap carries its own pop
    seated = why is not None and (why.startswith("snap") or (why.startswith("drop") and pop is not None
                                                                and pop >= FUSED_MIC_RATIO))  # fmt: skip
    log["push"]["pop_ratio"] = pop
    log["sides_skipped"] = bool(sides_mm and seated and not sides_always)
    pop_txt = "no mic data" if pop is None else f"mic {pop:.1f}x"
    if log["sides_skipped"]:
        how = "the snap" if why.startswith("snap") else "the drop with a pop"
        dashboard.phase("seat", f"seated: {how} ({pop_txt}), the side pushes are not needed")
    elif sides_mm and why is not None and why.startswith("drop"):
        dashboard.phase("seat", f"a drop without a pop ({pop_txt}): the side pushes as a check")
    if sides_mm and not log["sides_skipped"]:  # straight, no cone, both ends of the rubber bar (else the hole's x)
        dashboard.phase("seat", f"side pushes {sides_mm:.0f} mm either side of the centre, straight, up to "
                        f"{FINISH_FINAL_N:.0f} N")  # fmt: skip
        push_sides(ur_left, hole_pose, start, rib_axis if rib_axis is not None else hole_pose[:3, 0], log,
                   FINISH_FINAL_N, None, offset=sides_mm / 1000)  # fmt: skip


def return_tool(ur_left, gripper, flap_z, xy, deg, log):
    dashboard.phase("tool back", "above the holder")
    approach(ur_left, tool_pose(ur_left, TOOL_PRE_Z + TOOL_PULL_M, xy, deg), Q_HOLDER)
    # straight down to TOOL_BACK_FREE_ABOVE_M above the flap height, then slowly until the pin touches the holder (at
    # the latest just below the height it was gripped at), then let go
    ur_left.move_linear_to_tcp_pose(tool_pose(ur_left, flap_z + TOOL_BACK_FREE_ABOVE_M, xy, deg),
                                    linear_speed=LINEAR_SPEED).wait()  # fmt: skip
    lowest = flap_z + TOOL_LIFT_M - 0.002
    # slow from TOOL_BACK_FREE_ABOVE_M on: the pin enters the holder there (20 mm/s jammed at 17.9 N, 2026-12-15)
    jam, _ = guarded_linear(ur_left, tool_pose(ur_left, flap_z + TOOL_BACK_SEAT_ZONE_M, xy, deg), TOOL_BACK_SPEED,
                            TOOL_BACK_JAM_N)  # fmt: skip
    if jam:
        raise SystemExit(f"tool back: {jam} above the holder (pin jammed?): stopped, still holding the stick")
    why, _ = guarded_linear(ur_left, tool_pose(ur_left, lowest, xy, deg), TOOL_BACK_SPEED, TOOL_BACK_TOUCH_N,
                            zero=False, grace=0.0)  # fmt: skip
    z = ur_left.get_tcp_pose()[2, 3] - tcp.FLANGE_TO_FINGERTIPS_M
    dashboard.phase("tool back", f"{why or 'at the grasp height'} with the fingertips at {z * 1000:.1f} mm; open")
    gripper_to(gripper, TOOL_FLAP_LONG_M - TOOL_SQUEEZE_M)
    global holding
    holding = None
    time.sleep(0.5)
    log["tool_back"] = {"stop": why, "release_z_m": z}
    up = ur_left.get_tcp_pose()
    up[2, 3] += 0.06
    ur_left.move_linear_to_tcp_pose(up, linear_speed=free_speed()).wait()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pick_lube_hover.add_arguments(parser, lubricate=False)
    parser.add_argument("--tool", default="v3", choices=sorted(TOOLS), help="v3 yellow (default), v2 white")
    parser.add_argument("--drop-only", action="store_true",
                        help="pick, check the hole and drop, then home: no stick, no push (grip tests)")
    parser.add_argument("--seat-force", type=float, default=None,
                        help="push until this wrist force (N; default per plug type, SEAT_FORCE_BY_TYPE)")
    parser.add_argument("--seat-cues", action=argparse.BooleanOptionalAction, default=True,
                        help="stop at a snap, plateau or click (--no-seat-cues: only at --seat-force, for labelling)")
    parser.add_argument("--fused-snap-only", action="store_true",
                        help="seat cues = the fused snap only (drop >=2 N with a mic pop >=3x baseline) or a clear "
                             "drop >=6 N alone above 30 N: the seated plug; no snap/plateau/click")  # fmt: skip
    parser.add_argument("--wiggle", type=float, nargs=2, default=None, metavar=("DEG", "PERIOD_S"),
                        help="push with the stick's axis circling a cone of DEG around the hole normal, once per PERIOD_S")
    parser.add_argument("--extra-push", type=float, default=0.0, metavar="MM",
                        help="after the push stops, push MM further at 1 mm/s, capped at 60 N (straight/wiggle push)")
    parser.add_argument("--edge-push", action="store_true",
                        help="after the centre push, push near the plug's border at the 4 ends of its axes (oval)")
    parser.add_argument("--sides-mm", type=float, default=None, metavar="MM",
                        help="after the straight centre push, straight pushes (no cone) MM either side of the centre "
                             f"along the rubber bar, up to {FINISH_FINAL_N:.0f} N (big oval); skipped when the centre "
                             "push stopped on the seating drop (--sides-always: anyway)")  # fmt: skip
    parser.add_argument("--sides-always", action="store_true",
                        help="--sides-mm also after a centre push that stopped on the seating drop")
    parser.add_argument("--side-push", action="store_true",
                        help="after the centre push, the same wiggle push at both ends of the rubber bar (big oval)")
    parser.add_argument("--rerun", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bar-check", action=argparse.BooleanOptionalAction, default=False,  # off: Raman 2026-12-12
                        help="big oval: after the drop, find the rubber bar from above and turn the slot onto it")
    parser.add_argument("--dashboard", action="store_true", help="public web dashboard: POST this run to the "
                        "demo_dashboard server on localhost (spawns it); open http://localhost:8088 in kiosk mode")
    parser.add_argument("--dashboard-port", type=int, default=8088)
    parser.add_argument("--finish-sides", action="store_true",
                        help="after the push, press both ends of the short axis with a cone (finish_script)")
    parser.add_argument("--look-plug", action="store_true",
                        help="after the drop, fit the white plug's pose from two oblique views (plug_pose); push along it")
    parser.add_argument("--align-push", action="store_true", help="push following the plug's axis (align_push)")
    parser.add_argument("--manual-push", action="store_true", help="agent in the loop: push step by step (manual_push)")
    parser.add_argument("--holding", action="store_true", help="the plug is already in the gripper: skip the pick")
    parser.add_argument("--demo", action="store_true",
                        help="demo_loop: no windows; wait for an unplugged camera or fingertip instead of stopping")
    parser.add_argument("--resume", default=None, metavar="LOG",
                        help="log.json of a run whose plug lies on the checked hole: start at the tool")  # fmt: skip
    args = parser.parse_args(argv)
    if args.seat_force is None:
        args.seat_force = SEAT_FORCE_BY_TYPE.get(args.type, SEAT_FORCE_N)
    return args


_process_ready = []


def setup_process(args):
    """Patches and listeners for the whole process, once: demo_loop runs plug after plug in one process."""
    if _process_ready:
        return
    _process_ready.append(True)
    from robot_imitation_glue.ur5station.plugs import hover_hole

    if args.demo:
        demo_mode()
    if args.dashboard:
        status_bus.attach(port=args.dashboard_port)
    retry_tag_capture()

    def no_window(ur_left, registry, target_index, tcp_to_camera, camera=None, initial_big_pose=None):
        if initial_big_pose is not None:
            return initial_big_pose
        raise SystemExit(
            "big tag not found from home (3 tries): stopped (capybara has no screen for the manual window)"
        )

    setattr(hover_hole, "localize_sheet", no_window)
    if args.rerun:
        dashboard.start()


def run(args, ur_left, gripper, camera, reader, log=None):  # noqa: C901
    """One plug: pick, hover, hole check, drop, tool, push, tool back. Needs setup_process and the open robot, gripper,
    wrist camera (a RecordedCamera: the run's video goes to its folder) and fingertip reader. `log` is filled as the
    run goes (also when it raises) and saved to <run folder>/log.json."""
    globals().update(TOOLS[args.tool])
    setup = pick_lube_hover.load_setup(args)
    if setup["hole"]["index"] not in Q_HOLES:
        raise SystemExit(f"hole {setup['hole']['index']}: no recorded reference configuration (Q_HOLES); not running")
    q_hole = Q_HOLES[setup["hole"]["index"]]
    print(f"plan: pick a {args.type} plug -> hover above hole {setup['hole']['index']} -> check the hole -> drop -> "
          f"tool -> push (<= {args.seat_force:.0f} N) -> tool back")  # fmt: skip
    if args.demo:
        wait_finger(reader, "the run starts")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(LOG_DIR) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    # the whole wrist stream goes to the run folder (frame times in wrist.mkv.times.txt, unix time like the sensors)
    camera.record(args.record_wrist_video or str(out_dir / "wrist.mkv"))
    stop_follow = threading.Event()
    dashboard.follow_robot(ur_left, stop_follow)
    gripper_samples, gripper_phases = log_gripper(gripper, stop_follow)
    tcp_to_camera = setup["tcp_to_camera"]
    log = {} if log is None else log
    log.update({"stamp": stamp, "seat_force_n": args.seat_force, "seat_cues": args.seat_cues,
                "fused_snap_only": args.fused_snap_only, "resumed_from": args.resume})  # fmt: skip
    if args.dashboard:
        from robot_imitation_glue.ur5station.plugs import hold_fusion

        status_bus.emit(
            {
                "kind": "meta",
                "stamp": stamp,
                "plug_type": args.type,
                "hole": setup["hole"]["index"],
                "seat_force_n": float(args.seat_force),
                "seat_cues": bool(args.seat_cues),
                "fused_snap_only": bool(args.fused_snap_only),
                "manual": bool(args.manual_push),
                "thresholds": {
                    "taxel_held": float(hold_fusion.TAXEL_HELD),
                    "mic_held": float(hold_fusion.MIC_HELD),
                    "fused_min_n": FUSED_MIN_N_BY_TYPE.get(args.type, FUSED_MIN_N),
                    "fused_drop_n": FUSED_DROP_N,
                    "fused_mic_ratio": FUSED_MIC_RATIO,
                    "drop_only_n": DROP_ONLY_N,
                    "fused_snap_only": bool(args.fused_snap_only),
                    "mic_snap": args.type not in NO_MIC_SNAP_TYPES,  # big oval: the 6 N drop only, the pop skips sides
                    "seat_drop": None if not args.fused_snap_only or args.type not in SEAT_DROP_BY_TYPE else {
                        "fall_n": SEAT_DROP_BY_TYPE[args.type][0], "min_peak_n": SEAT_DROP_BY_TYPE[args.type][1],
                        "travel_mm": SEAT_DROP_BY_TYPE[args.type][2] * 1000},  # fmt: skip
                    "snap_min_n": SNAP_MIN_N,
                    "snap_drop_n": SNAP_DROP_N,
                    "plateau_min_n": PLATEAU_MIN_N,
                    "click_ratio": CLICK_RATIO,
                    "push_touch_n": PUSH_TOUCH_N,
                },
            }
        )
    global holding
    holding = "plug"  # from the plug grasp until the drop (the moves before the grasp are grasp_plug's)
    gentle_transits(ur_left, args.type == "white")
    plug = None
    try:
        if args.resume:
            with open(args.resume) as f:
                check = json.load(f)["hole_check"]
            hole_pose = np.array(check["corrected_hole_pose_in_base"])
            log["hole_check"] = check
            log["reference"], q_hole = reference_for(hole_pose[:3, 3], setup["hole"]["index"], tcp_to_camera)
            dashboard.phase("resume", f"plug on the checked hole from {args.resume}")
        else:
            attempt = -1
            while True:  # until a plug is on the hole (LOST_PLUG_RETRIES 0: no limit)
                attempt += 1
                try:  # PlugLost: from the home photo, the closer look or the hole check
                    if not pick_lube_hover.run_to_hover(ur_left, camera, gripper, setup, args, log,
                                                        confirm_phases=False, finger=reader, out_dir=out_dir):
                        return
                    log["reference"], q_hole = reference_for(np.array(log["hole_pose_in_base"])[:3, 3],
                                                             setup["hole"]["index"], tcp_to_camera)  # fmt: skip
                    hole_pose = verify_hole(ur_left, camera, tcp_to_camera, np.array(log["hole_pose_in_base"]),
                                            args.height, out_dir, log, q_hole, oval=args.type in OVAL_TYPES,
                                            hole_radius=HOLE_RADIUS_BY_TYPE.get(args.type, HOLE_RADIUS_M),
                                            plug_type=args.type)  # fmt: skip
                    drop_plug(ur_left, gripper, hole_pose, log)
                    if args.type in AFTER_DROP_TYPES and hole_still_empty(
                        ur_left, camera, tcp_to_camera, hole_pose, q_hole, out_dir, log,
                        HOLE_RADIUS_BY_TYPE.get(args.type, HOLE_RADIUS_M),
                    ):  # fmt: skip
                        raise PlugLost("the hole is still empty after the drop (the plug fell on the way)")
                    break
                except PlugLost as lost:
                    log.setdefault("plugs_lost", []).append(str(lost))
                    if LOST_PLUG_RETRIES and attempt >= LOST_PLUG_RETRIES:
                        raise SystemExit(f"{lost}: lost {attempt + 1} plugs, stopped")
                    dashboard.phase("attention", f"{lost}: back to the tray for another plug")
                    gripper_to(gripper, DROP_OPEN_M)
                    holding = None
                    gentle_transits(ur_left, False)
                    go_home(ur_left)
                    gentle_transits(ur_left, args.type == "white")  # the next pick
                    if args.demo and attempt + 1 >= pick_lube_hover.DEMO_TRIES:
                        raise SystemExit(f"{lost}: lost {attempt + 1} plugs of this type: {pick_lube_hover.DEMO_OTHER_TYPE}")
        log["hole_pose_used"] = hole_pose.tolist()
        if args.drop_only:  # white grip test (Raman 2026-12-15): no stick, straight to the next plug
            go_home(ur_left)
            dashboard.phase("done", "plug dropped on the hole (drop only: no push)")
            return
        bar = None
        if args.type in RIB_TYPES and args.bar_check:  # the slot onto the measured bar, not the hole's fitted axis
            bar = bar_axis(ur_left, camera, tcp_to_camera, hole_pose, q_hole, out_dir, log)
        if args.look_plug:  # also on --resume (the plug lies on the hole; from home the joint move to its hover)
            plug = look_plug(ur_left, camera, tcp_to_camera, hole_pose, q_hole, out_dir, log, args.type,
                             log.get("hole_check", {}).get("major_axis"))  # fmt: skip
        go_home(ur_left)
        if args.demo:
            wait_finger(reader, "the stick grasp")
        flap_z, xy, deg = grasp_tool(ur_left, gripper, reader, camera, tcp_to_camera, out_dir, log)
        go_home(ur_left)
        rib = None
        if args.type in RIB_TYPES:
            if log.get("hole_check", {}).get("major_axis") is None:
                raise SystemExit("no oval axis from the hole check: cannot turn the slot onto the rubber bar")
            rib = np.cross(hole_pose[:3, 2], np.array(log["hole_check"]["major_axis"]))  # the minor axis
            if bar is not None:
                n = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
                r = rib - (rib @ n) * n
                off = float(np.degrees(np.arccos(min(1.0, abs(r @ bar) / np.linalg.norm(r)))))
                log["bar"]["deg_from_hole_minor_axis"] = off
                dashboard.phase("seat", f"bar check: the bar is {off:.0f} deg from the hole's minor axis; slot onto the bar")
                rib = bar
        if args.demo:
            wait_finger(reader, "the push")
        push_plug(ur_left, hole_pose, args.seat_force, reader, out_dir, log, q_hole, rib_axis=rib, cues=args.seat_cues,
                  wiggle=args.wiggle, edges=args.edge_push,
                  sides=args.side_push, manual=args.manual_push, camera=camera, align=args.align_push, plug=plug,
                  finish=args.finish_sides, extra=args.extra_push / 1000, sides_mm=args.sides_mm,
                  sides_always=args.sides_always,
                  fused_only=args.fused_snap_only, plug_type=args.type)  # fmt: skip
        dashboard.phase("seat", "camera straight above the hole")
        look_down(ur_left, camera, tcp_to_camera, hole_pose[:3, 3], CHECK_VIEW_HEIGHT_M, "after_push", out_dir, q_hole)
        go_home(ur_left)
        return_tool(ur_left, gripper, flap_z, xy, deg, log)
        go_home(ur_left)
        dashboard.phase("done", "plug pushed, tool back in its holder")
    finally:
        gentle_transits(ur_left, False)
        stop_follow.set()
        save_gripper_log(out_dir / "gripper_log.npz", gripper_samples, gripper_phases)
        status_bus.finish()
        camera.stop_recording()
        with open(out_dir / "log.json", "w") as f:
            json.dump(log, f, indent=2)
        print(f"log: {out_dir}/log.json")


def main():
    args = parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped (SIGTERM)"))  # still runs finally: log.json
    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    from robot_imitation_glue.ur5station.plugs import gripper as gripper_module
    from robot_imitation_glue.ur5station.plugs.finger_ipc import FingerReader

    setup_process(args)
    reader = FingerReader()
    if not args.demo:
        taxel_mean(reader)  # fail early without the fingertip stream
    grasp_plug.load_detector()
    ur_left = URrtde(ip_address=args.robot_ip)
    guard_joint_moves(ur_left)
    if args.holding:

        def already_held(ur_left, camera, gripper, tcp_to_camera, plate_view_joints, plug_type, number, lift_black,
                         lift_white, plan_only=False, require_type=False, auto=False, finger=None):  # fmt: skip
            return True  # run_to_hover: the plug is already in the gripper

        setattr(grasp_plug, "pick", already_held)
    camera = register_holes.RecordedCamera(register_holes.WristCamera(depth=True), on_frame=dashboard.wrist_frame)
    gripper = gripper_module.make_gripper()
    try:
        run(args, ur_left, gripper, camera, reader)
    finally:
        camera.close()


if __name__ == "__main__":
    main()
