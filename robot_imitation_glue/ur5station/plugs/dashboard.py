"""
Rerun dashboard of the demo: robot phases, wrist camera, TCP and wrist force on the shared "time" timeline (unix time).
`finger_ipc rerun` logs the fingertip into the same recording. Every function is a no-op until start().
"""

import os
import threading
import time

import cv2
import numpy as np

APP_ID = "volvo_demo"
RECORDING_ID = os.environ.get("VOLVO_RERUN_RECORDING", time.strftime("volvo-demo-%Y%m%d"))
WRIST_LOG_HZ = 5
IMAGE_LOG_WIDTH = 640
ROBOT_LOG_HZ = 20

_rr = None
_last_wrist = 0.0


def start(spawn=True):
    """Log to the volvo_demo viewer (spawned if none runs), in the recording shared with the finger subscriber."""
    global _rr
    import rerun as rr

    rr.init(APP_ID, recording_id=RECORDING_ID, spawn=spawn)
    _rr = rr
    return rr


def _at(t=None):
    assert _rr is not None
    _rr.set_time("time", timestamp=time.time() if t is None else t)


def phase(name, detail=""):
    print(f"[phase] {name}{': ' + detail if detail else ''}")
    if _rr is None:
        return
    _at()
    _rr.log("robot/phase", _rr.TextLog(f"{name}: {detail}" if detail else name))


def image(entity, bgr, t=None):
    if _rr is None:
        return
    small = cv2.resize(bgr, (IMAGE_LOG_WIDTH, round(bgr.shape[0] * IMAGE_LOG_WIDTH / bgr.shape[1])))
    _at(t)
    _rr.log(entity, _rr.Image(small, color_model="BGR").compress(jpeg_quality=80))


def wrist_frame(bgr, t):
    """register_holes.RecordedCamera on_frame callback: every frame arrives, WRIST_LOG_HZ of them are logged."""
    global _last_wrist
    if _rr is None or t - _last_wrist < 1 / WRIST_LOG_HZ:
        return
    _last_wrist = t
    image("robot/wrist", bgr, t)


def follow_robot(ur_left, stop):
    """Thread: TCP position (m) and wrist force (N) at ROBOT_LOG_HZ until `stop` is set."""

    rr = _rr
    if rr is None:
        return None

    def run():
        while not stop.is_set():
            t = time.time()
            tcp = ur_left.rtde_receive.getActualTCPPose()
            force = ur_left.rtde_receive.getActualTCPForce()
            _at(t)
            rr.log("robot/tcp_xyz", rr.Scalars(np.array(tcp[:3])))
            rr.log("robot/force", rr.Scalars(np.array([*force[:3], np.linalg.norm(force[:3])])))
            stop.wait(1 / ROBOT_LOG_HZ)

    thread = threading.Thread(target=run, name="rerun robot state", daemon=True)
    thread.start()
    return thread
