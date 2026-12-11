"""
Rerun dashboard of the demo: robot phases, wrist camera, TCP and wrist force on the shared "time" timeline (unix time).
`finger_ipc rerun` logs the fingertip into the same recording. Every function is a no-op until start().
"""

import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np

APP_ID = "volvo_demo"
RECORDING_ID = os.environ.get("VOLVO_RERUN_RECORDING", time.strftime("volvo-demo-%Y%m%d"))
WRIST_LOG_HZ = 5
IMAGE_LOG_WIDTH = 640
ROBOT_LOG_HZ = 20
VIEWER_MEMORY_LIMIT = "2GB"  # the viewer drops the oldest data beyond this (Rerun default: 75% of RAM)
SERVER_MEMORY_LIMIT = "500MiB"  # its gRPC server: what a newly connected viewer has to download first
ASSETS = Path(__file__).parent / "assets"
TITLE = "## Robotic plug insertion\nGhent University – AIRO · imec"

_rr = None
_last_wrist = 0.0


def start(spawn=True):
    """Log to the volvo_demo viewer (spawned if none runs), in the recording shared with the finger subscriber."""
    global _rr
    import rerun as rr

    rr.init(APP_ID, recording_id=RECORDING_ID)
    if spawn:  # connects to a viewer/server already on the port, else starts one with these limits
        rr.spawn(memory_limit=VIEWER_MEMORY_LIMIT, server_memory_limit=SERVER_MEMORY_LIMIT)
    rr.send_blueprint(blueprint())
    for name in ("ugent", "imec"):  # white logos for the dark viewer theme
        rr.log(f"branding/{name}", rr.EncodedImage(path=ASSETS / f"{name}_white.png"), static=True)
    rr.log("branding/title", rr.TextDocument(TITLE, media_type=rr.MediaType.MARKDOWN), static=True)
    rr.log("robot/force", rr.SeriesLines(names=["Fx", "Fy", "Fz", "|F|"]), static=True)
    rr.log("robot/tcp_xyz", rr.SeriesLines(names=["x", "y", "z"]), static=True)
    _rr = rr
    return rr


def blueprint(history_s=30.0):
    """Robot on the left (wrist camera, grasp images, phases), fingertip and forces on the right."""
    import rerun.blueprint as rrb

    recent = rrb.VisibleTimeRange(
        "time", start=rrb.TimeRangeBoundary.cursor_relative(seconds=-history_s), end=rrb.TimeRangeBoundary.cursor_relative()
    )

    def plot(origin, name):
        return rrb.TimeSeriesView(origin=origin, name=name, time_ranges=recent)

    robot = rrb.Vertical(
        rrb.Spatial2DView(origin="robot/wrist", name="Wrist camera"),
        rrb.Horizontal(
            rrb.Spatial2DView(origin="robot/plan", name="Grasp plan"),
            rrb.Spatial2DView(origin="robot/after_grasp", name="Hold check"),
        ),
        rrb.Tabs(
            rrb.Spatial2DView(origin="robot/hold_vote", name="Hold vote"),
            rrb.TextLogView(origin="robot/phase", name="Robot phases"),
            active_tab="Hold vote",
        ),
        row_shares=[4, 3, 4],
    )
    finger = rrb.Vertical(
        rrb.Horizontal(
            rrb.Spatial2DView(origin="finger/camera", name="Fingertip camera"),
            rrb.Spatial2DView(origin="finger/tof/depth", name="Fingertip ToF depth"),
            rrb.Spatial2DView(origin="finger/pressure/grid", name="Pressure (4 bases)"),
        ),
        rrb.Tabs(plot("robot/force", "Wrist force (N)"), plot("robot/tcp_xyz", "TCP position (m)")),
        plot("finger/pressure/mean", "Fingertip pressure (mean ADC per base)"),
        plot("finger/mic/rms", "Fingertip microphones (RMS)"),
        plot("finger/tof/distance", "Fingertip ToF distance (mm)"),
        row_shares=[3, 2, 2, 2, 2],
    )
    header = rrb.Horizontal(
        rrb.Spatial2DView(origin="branding/ugent", name="UGent"),
        rrb.TextDocumentView(origin="branding/title", name="Demo"),
        rrb.Spatial2DView(origin="branding/imec", name="imec"),
        column_shares=[1, 4, 2],
    )
    return rrb.Blueprint(
        rrb.Vertical(header, rrb.Horizontal(robot, finger, column_shares=[2, 3]), row_shares=[1, 9]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )


def _at(t=None):
    assert _rr is not None
    _rr.set_time("time", timestamp=time.time() if t is None else t)


phase_listeners = []  # f(t, name, detail), called on every phase (also without Rerun)
image_listeners = []  # f(entity, bgr), called on every dashboard.image (also without Rerun)
vote_listeners = []  # f(held, votes, taxel_change, mic_rms, crop, taxel_thr, mic_thr), on every hold vote
state_listeners = []  # f(t, tcp_xyz, force_xyz), on every follow_robot sample (also without Rerun)


def phase(name, detail=""):
    print(f"[phase] {name}{': ' + detail if detail else ''}")
    for listener in phase_listeners:
        listener(time.time(), name, detail)
    if _rr is None:
        return
    _at()
    _rr.log("robot/phase", _rr.TextLog(f"{name}: {detail}" if detail else name))


def image(entity, bgr, t=None):
    for listener in image_listeners:
        listener(entity, bgr)
    if _rr is None:
        return
    small = cv2.resize(bgr, (IMAGE_LOG_WIDTH, round(bgr.shape[0] * IMAGE_LOG_WIDTH / bgr.shape[1])))
    _at(t)
    _rr.log(entity, _rr.Image(small, color_model="BGR").compress(jpeg_quality=80))


def hold_vote(held, votes, taxel_change=None, mic_rms=None, camera_bgr=None, roi=None):
    """The hold-vote card (vote_card.card); held=None shows "checking". roi: (x0, y0, x1, y1) crop of camera_bgr."""
    from robot_imitation_glue.ur5station.plugs import hold_fusion

    crop = None
    if camera_bgr is not None:
        x0, y0, x1, y1 = roi if roi is not None else (0, 0, camera_bgr.shape[1], camera_bgr.shape[0])
        crop = camera_bgr[y0:y1, x0:x1]
    for listener in vote_listeners:
        listener(held, votes, taxel_change, mic_rms, crop, hold_fusion.TAXEL_HELD, hold_fusion.MIC_HELD)
    if _rr is None:
        return
    from robot_imitation_glue.ur5station.plugs import vote_card

    card = vote_card.card(held, votes, taxel_change, mic_rms, crop, hold_fusion.TAXEL_HELD, hold_fusion.MIC_HELD)
    _at()
    _rr.log("robot/hold_vote", _rr.Image(cv2.cvtColor(card, cv2.COLOR_BGR2RGB)))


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
    if rr is None and not state_listeners:
        return None

    def run():
        while not stop.is_set():
            t = time.time()
            tcp = ur_left.rtde_receive.getActualTCPPose()
            force = ur_left.rtde_receive.getActualTCPForce()
            for listener in state_listeners:
                listener(t, np.asarray(tcp[:3], float), np.asarray(force[:3], float))
            if rr is not None:
                _at(t)
                rr.log("robot/tcp_xyz", rr.Scalars(np.array(tcp[:3])))
                rr.log("robot/force", rr.Scalars(np.array([*force[:3], np.linalg.norm(force[:3])])))
            stop.wait(1 / ROBOT_LOG_HZ)

    thread = threading.Thread(target=run, name="rerun robot state", daemon=True)
    thread.start()
    return thread
