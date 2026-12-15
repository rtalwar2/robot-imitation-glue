"""
Rehearsal mode (`serve --mock`): a fake fingertip and a scripted run through the same paths the demo uses.

Lets the kiosk page be tested and shown on the monitor without the robot, the finger board or a publisher.
"""

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

MIC_RATE = 16000
MIC_RING = 32000


class MockFinger:
    """FingerReader-shaped stand-in (latest() -> the same fields): breathing taxels, a sweeping ToF, a noise camera,
    hum plus a synthetic click every ~7 s (a chirp burst, so the spectrograms show a real event)."""

    def __init__(self):
        self.t0 = time.time()
        self.mic_count = 0
        self.ring = np.zeros((2, MIC_RING), np.int16)
        self.last_cam = 0.0

    def _new_audio(self, n, t):
        pos = (self.mic_count + np.arange(n)) / MIC_RATE
        hum = 300 * np.sin(2 * np.pi * 120 * pos) + 80 * np.sin(2 * np.pi * 700 * pos)
        hum = hum + np.random.default_rng(1234).normal(0, 60, n)
        phase = pos % 7.0
        burst = np.where(phase < 0.09, np.exp(-60 * phase) * 9000 * np.sin(2 * np.pi * (400 + 6000 * phase) * pos), 0.0)
        self.mic_count += n
        audio = (hum + burst).astype(np.int16)
        idx = (self.mic_count - n + np.arange(n)) % MIC_RING
        self.ring[:, idx] = audio[None, :]
        return t

    def latest(self):
        now = time.time()
        t = now - self.t0
        self._new_audio(800, t)  # ~50 Hz of blocks; the feed polls slower and still loses nothing (ring + count)
        rng = np.random.default_rng(int(t * 25))
        wave = 60 + 40 * np.sin(2 * np.pi * 0.15 * t)
        matrix = np.zeros((4, 4, 4), np.uint16)
        for i in range(4):
            matrix[i] = (wave * 4 * (i + 1) + rng.integers(0, 40, (4, 4))).astype(np.uint16)
        matrix[0, 1:3, 1:3] = 2200  # a held "plug" patch on the base that matters
        ang = 2 * np.pi * 0.1 * t
        tof = np.full((8, 8), 140.0 + 25 * np.cos(ang), np.float32)
        tof[: (4 + int(2 * np.sin(ang))) % 8] = np.nan
        camera = rng.integers(0, 255, (320, 320), dtype=np.uint8)
        if t - self.last_cam >= 0.5:
            self.last_cam = now
        return SimpleNamespace(
            time=np.array([now]),
            matrix=matrix,
            matrix_time=np.full(4, now),
            tof_mm=tof,
            tof_time=np.array([now]),
            camera=camera,
            camera_time=np.array([self.last_cam]),
            mic=self.ring.copy(),
            mic_count=np.array([self.mic_count], np.int64),
            mic_rate=np.array([MIC_RATE], np.int64),
            mic_time=np.array([now]),
        )


def _canvas(label, seed, axis_deg=None):
    """A fake "annotated" pipeline frame: dark plate, a ringed target and the step caption (+ the tool's arrow)."""
    img = np.full((480, 640, 3), 26, np.uint8)
    rng = np.random.default_rng(seed)
    for _ in range(40):
        x, y = rng.integers(0, 640), rng.integers(0, 480)
        cv2.circle(img, (int(x), int(y)), int(rng.integers(2, 14)), (60, 60, 70), -1)
    cv2.circle(img, (320, 240), 70, (46, 204, 113), 3, cv2.LINE_AA)
    cv2.circle(img, (320, 240), 4, (60, 76, 231), -1)
    cv2.putText(img, label, (16, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
    if axis_deg is not None:  # like locate_tool: a red double arrow along the stick's long axis + its angle
        d = 60 * np.array([np.cos(np.radians(axis_deg)), np.sin(np.radians(axis_deg))])
        for s in (1, -1):
            cv2.arrowedLine(img, (320, 240), tuple(int(v) for v in (320, 240) + s * d), (0, 0, 255), 3, cv2.LINE_AA,
                            tipLength=0.25)  # fmt: skip
        cv2.putText(img, f"{axis_deg:+.1f} deg", (334, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                    cv2.LINE_AA)  # fmt: skip
    return img


class MockRun:
    """Scripts bus events through Store.bus_event exactly like the demo's status_bus does (one full run per loop)."""

    def __init__(self, store, period_s=90.0):
        self.store, self.period = store, period_s
        self.thread = threading.Thread(target=self._run, daemon=True, name="mock run")

    def start(self):
        self.thread.start()

    def post(self, kind, **payload):
        self.store.bus_event({"kind": kind, "t": time.time(), **payload})

    def jpeg(self, entity, label, seed):
        frame = _canvas(label, seed, -23.5 if entity == "step/tool_view" else None)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.store.image(entity.replace("/", "_"), buf.tobytes())

    def _wait(self, seconds, force_n=6.0):
        """Between steps the wrist force is small but non-zero: keep the force chart alive (like follow_robot does)."""
        end = time.time() + seconds
        while time.time() < end:
            self.post("state", tcp=[-0.21, 0.06, 0.32],
                      force=[float(np.random.uniform(-1, 1)), float(np.random.uniform(-1, 1)), -float(force_n)])
            time.sleep(0.4)

    def _run(self):
        types = ["big_oval_black", "white", "big_round_black"]
        n = 0
        while True:
            t0 = time.time()
            n += 1
            self.post(
                "meta", stamp=time.strftime("MOCK_%Y%m%d_%H%M%S"), plug_type=types[(n - 1) % len(types)], hole=1,
                seat_force_n=75.0, seat_cues=True, manual=False,
                thresholds={"taxel_held": 500, "mic_held": 5500, "fused_min_n": 30.0, "fused_drop_n": 2.0,
                            "fused_mic_ratio": 3.0, "snap_min_n": 15.0, "snap_drop_n": 4.0, "plateau_min_n": 30.0,
                            "click_ratio": 6.0, "push_touch_n": 3.0},
            )  # fmt: skip
            steps = [
                ("plate view", "detect the plugs", 4.0, "robot/wrist:tray view"),
                ("plan", "plug 3: big oval, grasp across the minor axis", 3.0, "robot/plan:grasp plan"),
                ("grasp", "descend until contact", 3.0, None),
                ("grasp", "contact after 21.4 mm descent", 2.5, None),
                ("grasp", "closed to 33 mm on a 36 mm plug", 0.5, "robot/after_grasp:hold check"),
                ("lubricate", "skipped (pre-lubricated)", 1.0, None),
                ("tag search", "home, find the big tag", 3.0, "robot/wrist:tag search"),
                ("hover", "move above hole 1", 3.0, None),
                ("hole check", "camera straight above the predicted hole", 3.0, "step/hole_check:hole view"),
                ("hole check", "hole found 8.3 mm from the tag's prediction; hover again", 3.0,
                 "step/hole_check_found:hole found"),  # fmt: skip
                ("drop", "down to 6 mm above the sheet", 3.0, None),
                ("drop", "at drop height, fingertips 6.0 mm above the sheet; open", 2.0, None),
                ("tool", "camera straight above the holder", 3.0, "step/tool_view:tool holder"),
                ("tool", "flaps at 12.1 mm; lift 1 mm, close on the handle", 3.0, None),
                ("tool", "taxel base-0 mean 62 -> 1980", 1.5, None),
                ("tool", "out, peak 8.6 N", 2.0, None),
            ]  # fmt: skip
            for name, detail, wait, image in steps:
                if image:
                    entity, label = image.split(":")
                    self.jpeg(entity, f"{label} (mock)", n * 17)
                if name == "grasp" and "contact after" in detail:
                    self.post("votes", held=None, votes={}, taxel_change=None, mic_rms=None)
                if name == "grasp" and "closed to" in detail:
                    self.post(
                        "votes", held=True, votes={"camera": True, "taxels": True, "mic": False},
                        taxel_change=2050.0, mic_rms=3100.0,
                    )  # fmt: skip
                    self.jpeg("hold_crop", "held crop (mock)", n * 29)
                self.post("phase", name=name, detail=detail)
                self._wait(wait)
            # the seat push: force ramps to 55 N, then snaps (state events drive the force chart, 5 Hz)
            self.post("phase", name="seat", detail="push the plug's centre at 3 mm/s until 75 N, a snap, or a plateau")
            for k in range(120):
                f = 55.0 * k / 99 if k < 100 else max(0.0, 55.0 - (k - 100) * 6.0)
                self.post("state", tcp=[-0.21, 0.06, 0.30 - 0.02 * min(k, 100) / 100], force=[0.5, -0.3, -f])
                if k == 102:
                    self.post("phase", name="seat", detail="snap: force 55.1 -> 43.8 N with a mic burst 1180 (3.7x baseline)")
                time.sleep(0.2)
            self.post("phase", name="seat", detail="camera straight above the hole")
            self.jpeg("step/after_push", "after the push (mock)", n * 41)
            self.post("phase", name="tool back", detail="above the holder")
            self.post("phase", name="done", detail="plug pushed, tool back in its holder")
            self.post("run_end", ok=True)
            time.sleep(max(0.0, self.period - (time.time() - t0)))
