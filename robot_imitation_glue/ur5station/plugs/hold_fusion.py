"""Held or empty after a grasp: majority vote of the wrist camera (SAM 3), the fingertip taxels and the fingertip mic.

Thresholds from 25 labelled grasps (15 held, 10 empty; 2026-12-09 pick_all miss runs, Atlas volvo-demo
held_vs_empty.py): alone the camera got 24/25, the taxels 23/25, the mic 18/25; the vote 25/25.
Without a fingertip stream the camera decides alone.
"""

import time

import numpy as np

from robot_imitation_glue.ur5station.plugs.finger_ipc import BASES, mic_since

TAXEL_BASE = "100k"
TAXEL_HELD = 500  # max |taxel change| (raw ADC) closed vs open in the air: held median 2050, empty max 470
MIC_HELD = 5500  # max 50 ms RMS (DC removed) from contact to just after closing
MIC_WIN = 800  # 50 ms at 16 kHz
SAMPLE_S = 0.3  # taxels: median over this long
STALE_S = 1.0  # a fingertip reading older than this does not count
AFTER_CLOSE_S = 0.3  # mic: keep listening this long after the gripper stopped


class HoldSensors:
    """Marks the grasp phases on the fingertip stream (a finger_ipc.FingerReader) and votes held/empty."""

    def __init__(self, reader):
        self.reader = reader
        self.air = None
        self.mic_mark = None
        self.mic_rms = None

    def _fresh(self):
        frame = self.reader.latest()
        if frame is None or time.time() - float(frame.time[0]) > STALE_S:
            return None
        return frame

    def _taxels(self):
        i = BASES.index(TAXEL_BASE)
        values, end = [], time.time() + SAMPLE_S
        while time.time() < end:
            frame = self._fresh()
            if frame is not None and time.time() - float(frame.matrix_time[i]) < STALE_S:
                values.append(frame.matrix[i].astype(np.float64))
            time.sleep(0.02)
        return np.median(values, axis=0) if values else None

    def mark_air(self):
        """Fingers open above the plug, before the descent."""
        self.air = self._taxels()

    def mark_contact(self):
        frame = self._fresh()
        self.mic_mark = int(frame.mic_count[0]) if frame is not None else None

    def mark_closed(self):
        time.sleep(AFTER_CLOSE_S)
        frame = self._fresh()
        if frame is None or self.mic_mark is None:
            return
        audio, _ = mic_since(frame, self.mic_mark)
        audio = audio.astype(np.float64)
        audio -= np.median(audio, axis=1, keepdims=True)
        k = audio.shape[1] // MIC_WIN
        if k:
            self.mic_rms = float(np.sqrt((audio[:, : k * MIC_WIN].reshape(2, k, MIC_WIN) ** 2).mean(axis=2)).max())

    def vote(self, camera_held):
        """(held, details): weighted vote, the camera counts twice (Raman 2026-12-10: the taxels missed held white
        plugs); held when more than half the weight says so. A tie goes the camera's way (Raman 2026-12-15): camera
        yes, taxels and mic no -> held; camera no, taxels and mic yes -> not held (0 of 4 kept that day)."""
        votes = {"camera": bool(camera_held)}
        now = self._taxels()
        taxel_change = None
        if now is not None and self.air is not None:
            taxel_change = float(np.max(np.abs(now - self.air)))
            change_map = np.round(now - self.air).astype(int).tolist()  # where on the pad (Raman 2026-12-15: baseline)
            print(f"[hold] taxel change map (closed - open in air, {TAXEL_BASE}): {change_map}", flush=True)
            votes["taxels"] = taxel_change > TAXEL_HELD
        if self.mic_rms is not None:
            votes["mic"] = self.mic_rms > MIC_HELD
        weight = {"camera": 2, "taxels": 1, "mic": 1}
        yes, total = sum(weight[k] for k, v in votes.items() if v), sum(weight[k] for k in votes)
        held = 2 * yes > total or (2 * yes == total and votes["camera"])
        change = None if now is None or self.air is None else np.round(now - self.air).astype(int).tolist()
        return held, {"votes": votes, "taxel_change": taxel_change, "mic_rms": self.mic_rms, "taxel_change_map": change}
