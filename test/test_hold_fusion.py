import time

import numpy as np

from robot_imitation_glue.ur5station.plugs import hold_fusion
from robot_imitation_glue.ur5station.plugs.finger_ipc import FingerFrame


class FakeReader:
    def __init__(self):
        self.frame = FingerFrame.empty()

    def set(self, taxel=0, mic_amp=0, mic_n=0):
        now = time.time()
        f = self.frame
        f.time[0], f.matrix_time[:] = now, now
        f.matrix[0] = taxel
        n = int(f.mic_count[0])
        f.mic[:, np.arange(n, n + mic_n) % f.mic.shape[1]] = mic_amp * np.sign(np.sin(np.arange(mic_n)))
        f.mic_count[0] = n + mic_n

    def latest(self):
        self.set(taxel=int(self.frame.matrix[0, 0, 0]))
        return FingerFrame.copy(self.frame)


def run(taxel_held, mic_amp, camera):
    reader = FakeReader()
    hold = hold_fusion.HoldSensors(reader)
    reader.set(taxel=1400)
    hold.mark_air()
    hold.mark_contact()
    reader.set(taxel=1400, mic_amp=mic_amp, mic_n=8000)
    hold.mark_closed()
    reader.set(taxel=taxel_held)
    return hold.vote(camera)


def test_weighted_vote():
    assert not run(0, 9000, False)[0]  # a tie with the camera saying no: not held (Raman 2026-12-15, 0 of 4 kept)
    assert not run(1400, 9000, False)[0]  # mic alone does not make a hold
    assert run(1400, 100, True)[0] is True  # the camera counts twice: alone it is enough (held white plugs)


def test_no_finger_stream_means_camera():
    hold = hold_fusion.HoldSensors(type("R", (), {"latest": lambda self: None})())
    hold.mark_air()
    hold.mark_contact()
    hold.mark_closed()
    assert hold.vote(True) == (True, {"votes": {"camera": True}, "taxel_change": None, "mic_rms": None, "taxel_change_map": None})
