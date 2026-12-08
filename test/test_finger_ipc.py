from types import SimpleNamespace

import numpy as np

from robot_imitation_glue.ur5station.plugs import finger_ipc


def _mic(n, t, start):
    left = np.arange(start, start + n, dtype=np.int16)
    return SimpleNamespace(kind="mic", host_time=t, left=left, right=-left, sample_rate=16000)


def test_mic_ring_keeps_every_sample_across_the_wrap():
    frame = finger_ipc.FingerFrame.empty()
    count, got = 0, []
    for k in range(80):  # 80 * 512 samples > MIC_RING: wraps
        frame.add(_mic(512, float(k), k * 512 % 30000))
        if k % 3 == 0:  # a reader polling slower than the blocks arrive
            audio, count = finger_ipc.mic_since(frame, count)
            got.append(audio)
    audio, count = finger_ipc.mic_since(frame, count)
    got.append(audio)
    audio = np.concatenate(got, axis=1)
    assert count == 80 * 512 and audio.shape == (2, 80 * 512)
    expected = np.concatenate([np.arange(k * 512 % 30000, k * 512 % 30000 + 512) for k in range(80)]).astype(np.int16)
    assert np.array_equal(audio[0], expected) and np.array_equal(audio[1], -expected)


def test_frame_keeps_latest_per_modality():
    frame = finger_ipc.FingerFrame.empty()
    frame.add(SimpleNamespace(kind="matrix", host_time=1.0, base="10k", values=np.full((4, 4), 7, np.uint16)))
    frame.add(SimpleNamespace(kind="tof", host_time=2.0, depth_mm=np.full((8, 8), 55, np.float32), temperature_c=30))
    frame.add(SimpleNamespace(kind="camera", host_time=3.0, image=np.full((320, 320), 9, np.uint8)))
    frame.add(SimpleNamespace(kind="log", host_time=9.0, text="hi"))
    assert frame.matrix[1].max() == 7 and frame.matrix_time[1] == 1.0 and frame.matrix[0].max() == 0
    assert frame.tof_mm.max() == 55 and frame.camera.max() == 9 and frame.time[0] == 3.0
    assert frame.copy().matrix is not frame.matrix
