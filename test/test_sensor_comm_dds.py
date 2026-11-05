"""The SensorCommDDS data conversions (no DDS)."""

import numpy as np

from robot_imitation_glue.hardware import sensor_comm_dds as dds


def test_spectrogram_stored_like_the_bottle_experiment():
    fbank = np.array([[-20.0, 40.0], [10.0, 70.0]], dtype=np.float32)  # (time, mel)
    stored = dds.spectrogram_to_stored(fbank)
    assert stored.shape == (2, 2, 3) and stored.dtype == np.float32
    np.testing.assert_allclose(stored[:, :, 0], [[0.0, 1.0], [0.5, 1.5]])  # (fbank + 20) / 60, not clipped
    assert np.array_equal(stored[:, :, 0], stored[:, :, 2])
    rgb = dds.spectrogram_to_rgb(fbank)
    assert rgb.shape == (2, 2, 3) and rgb.dtype == np.uint8  # (mel, time) for viewing


def test_tof_observation_orders_sensors_and_marks_missing():
    frames = {
        0x7C: (np.full(64, 3.0), np.full(64, 5.0), np.ones(64)),
        0x46: (np.full(64, 1.0), np.full(64, 9.0), np.ones(64)),
    }
    obs = dds.tof_observation(frames, [0.05, np.inf, 0.1])
    assert obs["tof_distance_mm"].shape == (192,)
    np.testing.assert_allclose(obs["tof_distance_mm"][:64], 1.0)  # 0x46 first
    assert np.isnan(obs["tof_distance_mm"][64:128]).all()  # 0x4c never seen
    np.testing.assert_allclose(obs["tof_distance_mm"][128:], 3.0)
    np.testing.assert_allclose(obs["tof_age_s"], [0.05, 1e3, 0.1])
