"""The tag-search probe poses: find_sheet retries a rejected capture from these (2026-12-11, run 32)."""

import numpy as np

from robot_imitation_glue.ur5station.plugs.pick_lube_hover import TAG_PROBE_LOWER_M, TAG_PROBE_YAW_DEG, tag_probe_poses


def _stop():
    pose = np.eye(4)
    pose[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]  # tilted: tool z points along base x
    pose[:3, 3] = [-0.2, 0.1, 0.55]
    return pose


def test_probes_are_three_orthonormal_poses():
    probes = tag_probe_poses(_stop())
    assert [label.split()[0] for label, _ in probes] == ["yaw", "yaw", "lower"]
    for _, probe in probes:
        assert probe.shape == (4, 4)
        assert np.allclose(probe[:3, :3].T @ probe[:3, :3], np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(probe[:3, :3]), 1.0)


def test_yaw_probes_rotate_about_the_tool_z():
    stop = _stop()
    (label_a, a), (label_b, b), _ = tag_probe_poses(stop)
    for label, probe, sign in ((label_a, a, 1), (label_b, b, -1)):
        assert label == f"yaw {sign * TAG_PROBE_YAW_DEG:+.0f} deg"
        assert np.allclose(probe[:3, 3], stop[:3, 3])  # position stays
        assert np.allclose(probe[:3, 2], stop[:3, 2])  # and so does the tool z: the rotation is about it
        rel = stop[:3, :3].T @ probe[:3, :3]  # stop -> probe in the tool frame: the plain yaw
        assert np.allclose(rel[2], [0.0, 0.0, 1.0])
        assert np.isclose(np.degrees(np.arctan2(rel[1, 0], rel[0, 0])), sign * TAG_PROBE_YAW_DEG)


def test_lower_probe_drops_toward_the_sheet_only():
    stop = _stop()
    label, low = tag_probe_poses(stop)[2]
    assert label == f"lower {TAG_PROBE_LOWER_M * 1000:.0f} mm"
    assert np.allclose(low[:3, :3], stop[:3, :3])
    assert np.allclose(low[:3, :2], stop[:3, :2])
    assert np.isclose(low[2, 3], stop[2, 3] - TAG_PROBE_LOWER_M)
