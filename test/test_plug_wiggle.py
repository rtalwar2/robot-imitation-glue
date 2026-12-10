import numpy as np
from scipy.spatial.transform import Rotation

from robot_imitation_glue.ur5station.plugs.plug_tool_insert import TOOL_TIP_OFFSET_XY_M, WIGGLE_RAMP_PERIODS, wiggle_pose


def _start():
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [170, 15, 40], degrees=True).as_matrix()
    pose[:3, 3] = [0.3, -0.4, 0.2]
    return pose


def test_tip_on_the_line_and_cone_angle():
    start, off, speed, deg, period = _start(), 0.055, 0.003, 3.0, 1.5
    normal = -start[:3, 2]
    lever = np.array([*TOOL_TIP_OFFSET_XY_M, off])  # the real tip, off the gripper axis
    tip0 = start[:3, 3] + start[:3, :3] @ lever
    for t in np.linspace(0, 6, 61):
        pose = wiggle_pose(start, normal, off, t, speed, deg, period)
        tip = pose[:3, 3] + pose[:3, :3] @ lever
        np.testing.assert_allclose(tip, tip0 - normal * speed * t, atol=1e-9)
        tilt = np.degrees(np.arccos(np.clip(pose[:3, 2] @ start[:3, 2], -1, 1)))
        want = deg * min(1.0, t / (WIGGLE_RAMP_PERIODS * period))
        assert abs(tilt - want) < 1e-6


def test_no_spin_about_the_stick():
    start, off, deg, period = _start(), 0.055, 3.0, 1.5
    for t in np.linspace(2, 6, 41):
        pose = wiggle_pose(start, -start[:3, 2], off, t, 0.0, deg, period)
        y = pose[:3, 1] - (pose[:3, 1] @ start[:3, 2]) * start[:3, 2]  # the slot direction seen along the hole axis
        spin = np.degrees(np.arccos(np.clip(y @ start[:3, 1] / np.linalg.norm(y), -1, 1)))
        assert spin < 0.2


def test_no_tilt_before_contact():
    start = _start()
    for t in (0.0, 1.0, 5.0):
        pose = wiggle_pose(start, -start[:3, 2], 0.055, t, 0.003, 3.0, 1.5, t_wiggle=-1.0)
        np.testing.assert_allclose(pose[:3, :3], start[:3, :3], atol=1e-12)


def test_ring_points_spacing_and_order():
    from robot_imitation_glue.ur5station.plugs.plug_tool_insert import ring_points

    p = np.array(ring_points(0.010, 0.009, 0.005))
    assert len(p) == 12
    d = np.linalg.norm(np.diff(p, axis=0, append=p[:1]), axis=1)
    assert d.max() < 0.0055 and d.min() > 0.0045  # even steps, closed ring
    np.testing.assert_allclose((p[:, 0] / 0.010) ** 2 + (p[:, 1] / 0.009) ** 2, 1.0, atol=1e-3)
