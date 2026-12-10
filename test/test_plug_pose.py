import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robot_imitation_glue.ur5station.plugs import plug_pose as pp

K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])


def hole():
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [3, -2, 40], degrees=True).as_matrix()
    pose[:3, 3] = [0.35, -0.3, 0.02]
    return pose


def render(centre, normal, cam, radii=(pp.HEAD_RADIUS_M, pp.HEAD_RADIUS_M), major=None):
    mask = np.zeros((720, 1280), np.uint8)
    rim = pp.rim(centre, normal, radii, major, count=400)
    cv2.fillPoly(mask, [np.round(pp.project(rim, cam, K)).astype(np.int32)], (255,))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea)


def test_fit_recovers_tilt_and_centre():
    h = hole()
    n0 = h[:3, 2]
    for tx, ty, dx, dy in [(0, 0, 0, 0), (10, 0, 3, -2), (-6, 8, -4, 1), (3, -12, 0, 5)]:
        normal = Rotation.from_euler("xy", [ty, tx], degrees=True).apply([0, 0, 1])  # in the hole frame
        normal = h[:3, :3] @ normal
        centre = h[:3, 3] + h[:3, :3] @ [dx / 1000, dy / 1000, 0.007]
        target = h[:3, 3] + pp.HEAD_ABOVE_HOLE_M * n0
        cams = [pp.view_pose(target, n0, np.array([1.0, 0, 0]), a) for a in (-45.0, 45.0)]
        contours = [render(centre, normal, c) for c in cams]
        c, n, rms, _ = pp.fit(contours, cams, K, h, (720, 1280))
        err_deg = np.degrees(np.arccos(np.clip(n @ normal, -1, 1)))
        assert err_deg < 1.5, (tx, ty, err_deg)
        assert np.linalg.norm(c - centre) < 0.0008, (tx, ty, np.linalg.norm(c - centre))
        assert rms < 1.0
        assert pp.usable(pp.summary(c, n, h, rms)) is None


def test_view_pose_looks_at_the_plug_30_deg_off():
    h = hole()
    n0 = h[:3, 2]
    target = h[:3, 3]
    for a in (-45.0, 45.0):
        cam = pp.view_pose(target, n0, np.array([1.0, 0, 0]), a)
        uv = pp.project(target[None], cam, K)[0]
        assert np.allclose(uv, [640, 360], atol=1e-6)
        assert abs(np.degrees(np.arccos(-cam[:3, 2] @ n0)) - pp.VIEW_TILT_DEG) < 1e-6
        assert np.allclose(cam[:3, :3].T @ cam[:3, :3], np.eye(3), atol=1e-9)


def test_fit_recovers_an_oval_and_its_turn():
    h = hole()
    n0 = h[:3, 2]
    radii = pp.HEADS["big_oval_black"][0]
    for tx, ty, turn in [(0, 0, 0), (8, -5, 10), (-10, 6, -8)]:
        normal = h[:3, :3] @ Rotation.from_euler("xy", [ty, tx], degrees=True).apply([0, 0, 1])
        major = h[:3, :3] @ Rotation.from_euler("z", turn, degrees=True).apply([1, 0, 0])
        centre = h[:3, 3] + h[:3, :3] @ [0.002, -0.001, 0.007]
        target = h[:3, 3] + pp.HEAD_ABOVE_HOLE_M * n0
        cams = [pp.view_pose(target, n0, np.array([1.0, 0, 0]), a) for a in (-45.0, 45.0)]
        contours = [render(centre, normal, c, radii, major) for c in cams]
        c, n, rms, axis = pp.fit(contours, cams, K, h, (720, 1280), radii, h[:3, 0])
        assert np.degrees(np.arccos(np.clip(n @ normal, -1, 1))) < 1.5, (tx, ty, turn)
        assert np.linalg.norm(c - centre) < 0.001
        m = major - (major @ normal) * normal
        assert np.degrees(np.arccos(min(1.0, abs(axis @ m) / np.linalg.norm(m)))) < 3.0, (tx, ty, turn)
        assert rms < 1.0
