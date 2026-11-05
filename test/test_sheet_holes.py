import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot_imitation_glue.ur5station.plugs import sheet_holes


def _pose(rotvec, translation):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    pose[:3, 3] = translation
    return pose


def test_average_poses_recovers_mean_and_spread():
    rng = np.random.default_rng(0)
    true = _pose([0.3, -0.2, 1.0], [0.5, -0.1, 0.05])
    noisy = [true @ _pose(rng.normal(0, np.radians(0.5), 3), rng.normal(0, 0.0005, 3)) for _ in range(50)]
    mean, position_std_mm, rotation_spread_deg = sheet_holes.average_poses(noisy)
    assert np.linalg.norm(mean[:3, 3] - true[:3, 3]) < 0.0005
    assert sheet_holes.rotation_angle_deg(mean[:3, :3], true[:3, :3]) < 0.3
    assert 0.3 < position_std_mm < 1.5
    assert 0.3 < rotation_spread_deg < 3.0


def test_sheet_pose_is_invariant_to_moving_the_sheet():
    big = _pose([0.1, 0.0, 0.4], [0.6, 0.2, 0.0])
    hole_in_sheet = _pose([0.0, 0.3, 0.0], [0.12, -0.05, 0.01])  # normal tilted 0.3 rad from the big tag's
    moved = _pose([0.0, 0.0, 0.7], [-0.2, 0.1, 0.03])  # the whole sheet moved rigidly in the base frame
    registry = sheet_holes.new_registry(3, 0.1, 7, 0.031, "cam.json")
    registry["big_marker"]["pose_in_base"] = (moved @ big).tolist()
    registry["holes"].append(sheet_holes.make_hole(0, moved @ big @ hole_in_sheet, 15, 0.2, 0.5))
    sheet_holes.update_sheet_poses(registry)
    np.testing.assert_allclose(registry["holes"][0]["pose_in_sheet"], hole_in_sheet, atol=1e-9)
    assert abs(sheet_holes.normal_angle_deg(big, big @ hole_in_sheet) - np.degrees(0.3)) < 1e-6


def test_registry_round_trip(tmp_path):
    registry = sheet_holes.new_registry(None, 0.1, None, 0.031, "cam.json")
    registry["holes"].append(sheet_holes.make_hole(0, np.eye(4), 15, 0.2, 0.5, pose_in_sheet_same_image=np.eye(4)))
    path = tmp_path / "plugs" / "holes.json"
    sheet_holes.save_registry(registry, path)
    assert sheet_holes.load_registry(path) == registry


def test_marker_reader_tells_big_and_small_tag_apart_by_polarity():
    import cv2

    from robot_imitation_glue.ur5station.plugs.register_holes import MarkerReader

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    image = np.full((720, 1280), 200, np.uint8)
    # big sheet tag: id 1 printed in negative inside a black frame, like the real one; small tag: a normal id 1
    big = 255 - cv2.aruco.generateImageMarker(dictionary, 1, 300)
    image[150:510, 150:510] = 0
    image[180:480, 180:480] = big
    image[280:440, 780:940] = 255
    image[300:420, 800:920] = cv2.aruco.generateImageMarker(dictionary, 1, 120)
    image = cv2.GaussianBlur(image, (5, 5), 1.0)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    intrinsics = np.array([[930.0, 0, 640], [0, 930.0, 360], [0, 0, 1]])
    pytest_importorskip_airo()
    poses, _ = MarkerReader(intrinsics, big_size=0.1, small_size=0.031).read(image)
    assert poses["big"] is not None and poses["small"] is not None
    assert abs(poses["big"][2, 3] - 0.1 * 930 / 300) < 0.005  # 300 px wide at fx 930 -> 0.31 m away
    assert abs(poses["small"][2, 3] - 0.031 * 930 / 120) < 0.005
    assert poses["big"][0, 3] < poses["small"][0, 3]  # the big tag is the left one


def pytest_importorskip_airo():
    import pytest

    pytest.importorskip("airo_camera_toolkit")


def test_implied_scale_recovers_true_marker_size():
    marker = np.array([0.4, -0.2, -0.08])
    true_over_assumed = 0.85  # e.g. a 8.5 cm tag entered as 10 cm
    cameras = [np.array([0.3, -0.25, 0.45]), np.array([0.55, -0.05, 0.35])]
    # each view overestimates the distance along its own ray by 1 / 0.85
    estimates = [c + (marker - c) / true_over_assumed for c in cameras]
    scale = sheet_holes.implied_scale(cameras[0], estimates[0], cameras[1], estimates[1])
    assert abs(scale - true_over_assumed) < 1e-9
    assert sheet_holes.implied_scale(cameras[0], estimates[0], cameras[0] + 0.01, estimates[0]) is None


def test_hover_pose_points_into_hole_and_keeps_yaw():
    hole = _pose([0.2, -0.1, 0.0], [0.4, -0.3, 0.05])  # normal tilted ~13 deg
    current = _pose([np.pi, 0.0, 0.0], [0.3, -0.2, 0.4])  # tool z pointing down
    current[:3, :3] = current[:3, :3] @ Rotation.from_euler("z", 40, degrees=True).as_matrix()
    target = sheet_holes.hover_pose(hole, current, 0.15)
    np.testing.assert_allclose(target[:3, 2], -hole[:3, 2], atol=1e-9)
    np.testing.assert_allclose(target[:3, 3], hole[:3, 3] + 0.15 * hole[:3, 2], atol=1e-9)
    assert abs(sheet_holes.height_above_hole(hole, target[:3, 3]) - 0.15) < 1e-9
    # minimal rotation: the change of orientation equals the tilt between the tool axis and the approach axis
    tilt = np.degrees(np.arccos(current[:3, 2] @ -hole[:3, 2]))
    assert abs(sheet_holes.rotation_angle_deg(current[:3, :3], target[:3, :3]) - tilt) < 1e-6
    np.testing.assert_allclose(target[:3, :3] @ target[:3, :3].T, np.eye(3), atol=1e-9)


def test_hover_pose_handles_tool_pointing_away():
    hole = _pose([0.0, 0.0, 0.0], [0.4, 0.0, 0.0])
    current = _pose([0.0, 0.0, 0.0], [0.4, 0.0, 0.3])  # tool z pointing up, away from the hole
    target = sheet_holes.hover_pose(hole, current, 0.1)
    np.testing.assert_allclose(target[:3, 2], [0, 0, -1], atol=1e-9)
    assert np.linalg.det(target[:3, :3]) > 0.999


def test_hole_pose_follows_the_moved_sheet():
    big = _pose([0.1, 0.0, 0.4], [0.6, 0.2, 0.0])
    hole_in_sheet = _pose([0.0, 0.2, 0.0], [0.12, -0.05, 0.01])
    registry = sheet_holes.new_registry(1, 0.077, 8, 0.031, "cam.json")
    registry["big_marker"]["pose_in_base"] = big.tolist()
    registry["holes"].append(sheet_holes.make_hole(0, big @ hole_in_sheet, 15, 0.2, 0.5))
    sheet_holes.update_sheet_poses(registry)
    moved_big = _pose([0.0, 0.0, 0.5], [0.05, -0.1, 0.0]) @ big
    hole = sheet_holes.hole_pose_from_sheet(moved_big, registry["holes"][0])
    np.testing.assert_allclose(hole, moved_big @ hole_in_sheet, atol=1e-9)


def _registry_with_plugs(plugs):
    return {"holes": [{"index": i, "plug": plug} for i, plug in enumerate(plugs)]}


def test_resolve_target_hole_single_and_choice():
    registry = _registry_with_plugs(["small_oval_black", "big_oval_black", "white", "small_oval_black", None, "white"])
    assert sheet_holes.resolve_target_hole(registry, "big_oval_black") == 1
    assert sheet_holes.resolve_target_hole(registry, "white", 5) == 5
    assert sheet_holes.holes_for_plug(registry, "small_oval_black") == [0, 3]


def test_resolve_target_hole_refuses_ambiguous_or_wrong():
    registry = _registry_with_plugs(["small_oval_black", "big_oval_black", "white", "small_oval_black", None, "white"])
    with pytest.raises(ValueError, match=r"fits holes \[2, 5\]"):
        sheet_holes.resolve_target_hole(registry, "white")
    with pytest.raises(ValueError, match="does not take"):
        sheet_holes.resolve_target_hole(registry, "white", 1)
    with pytest.raises(ValueError, match="no registered hole"):
        sheet_holes.resolve_target_hole(registry, "big_round_black")


def test_plug_type_names_match_segmentation():
    from robot_imitation_glue.ur5station.plugs import grasp_planning

    assert set(grasp_planning.TYPE_NAMES.values()) == set(sheet_holes.PLUG_TYPES)
