import numpy as np
import pytest

from robot_imitation_glue.ur5station.plugs import grasp_planning as gp


def _ellipse_points(center, a, b, angle_deg, n=4000, z=0.005, seed=0):
    rng = np.random.default_rng(seed)
    r = np.sqrt(rng.uniform(0, 1, n))
    t = rng.uniform(0, 2 * np.pi, n)
    local = np.column_stack([a * r * np.cos(t), b * r * np.sin(t)])
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    xy = local @ np.array([[c, s], [-s, c]]) + center
    return np.column_stack([xy, np.full(n, z)])


DOWN = np.diag([1.0, -1.0, -1.0])  # tool z pointing down, tool x along base x


def test_geometry_recovers_center_axis_and_extents():
    points = _ellipse_points([0.15, -0.3], 0.017, 0.012, 30)
    g = gp.plug_geometry(points)
    np.testing.assert_allclose(g["center"][:2], [0.15, -0.3], atol=5e-4)
    assert abs(abs(g["major_axis_xy"] @ gp.unit(np.radians(30))) - 1) < 1e-3
    assert abs(g["major_extent"] - 0.034) < 0.002 and abs(g["minor_extent"] - 0.024) < 0.002


def test_oval_is_grasped_across_its_minor_axis():
    points = _ellipse_points([0.15, -0.3], 0.017, 0.012, 30)
    g = gp.plug_geometry(points)
    plan = gp.plan_grasp("big_oval_black", g, np.empty((0, 2)), DOWN, "x", 0.015, 0.008, 0.0829)
    assert abs(plan["closing_xy"] @ g["major_axis_xy"]) < 1e-6  # perpendicular to the principal axis
    assert abs(plan["open_width"] - (g["minor_extent"] + 0.016)) < 1e-9
    np.testing.assert_allclose(plan["rotation"][:, 0][:2], plan["closing_xy"], atol=1e-9)  # finger axis = tool x
    np.testing.assert_allclose(plan["rotation"][:, 2], [0, 0, -1], atol=1e-9)
    assert np.degrees(plan["wrist_turn_rad"]) <= 90 + 1e-6  # the closer of the two finger orientations


def test_round_plug_closes_towards_the_free_side():
    plug = _ellipse_points([0.0, 0.0], 0.012, 0.012, 0)
    neighbours = np.vstack(
        [_ellipse_points([0.035, 0.0], 0.012, 0.012, 0)[:, :2], _ellipse_points([-0.035, 0.0], 0.012, 0.012, 0)[:, :2]]
    )  # left and right are blocked, above and below are free
    plan = gp.plan_grasp("big_round_black", gp.plug_geometry(plug), neighbours, DOWN, "x", 0.015, 0.008, 0.0829)
    assert abs(plan["closing_xy"][1]) > 0.95
    assert plan["clearance"] > 0.01


def test_blocked_fingers_have_negative_clearance_and_finger_axis_y():
    plug = gp.plug_geometry(_ellipse_points([0.0, 0.0], 0.012, 0.012, 0))
    neighbour = _ellipse_points([0.03, 0.0], 0.012, 0.012, 0)[:, :2]
    assert gp.finger_clearance(plug["center"][:2], [1.0, 0.0], 0.04, 0.015, neighbour) < 0
    rotation = gp.tool_rotation([0.0, 1.0], "y")
    np.testing.assert_allclose(rotation[:, 1], [0, 1, 0], atol=1e-12)
    assert np.isclose(np.linalg.det(rotation), 1.0)


def test_mask_points_on_plane_hits_the_plane():
    intrinsics = np.array([[930.0, 0, 640], [0, 930.0, 360], [0, 0, 1]])
    camera = np.eye(4)
    camera[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking straight down
    camera[:3, 3] = [0.1, -0.3, 0.32]
    mask = np.zeros((720, 1280), bool)
    mask[350:371, 630:651] = True
    points = gp.mask_points_on_plane(mask, intrinsics, camera, 0.01)
    np.testing.assert_allclose(points[:, 2], 0.01, atol=1e-12)
    np.testing.assert_allclose(points[:, :2].mean(0), [0.1, -0.3], atol=1e-4)


@pytest.mark.parametrize(
    "major_mm, minor_mm, expected",
    [
        # measured on the 2026-10-28 plate view (see grasp_planning's thresholds)
        (26.2, 20.6, "small_oval_black"),
        (27.7, 24.5, "small_oval_black"),
        (30.0, 29.5, "big_round_black"),
        (31.2, 31.1, "big_round_black"),
        (34.3, 30.9, "big_oval_black"),
        (36.8, 31.1, "big_oval_black"),
        (31.0, 28.5, "big_oval_black"),  # round size but clearly elongated
        (12.0, 10.0, None),  # fragment
        (55.0, 30.0, None),  # two plugs merged
        (40.0, 22.0, None),  # far too elongated for one plug
    ],
)
def test_classify_black_plug_by_measured_size(major_mm, minor_mm, expected):
    geometry = {"major_extent": major_mm / 1000, "minor_extent": minor_mm / 1000}
    assert gp.classify_black_plug(geometry) == expected


def geometries(*sizes_mm):
    return [{"major_extent": a / 1000, "minor_extent": b / 1000} for a, b in sizes_mm]


def test_three_black_plugs_typed_by_area_rank():
    # 2026-11-06 18:07 (new light): the big round plug measured elongated and was typed big oval on its own
    measured = geometries((33.8, 31.1), (26.9, 21.4), (30.0, 26.8), (19.3, 12.2))  # + a fragment in the foam
    assert gp.classify_black_plug(measured[2]) == "big_oval_black"
    assert gp.classify_black_plugs(measured) == ["big_oval_black", "small_oval_black", "big_round_black", None]


def test_black_plugs_typed_by_absolute_size_unless_exactly_three_are_clearly_apart():
    two = geometries((30.0, 29.5), (34.3, 30.9))  # one plug in the hole: no ranking
    assert gp.classify_black_plugs(two) == ["big_round_black", "big_oval_black"]
    too_close = geometries((26.2, 20.6), (30.0, 29.5), (30.4, 29.8))  # two similar plugs: ranking not trusted
    assert gp.classify_black_plugs(too_close) == [gp.classify_black_plug(g) for g in too_close]
