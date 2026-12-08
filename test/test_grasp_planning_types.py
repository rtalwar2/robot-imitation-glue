import pytest

from robot_imitation_glue.ur5station.plugs import grasp_planning


@pytest.mark.parametrize(
    "major_mm, minor_mm, expected",
    [
        (36.0, 31.0, "big_oval_black"),  # calipers
        (27.0, 23.0, "small_oval_black"),  # calipers
        (31.0, 31.0, "big_round_black"),
        (32.7, 31.3, "big_round_black"),  # measured on the tray, rim and grain make masks large
        (30.9, 25.6, "small_oval_black"),
        (38.5, 32.5, "big_oval_black"),
        (60.0, 31.0, None),  # two plugs merged
    ],
)
def test_classify_black_plug(major_mm, minor_mm, expected):
    geometry = {"major_extent": major_mm / 1000, "minor_extent": minor_mm / 1000}
    assert grasp_planning.classify_black_plug(geometry) == expected
