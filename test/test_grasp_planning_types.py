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
        (34.2, 31.1, "big_oval_black"),  # 2026-12-10: ratio 1.10, called round by a ratio threshold
        (32.7, 30.4, "big_round_black"),  # 2026-12-10: ratio 1.076 under glare, called oval by a ratio threshold
        (34.0, 31.4, "big_oval_black"),  # the lowest logged big-oval ratio (1.083)
        (33.5, 33.0, "big_round_black"),  # a large round mask
    ],
)
def test_classify_black_plug(major_mm, minor_mm, expected):
    geometry = {"major_extent": major_mm / 1000, "minor_extent": minor_mm / 1000}
    assert grasp_planning.classify_black_plug(geometry) == expected


@pytest.mark.parametrize(
    "major_mm, minor_mm, sure",
    [
        (31.3, 30.5, True),  # typical round
        (34.7, 31.0, True),  # typical big oval
        (32.7, 30.4, True),  # worst logged round
        (34.0, 31.4, True),  # worst logged big oval
        (33.4, 31.1, False),  # in between: closer look
        (27.4, 23.3, True),  # small oval
    ],
)
def test_classify_black_plug_sure(major_mm, minor_mm, sure):
    geometry = {"major_extent": major_mm / 1000, "minor_extent": minor_mm / 1000}
    assert grasp_planning.classify_black_plug_sure(geometry)[1] is sure
