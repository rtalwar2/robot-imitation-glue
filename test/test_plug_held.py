from pathlib import Path

import cv2

from robot_imitation_glue.ur5station.plugs import grasp_plug

DATA = Path(__file__).parent / "data" / "plug_tray"


def test_held_plug_is_seen_between_the_fingertips():
    assert grasp_plug.plug_in_gripper(cv2.imread(str(DATA / "held_big_round.jpg")), "black")


def test_open_gripper_over_the_tray_holds_nothing():
    image = cv2.imread(str(DATA / "warm_4plugs.jpg"))
    assert not grasp_plug.plug_in_gripper(image, "black")
    assert not grasp_plug.plug_in_gripper(image, "white")


def test_held_white_plug_over_a_dark_tray_is_seen():
    assert grasp_plug.plug_in_gripper(cv2.imread(str(DATA / "held_white_dark_tray.png")), "white")


def test_held_plug_with_the_63mm_fingertip_is_seen():
    assert grasp_plug.plug_in_gripper(cv2.imread(str(DATA / "held_big_round_63mm.png")), "black")


def test_empty_gripper_above_plugs_holds_nothing():
    assert not grasp_plug.plug_in_gripper(cv2.imread(str(DATA / "empty_gripper_plugs_below.png")), "black")


def test_black_plug_held_in_a_bright_scene():
    """2026-12-15: after the robot move the scene was brighter and held black plugs read gray ~50: two were dropped."""
    import numpy as np

    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as p

    def photo(scene, box):
        im = np.full((720, 1280, 3), scene, np.uint8)
        x0, y0, x1, y1 = p.HELD_DARK_BOX
        im[y0:y1, x0:x1] = box
        return im

    assert p.still_held(photo(127, 52), "big_round_black")  # bright scene, held
    assert not p.still_held(photo(127, 120), "big_round_black")  # bright scene, empty
    assert p.still_held(photo(100, 4), "big_oval_black")  # as before
    assert not p.still_held(photo(37, 60), "big_oval_black")  # dim scene: never stricter than gray 50, not looser
