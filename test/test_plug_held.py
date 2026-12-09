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
