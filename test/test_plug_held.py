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


def test_black_plug_lost_check_is_the_sam3_camera_vote(monkeypatch):
    """2026-12-15: a fixed dark threshold dropped held plugs in bright light and kept empty fingers held in dim light;
    black plugs now use the hold vote's SAM 3 check (no error on 463 frames under changing light)."""
    import numpy as np

    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as p

    seen = []
    monkeypatch.setattr(p.grasp_plug, "plug_in_gripper",
                        lambda image, color, threshold=0.2: seen.append((color, threshold)) or color == "black")
    image = np.zeros((720, 1280, 3), np.uint8)
    assert p.still_held(image, "big_round_black") and p.still_held(image, "big_oval_black")
    assert seen == [("black", p.LOST_SAM3_THRESHOLD)] * 2 and p.LOST_SAM3_THRESHOLD < 0.12  # the oval's lowest held score


def test_white_plug_lost_check_is_sam3_with_its_low_threshold(monkeypatch):
    """2026-12-15: the pale-pixel test called 28 of 225 empty frames held; white now: SAM 3 "white round cap" only."""
    import numpy as np

    from robot_imitation_glue.ur5station.plugs import grasp_plug, plug_sam3
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as p

    x0, y0, x1, y1 = grasp_plug.HELD_ROI
    plug = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cx, cy = grasp_plug.HELD_PLUG_PX[0] - x0, grasp_plug.HELD_PLUG_PX[1] - y0
    plug[cy - 70:cy + 70, cx - 70:cx + 70] = 255  # 19600 px, centred
    calls = []

    def masks(image, prompt, threshold):
        calls.append((prompt, threshold))
        return [(plug, 0.06)] if threshold <= 0.06 else []

    monkeypatch.setattr(plug_sam3, "masks", masks)
    monkeypatch.setattr(grasp_plug, "white_between_fingers", lambda image: True)  # pale pixels no longer decide
    image = np.zeros((720, 1280, 3), np.uint8)
    assert p.still_held(image, "white")
    assert calls == [(p.HELD_PROMPT_WHITE, p.WHITE_LOST_SAM3_THRESHOLD)]
    monkeypatch.setattr(plug_sam3, "masks", lambda image, prompt, threshold: [])
    assert not p.still_held(image, "white")
