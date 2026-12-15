from pathlib import Path

import cv2
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("SAM 3 needs CUDA", allow_module_level=True)
plug_sam3 = pytest.importorskip("robot_imitation_glue.ur5station.plugs.plug_sam3")

DATA = Path(__file__).parent / "data" / "plug_tray"


@pytest.mark.parametrize(
    "name, black_px, white_px",
    [
        ("warm_3plugs.jpg", [(469, 331), (734, 417)], [(694, 261)]),
        ("warm_4plugs.jpg", [(469, 236), (559, 358), (682, 379)], [(694, 262)]),
        ("cool_fingers_closed.jpg", [(552, 374), (712, 440)], []),
        ("cool_3black_white.jpg", [(552, 310), (562, 495), (720, 445)], [(716, 287)]),
        ("lone_white.jpg", [], [(546, 235)]),  # one white plug: "grommet" 0.36 < 0.4, found by WHITE_PROMPT (2026-12-15)
        ("white_missed_1black.jpg", [(681, 443)], [(633, 339)]),  # white missed in the 2026-12-12 demo
    ],
)
def test_real_tray_frames(name, black_px, white_px):
    plugs = plug_sam3.segment_plugs(cv2.imread(str(DATA / name)))
    for color, expected in (("black", black_px), ("white", white_px)):
        found = sorted(p["center_px"] for p in plugs if p["color"] == color)
        assert len(found) == len(expected), (color, found)
        for (x, y), (ex, ey) in zip(found, sorted(expected)):
            assert abs(x - ex) < 10 and abs(y - ey) < 10


LIGHT_PLUGS = [((544, 257), "black"), ((715, 280), "black"), ((577, 415), "black"), ((737, 424), "black"), ((499, 334), "white")]


@pytest.mark.parametrize("name", ["0056_03.74", "0058_03.87", "0063_04.20", "0081_05.40", "0130_08.67", "0145_09.67"])
def test_lamp_and_hand_over_the_tray(name):
    """Frames from a 10 s plate-view recording with a lamp and a hand over the tray (2026-12-08)."""
    plugs = plug_sam3.segment_plugs(cv2.imread(str(DATA / "lamp" / f"{name}.jpg")))
    assert len(plugs) == len(LIGHT_PLUGS)
    for (x, y), color in LIGHT_PLUGS:
        assert any(abs(p["center_px"][0] - x) < 15 and abs(p["center_px"][1] - y) < 15 and p["color"] == color for p in plugs)


HELD = Path(__file__).parent / "data" / "plug_held"


@pytest.mark.parametrize(
    "name, plug_type, held",
    [
        ("round_held_00000.jpg", "big_round_black", True),
        ("oval_held_low_00020.jpg", "big_oval_black", True),  # SAM 3 0.12: under the hold vote's 0.2
        ("oval_held_flash_00051.jpg", "big_oval_black", True),  # phone flash above the plug
        ("white_held_00010.jpg", "white", True),
        ("white_held_blue_00029.jpg", "white", True),  # LED panel beside the gripper turns the plug blue
        ("empty_round_bright_00135.jpg", "big_round_black", False),
        ("empty_round_bright_00135.jpg", "white", False),  # bright tray edge: the old pale-pixel test said held
        ("empty_round_panel_00090.jpg", "white", False),  # LED panel straight into the lens
        ("empty_white_00069.jpg", "white", False),  # at the white grip width; pale-pixel test said held
        ("empty_white_00000.jpg", "big_round_black", False),
    ],
)
def test_plug_lost_check_on_light_change_recordings(name, plug_type, held):
    """Frames held at home while the lights changed (2026-12-15, ~/volvo_scratch/hold_rec_20261215_*)."""
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as p

    assert p.still_held(cv2.imread(str(HELD / name)), plug_type) == held
