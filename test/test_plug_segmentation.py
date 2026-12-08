from pathlib import Path

import cv2
import numpy as np
import pytest

from robot_imitation_glue.ur5station.plugs import plug_segmentation


def _hsv(h, s, v):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def _tray_image():
    """Wooden tray on a grey floor with the rig's plugs (sizes from the 2026-12-08 plate view) and a dark rail."""
    rng = np.random.default_rng(0)
    image = np.full((720, 1280, 3), (150, 160, 160), np.uint8)
    cv2.rectangle(image, (370, 20), (860, 700), _hsv(19, 255, 75), -1)
    cv2.line(image, (1000, 0), (1000, 700), (20, 20, 20), 8)
    cv2.ellipse(image, (470, 240), (36, 31), 0, 0, 360, _hsv(30, 200, 25), -1)  # slotted (big oval)
    cv2.circle(image, (560, 360), 29, _hsv(30, 200, 25), -1)  # big round
    cv2.circle(image, (680, 380), 24, _hsv(30, 200, 25), -1)  # small
    cv2.circle(image, (690, 260), 18, _hsv(32, 88, 191), -1)  # white
    image = np.clip(image + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(image, (3, 3), 0)


def test_segment_plugs_finds_the_plugs_on_the_tray_only():
    plugs = plug_segmentation.segment_plugs(_tray_image())
    assert len(plugs) == 4
    white = [p for p in plugs if p["type_id"] == 0]
    assert len(white) == 1 and white[0]["color"] == "white"
    black = sorted((p for p in plugs if p["type_id"] != 0), key=lambda p: p["area_px"])
    assert [p["type_id"] for p in black] == [1, 2, 3]
    assert [round(p["center_px"][0]) // 10 for p in black] == [68, 56, 47]
    assert plug_segmentation.to_json(plugs)[0]["number"] == 0


DATA = Path(__file__).parent / "data" / "plug_tray"


@pytest.mark.parametrize(
    "name, black_px, n_white",
    [
        ("warm_3plugs.jpg", [(469, 331), (734, 417)], 1),
        ("warm_4plugs.jpg", [(469, 236), (559, 358), (682, 379)], 1),
        ("cool_fingers_closed.jpg", [(552, 374), (712, 440)], 0),  # third plug hidden by a closed finger
        ("cool_3black_white.jpg", [(552, 310), (562, 495), (720, 445)], 1),  # small plug among dark wood grain
    ],
)
def test_real_tray_frames(name, black_px, n_white):
    plugs = plug_segmentation.segment_plugs(cv2.imread(str(DATA / name)))
    black = sorted(p["center_px"] for p in plugs if p["color"] == "black")
    assert len(black) == len(black_px)
    for (x, y), (ex, ey) in zip(black, sorted(black_px)):
        assert abs(x - ex) < 10 and abs(y - ey) < 10
    assert sum(p["color"] == "white" for p in plugs) == n_white
