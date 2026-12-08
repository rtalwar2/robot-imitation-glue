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
    ],
)
def test_real_tray_frames(name, black_px, white_px):
    plugs = plug_sam3.segment_plugs(cv2.imread(str(DATA / name)))
    for color, expected in (("black", black_px), ("white", white_px)):
        found = sorted(p["center_px"] for p in plugs if p["color"] == color)
        assert len(found) == len(expected), (color, found)
        for (x, y), (ex, ey) in zip(found, sorted(expected)):
            assert abs(x - ex) < 10 and abs(y - ey) < 10
