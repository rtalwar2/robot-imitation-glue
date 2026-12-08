import numpy as np
import pytest

pytest.importorskip("cv2")
align = pytest.importorskip("robot_imitation_glue.ur5station.plugs.align_scene_camera")


def test_scene_key_raw_and_prepared():
    assert align.scene_key({"scene_image": 0, "wrist_image": 0}) == "scene_image"
    assert align.scene_key({"observation.images.scene_image": 0}) == "observation.images.scene_image"
    with pytest.raises(KeyError):
        align.scene_key({"wrist_image": 0})


def test_to_hwc_uint8_from_chw_float():
    chw = np.zeros((3, 4, 5), np.float32)
    chw[0] = 1.0
    image = align.to_hwc_uint8(chw)
    assert image.shape == (4, 5, 3) and image.dtype == np.uint8
    assert image[..., 0].min() == 255 and image[..., 1:].max() == 0


def test_compose_overlay_and_difference():
    reference = np.full((180, 320, 3), 100, np.uint8)
    live = np.full((720, 1280, 3), 200, np.uint8)
    shown, score = align.compose(live, reference, alpha=0.5, size=(320, 180))
    assert shown.shape == (180, 320, 3) and score == pytest.approx(100)
    assert shown.mean() == pytest.approx(150, abs=1)
    shown, _ = align.compose(live, reference, alpha=0.5, difference=True, size=(320, 180))
    assert shown.mean() == pytest.approx(100, abs=1)
    _, score = align.compose(reference, reference, alpha=0.5, size=(320, 180))
    assert score == 0
