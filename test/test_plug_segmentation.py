import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import plug_segmentation

ROI = (360, 0, 1030, 540)  # the synthetic plate below is laid out for this region


def _plate_image():
    """Grey plate with 3 small oval, 2 big round and 2 big oval black plugs and 3 white plugs (sizes as in the rig)."""
    rng = np.random.default_rng(0)
    image = np.full((720, 1280, 3), (140, 150, 150), np.uint8)
    image = np.clip(image + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
    for x in (450, 950):  # vertical rails like the aluminium profile behind the plate
        cv2.line(image, (x, 0), (x, 540), (90, 95, 95), 4)
    for cx, cy in ((450, 100), (600, 100), (750, 100)):
        cv2.ellipse(image, (cx, cy), (42, 35), 0, 0, 360, (30, 30, 30), -1)
    for cx, cy in ((450, 260), (620, 260)):
        cv2.circle(image, (cx, cy), 47, (30, 30, 30), -1)
    for cx, cy in ((800, 270), (950, 270)):
        cv2.ellipse(image, (cx, cy), (56, 47), 30, 0, 360, (30, 30, 30), -1)
    for cx, cy in ((450, 420), (600, 420), (750, 420)):
        cv2.circle(image, (cx, cy), 36, (200, 205, 205), -1)
    return cv2.GaussianBlur(image, (3, 3), 0)


def test_segment_plugs_finds_and_groups_all_plugs():
    plugs = plug_segmentation.segment_plugs(_plate_image(), roi=ROI)
    assert len(plugs) == 10
    by_type = {}
    for plug in plugs:
        by_type.setdefault(plug["type_id"], []).append(plug)
    assert sorted(len(v) for v in by_type.values()) == [2, 2, 3, 3]
    assert all(p["color"] == "white" for p in by_type[0])
    # black types ordered by size: 1 = small oval, 2 = big round, 3 = big oval
    assert {round(p["center_px"][1]) // 10 for p in by_type[1]} == {10}
    assert all(p["axis_ratio"] < 1.1 for p in by_type[2])
    assert all(p["area_px"] > 7000 for p in by_type[3])
    assert plug_segmentation.to_json(plugs)[0]["number"] == 0
