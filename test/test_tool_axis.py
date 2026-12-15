"""CPU-only check of the tool view's long-axis readout: a synthetic SAM 3 stick mask at a known angle (no camera)."""

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import plug_sam3
from robot_imitation_glue.ur5station.plugs import plug_tool_insert as p


def test_locate_tool_reads_the_long_axis_and_publishes_the_arrow_frame(monkeypatch, tmp_path):
    truth = 30.0
    camera_pose = np.eye(4)  # straight down above the holder: camera z = -base z, x along base x
    camera_pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
    camera_pose[:3, 3] = [*p.TOOL_XY, p.TABLE_Z + p.TOOL_VIEW_HEIGHT_M]
    intrinsics = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
    image = np.zeros((720, 1280, 3), np.uint8)

    # the stick's flange box on the flange-top plane, sized from the detector's own ranges
    length, width = np.mean(p.TOOL_LONG_RANGE_M), np.mean(p.TOOL_SHORT_RANGE_M)
    assert length / width >= p.TOOL_MIN_ASPECT
    rad = np.radians(truth)
    u, v = np.array([np.cos(rad), np.sin(rad)]), np.array([-np.sin(rad), np.cos(rad)])
    centre = np.asarray(p.TOOL_XY) + [0.002, -0.001]  # off the holder centre, within TOOL_MAX_OFFSET_M
    corners = [centre + a * length / 2 * u + b * width / 2 * v for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    px = np.array([p.project(camera_pose, intrinsics, [*c, p.TOOL_FLANGE_TOP_Z]) for c in corners])
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(px).astype(np.int32)], 1)
    monkeypatch.setattr(plug_sam3, "masks", lambda image, prompt, threshold: [(mask, 0.9)])

    published = []
    listener = lambda entity, bgr: published.append((entity, bgr))  # noqa: E731
    p.dashboard.image_listeners.append(listener)
    try:
        xy, deg = p.locate_tool(image, camera_pose, intrinsics, tmp_path)
    finally:
        p.dashboard.image_listeners.remove(listener)

    assert np.allclose(xy, p.TOOL_XY)  # the grasp keeps the fixed holder centre
    assert abs((deg - truth + 90.0) % 180.0 - 90.0) < 2.0
    frames = [bgr for entity, bgr in published if entity == "step/tool_view"]
    assert frames and (frames[-1][..., 2] > 200).any()  # the red arrow was drawn on the (black) frame
    assert (tmp_path / "tool_view_found.png").exists()
