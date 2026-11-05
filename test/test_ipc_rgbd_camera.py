"""RGB-D ipc camera: publisher process -> shared memory -> subscriber, with a fake depth camera (no hardware)."""

import time

import numpy as np
import pytest

pytest.importorskip("airo_ipc")
pytest.importorskip("airo_camera_toolkit")

from airo_camera_toolkit.interfaces import RGBDCamera  # noqa: E402

from robot_imitation_glue.hardware.ipc_camera import RGBDCameraPublisher, RGBDCameraSubscriber  # noqa: E402


class FakeRGBDCamera(RGBDCamera):
    def __init__(self):
        self.n = 0

    @property
    def resolution(self):
        return (64, 48)

    @property
    def fps(self):
        return 30

    def intrinsics_matrix(self):
        return np.eye(3)

    def grab_images(self):
        self.n += 1
        time.sleep(0.01)

    def retrieve_rgb_image(self):
        return np.full((48, 64, 3), 0.5, np.float32)

    def retrieve_rgb_image_as_int(self):
        return np.full((48, 64, 3), self.n % 256, np.uint8)

    def retrieve_depth_map(self):
        return np.full((48, 64), 0.001 * self.n, np.float32)

    def retrieve_depth_image(self):
        return np.zeros((48, 64, 3), np.uint8)


def make_fake_camera():
    return FakeRGBDCamera()


def test_rgbd_frames_reach_the_subscriber():
    publisher = RGBDCameraPublisher(make_fake_camera, "test_rgbd_rgb", "test_rgbd_resolution", 100)
    publisher.start()
    try:
        subscriber = RGBDCameraSubscriber("test_rgbd_resolution", "test_rgbd_rgb")
        deadline = time.time() + 10
        while time.time() < deadline:
            subscriber.grab_images()
            if getattr(subscriber, "_depth", None) is not None:
                break
            time.sleep(0.05)
        depth, rgb = subscriber.retrieve_depth_map(), subscriber.retrieve_rgb_image_as_int()
        assert depth.shape == (48, 64) and depth.dtype == np.float32 and rgb.shape == (48, 64, 3)
        # depth and colour come from the same grab
        assert np.isclose(depth[0, 0], 0.001 * rgb[0, 0, 0], atol=1e-6) or rgb[0, 0, 0] == 0
        assert abs(time.time() - subscriber.get_timestamp()) < 2.0
    finally:
        publisher.stop()
