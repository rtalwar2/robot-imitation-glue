import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("cv2")
register_holes = pytest.importorskip("robot_imitation_glue.ur5station.plugs.register_holes")

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


class FakeCamera:
    """Frame n is filled with n (colour) and its depth with n, like WristCamera's get_bgr() / get_depth() pair."""

    name = "fake camera"

    def __init__(self, depth=True, fail_after=None):
        self.depth = depth
        self.n = 0
        self.fail_after = fail_after

    def get_bgr(self):
        import time

        time.sleep(0.01)
        self.n += 1
        if self.fail_after is not None and self.n > self.fail_after:
            raise RuntimeError("camera gone")
        return np.full((36, 64, 3), self.n % 256, np.uint8)

    def get_depth(self):
        return np.full((36, 64), float(self.n), np.float32)

    def intrinsics_matrix(self):
        return np.eye(3)


def test_recorded_camera_returns_fresh_matching_frames_and_writes_video(tmp_path):
    path = tmp_path / "sub" / "wrist.mkv"
    camera = register_holes.RecordedCamera(FakeCamera(), path)
    try:
        values = []
        for _ in range(5):
            image = camera.get_bgr()
            depth = camera.get_depth()
            assert image.shape == (36, 64, 3)
            assert float(depth[0, 0]) == float(image[0, 0, 0])  # the depth of the same grab
            values.append(int(image[0, 0, 0]))
        assert values == sorted(set(values))  # every call gets a newer frame
        assert np.array_equal(camera.intrinsics_matrix(), np.eye(3))
    finally:
        camera.close()
    n_times = len(open(f"{path}.times.txt").read().split())
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
         "stream=nb_read_frames,width,height", "-of", "csv=p=0", str(path)], capture_output=True, text=True,
    )  # fmt: skip
    width, height, n_frames = (int(v) for v in probe.stdout.strip().split(","))
    assert (width, height) == (64, 36)
    assert n_frames == n_times >= 5


def test_recorded_camera_raises_when_the_camera_fails(tmp_path):
    camera = register_holes.RecordedCamera(FakeCamera(fail_after=3), tmp_path / "wrist.mkv")
    try:
        with pytest.raises(RuntimeError, match="camera gone"):
            for _ in range(10):
                camera.get_bgr()
    finally:
        camera.close()


def test_open_wrist_camera_without_recording_is_the_plain_camera(monkeypatch):
    monkeypatch.setattr(register_holes, "WristCamera", lambda depth: FakeCamera(depth))
    camera, close = register_holes.open_wrist_camera(None)
    assert isinstance(camera, FakeCamera)
    close()
