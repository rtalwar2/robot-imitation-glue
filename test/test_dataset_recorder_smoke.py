import numpy as np
import pytest

pytest.importorskip("lerobot.datasets.lerobot_dataset")

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from robot_imitation_glue.dataset_recorder import LeRobotDatasetRecorder


def test_recorded_episode_is_saved(tmp_path):
    """record_step must match lerobot's add_frame (the task is a key of the frame) and finalize the dataset."""
    obs = {"scene_image": np.zeros((16, 16, 3), dtype=np.uint8), "state": np.array([0.1, 0.2, 0.3], dtype=np.float32)}
    action = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    recorder = LeRobotDatasetRecorder(
        example_obs_dict=obs,
        example_action=action,
        root_dataset_dir=tmp_path / "dataset",
        dataset_name="test_dataset",
        fps=10,
        use_videos=False,
    )
    recorder.start_episode()
    for _ in range(3):
        recorder.record_step(obs, action)
    recorder.save_episode()
    assert recorder.n_recorded_episodes == 1
    assert recorder.lerobot_dataset.meta.total_frames == 3
    recorder.finish_recording()
    assert len(LeRobotDataset(repo_id="test_dataset", root=tmp_path / "dataset")) == 3


def test_depth_map_stored_as_lerobot_depth_video(tmp_path):
    """A 2-D float observation (metres) becomes a 12-bit depth video; lerobot decodes it in millimetres."""
    yy, xx = np.mgrid[0:48, 0:64]
    depth = (0.4 + 0.6 * xx / 64 + 0.01 * yy / 48).astype(np.float32)
    recorder = LeRobotDatasetRecorder(
        {"depth": depth, "s": np.zeros(2, np.float32)}, np.zeros(2, np.float32), tmp_path / "d", "d", fps=10
    )
    assert recorder.depth_keys == ["depth"] and "depth" in recorder.image_keys
    for _ in range(3):
        recorder.record_step({"depth": depth, "s": np.zeros(2, np.float32)}, np.zeros(2, np.float32))
    recorder.save_episode()
    recorder.finish_recording()

    dataset = LeRobotDataset("d", root=tmp_path / "d")
    assert dataset.meta.features["depth"]["info"]["is_depth_map"]
    decoded_mm = dataset[1]["depth"].numpy().squeeze()
    assert decoded_mm.shape == depth.shape
    assert np.abs(decoded_mm - 1000 * depth).max() < 2.0  # mm
