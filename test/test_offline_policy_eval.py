import numpy as np
import pytest

offline = pytest.importorskip("robot_imitation_glue.lerobot_dataset.offline_policy_eval")


def test_policy_observation_matches_the_live_format():
    frame = {
        offline.STATE_KEY: np.zeros(21, np.float32), offline.EEF_POSE_KEY: np.zeros(9, np.float32),
        offline.WRIST_KEY: np.ones((3, 4, 5), np.float32), offline.AUDIO_KEY: np.full((3, 6, 2), 0.5, np.float32),
    }  # fmt: skip
    observation = offline.policy_observation(frame, [offline.WRIST_KEY, offline.AUDIO_KEY])
    assert observation[offline.WRIST_KEY].shape == (4, 5, 3) and observation[offline.WRIST_KEY].dtype == np.uint8
    assert observation[offline.WRIST_KEY].max() == 255
    assert observation[offline.AUDIO_KEY].shape == (6, 2, 3) and observation[offline.AUDIO_KEY].dtype == np.float32
    assert offline.SCENE_KEY not in observation


class ReplayAgent:
    """Returns the recorded action shifted by 1 mm in x and a seated value that is late by 2 steps."""

    def __init__(self, actions):
        self.actions, self.step, self.resets = actions, 0, 0

    def reset(self):
        self.step, self.resets = 0, self.resets + 1

    def get_action(self, observation):
        action = self.actions[self.step].copy()
        action[0] += 0.001
        action[10] = self.actions[max(0, self.step - 2)][10]
        self.step += 1
        return action


def test_run_episode_and_metrics():
    actions = np.zeros((10, 11), np.float32)
    actions[6:, 10] = 1.0  # seated from step 6
    frames = [{"action": a, offline.STATE_KEY: np.zeros(21), offline.EEF_POSE_KEY: np.zeros(9)} for a in actions]
    agent = ReplayAgent(actions)
    predicted, recorded = offline.run_episode(agent, frames, 0, 10, inputs=[])
    assert agent.resets == 1 and predicted.shape == recorded.shape == (10, 11)
    m = offline.episode_metrics(predicted, recorded, fps=10)
    assert m["position_error_mm_mean"] == pytest.approx(1.0, abs=1e-3)
    assert m["seated_label_first_s"] == pytest.approx(0.6) and m["seated_predicted_first_s"] == pytest.approx(0.8)
    assert m["seated_accuracy"] == pytest.approx(0.8)
    assert "seated acc 0.80" in offline.metrics_line(m)


def test_run_name():
    assert (
        offline.run_name("outputs/train/plugs/dit_pooled_seat_wrist/policy_step100000.ckpt") == "dit_pooled_seat_wrist"
    )
    assert offline.run_name("outputs/train/plugs/x/checkpoints/100000/pretrained_model") == "x"


def test_rotation_error_is_the_angle_between_orientations():
    from scipy.spatial.transform import Rotation

    from robot_imitation_glue.lerobot_dataset.offline_policy_eval import rotation_error_deg

    a = Rotation.from_euler("xyz", [[10, 20, 30], [0, 0, 0]], degrees=True).as_matrix()
    b = a @ Rotation.from_euler("z", [[15], [90]], degrees=True).as_matrix()
    to6d = lambda m: np.concatenate([m[:, :, 0], m[:, :, 1]], axis=1)  # noqa: E731
    np.testing.assert_allclose(rotation_error_deg(to6d(a), to6d(b)), [15, 90], atol=1e-6)
