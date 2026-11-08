"""eval_plug_policy: the policy observation (as prepare_dataset --state relative_eef builds it) and the stop rules."""

import numpy as np
import pytest

pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

from robot_imitation_glue.preprocessing import euler_state_to_rot6d_pose, euler_state_to_se3  # noqa: E402
from robot_imitation_glue.ur5station.plugs import eval_plug_policy as ev  # noqa: E402

HOLE = np.eye(4)
HOLE[:3, 3] = [0.40, 0.20, 0.09]
HOLE[:3, :3] = np.diag([1.0, -1.0, -1.0])  # normal along -z


def _observation(z, wrench_z=2.0):
    robot_pose = np.array([0.40, 0.20, z, np.pi, 0.0, 0.0], dtype=np.float32)
    return {
        "robot_pose": robot_pose,
        "gripper_state": np.array([0.01], dtype=np.float32),
        "wrench_corrected": np.array([0, 0, wrench_z, 0, 0, 0], dtype=np.float32),
        "wrist_image": np.zeros((180, 320, 3), dtype=np.uint8),
        "scene_image": np.zeros((180, 320, 3), dtype=np.uint8),
        "spectogram_values": np.full((298, 128, 3), 1.2, dtype=np.float32),
    }


def test_policy_observation_is_the_relative_eef_state():
    observation = ev.PolicyObservation()
    assert observation.state_dim == 21
    first = observation.step(_observation(0.20), HOLE)
    second = observation.step(_observation(0.19, wrench_z=-30.0), HOLE)
    identity = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    np.testing.assert_allclose(first[ev.STATE_KEY][:9], identity, atol=1e-6)  # first step: its own previous pose
    # the previous pose is 1 cm higher: with the gripper pointing down that is -1 cm along the tool z axis
    np.testing.assert_allclose(second[ev.STATE_KEY][:9], [0, 0, -0.01, 1, 0, 0, 0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(second[ev.EEF_POSE_KEY], euler_state_to_rot6d_pose(_observation(0.19)["robot_pose"]))
    hole_in_tcp = np.linalg.inv(euler_state_to_se3(_observation(0.19)["robot_pose"])) @ HOLE
    np.testing.assert_allclose(second[ev.STATE_KEY][10:12], hole_in_tcp[:2, 3], atol=1e-6)  # hole x, y (no z)
    np.testing.assert_allclose(second[ev.STATE_KEY][12:15], hole_in_tcp[:3, 2], atol=1e-6)  # its normal
    np.testing.assert_allclose(second[ev.STATE_KEY][15:], [0, 0, -30, 0, 0, 0])
    assert second[ev.AUDIO_KEY].max() == 1.0  # clipped as the video-stored training data
    observation.reset()
    np.testing.assert_allclose(observation.step(_observation(0.15), HOLE)[ev.STATE_KEY][:9], identity, atol=1e-6)


def test_lerobot_observation_preprocessor_layout():
    batch = ev.lerobot_observation_preprocessor(ev.PolicyObservation().step(_observation(0.2), HOLE))
    assert batch[ev.WRIST_KEY].shape == (1, 3, 180, 320) and batch[ev.WRIST_KEY].dtype == torch.float32
    assert batch[ev.AUDIO_KEY].shape == (1, 3, 298, 128)
    assert batch[ev.STATE_KEY].shape == (1, 21) and batch[ev.EEF_POSE_KEY].shape == (1, 9)


def test_rollout_stop_reasons():
    pose = euler_state_to_se3(_observation(0.15)["robot_pose"])
    ok = _observation(0.15)
    assert ev.rollout_stop_reason(ok, pose, pose, HOLE, 1.0) is None
    assert "force" in ev.rollout_stop_reason(_observation(0.15, wrench_z=-150), pose, pose, HOLE, 1.0)
    far = pose.copy()
    far[2, 3] += 0.05
    assert "step" in ev.rollout_stop_reason(ok, far, pose, HOLE, 1.0)
    away = pose.copy()
    away[0, 3] += 0.30
    assert "hole" in ev.rollout_stop_reason(ok, away, away, HOLE, 1.0)
    assert "time" in ev.rollout_stop_reason(ok, pose, pose, HOLE, ev.MAX_ROLLOUT_S + 1)


def test_scene_image_only_for_policies_that_use_it():
    with_scene = ev.PolicyObservation(include_scene=True).step(_observation(0.2), HOLE)
    without = ev.PolicyObservation(include_scene=False).step(_observation(0.2), HOLE)
    assert ev.SCENE_KEY in with_scene and ev.SCENE_KEY not in without
