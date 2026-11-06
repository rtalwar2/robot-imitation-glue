"""prepare_dataset builds the chosen action space, state and cameras from the recorded absolute targets."""

import json

import numpy as np
import pytest

pytest.importorskip("lerobot.datasets.lerobot_dataset")

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

import robot_imitation_glue.lerobot_dataset.prepare_dataset as prepare  # noqa: E402
from robot_imitation_glue.collect_data import target_observation  # noqa: E402
from robot_imitation_glue.dataset_recorder import LeRobotDatasetRecorder  # noqa: E402
from robot_imitation_glue.preprocessing import (  # noqa: E402
    abs_se3_to_policy_action_converter,
    abs_se3_to_relative_policy_action_converter,
    euler_state_to_se3,
)

# per step: (translation of the target, change of the gripper width); the second step is idle
STEPS = [([0.01, 0, 0], -0.01), ([0, 0, 0], 0.0), ([0, 0.02, -0.01], -0.02), ([0, 0, 0.01], 0.0)]
START_STATE = np.array([0.1, -0.3, 0.2, np.pi, 0.1, -0.2, 0.08], dtype=np.float32)
START_JOINTS = np.array([0.0, -1.5, 1.5, -1.5, -1.5, 0.0], dtype=np.float32)


HOLE_IN_TCP = np.array([0.01, -0.02, 0.15, 0.0, 0.17, -0.98], dtype=np.float32)


def _image():
    return np.zeros((8, 8, 3), dtype=np.uint8)


def _observation(joints):
    return {
        "wrist_image": _image(),
        "scene_image": _image(),
        "state": START_STATE,
        "joints": joints.astype(np.float32),
        "gripper_state": START_STATE[6:],
        "hole_in_tcp": HOLE_IN_TCP,
    }


def _record(root, eef=True, n_episodes=2):
    """episodes as collect_data records them (EEF: relative action w.r.t. the previous target, joint: absolute)."""
    joints = START_JOINTS
    example = _observation(joints)
    if eef:
        example.update(target_observation(0.08, target_pose=np.eye(4)))
    else:
        example.update(target_observation(0.08, target_joints=joints))
    recorder = LeRobotDatasetRecorder(example, np.zeros(7, dtype=np.float32), root, "test", fps=10, use_videos=False)
    episodes = []
    for _ in range(n_episodes):
        recorder.start_episode()
        target, gripper, target_joints = euler_state_to_se3(START_STATE), float(START_STATE[6]), START_JOINTS
        poses, grippers, joint_targets = [], [], []
        for translation, gripper_change in STEPS:
            previous, previous_gripper = target, gripper
            target = target.copy()
            target[:3, 3] += translation
            gripper += gripper_change
            target_joints = target_joints + np.sum(translation)
            if eef:
                targets = target_observation(gripper, target_pose=target)
                action = abs_se3_to_relative_policy_action_converter(previous, previous_gripper, target, gripper)
            else:
                targets = target_observation(gripper, target_joints=target_joints)
                action = np.append(target_joints, gripper).astype(np.float32)[:7]
            recorder.record_step({**_observation(START_JOINTS), **targets}, action)
            poses.append(target)
            grippers.append(gripper)
            joint_targets.append(target_joints)
        recorder.save_episode()
        episodes.append((poses, grippers, joint_targets))
    recorder.finish_recording()
    return episodes


def _actions(root):
    dataset = LeRobotDataset("prepared", root=root)
    return [(int(dataset[i]["episode_index"]), dataset[i]["action"].numpy()) for i in range(len(dataset))], dataset


def test_abs_eef_drops_idle_frames_and_other_cameras(tmp_path):
    poses, grippers, _ = _record(tmp_path / "raw")[0]
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="abs_eef", cameras=["wrist_image"])

    actions, dataset = _actions(tmp_path / "new")
    assert len(actions) == 6 and [episode for episode, _ in actions] == [0, 0, 0, 1, 1, 1]  # step 1 dropped
    expected = [abs_se3_to_policy_action_converter(None, None, poses[i], grippers[i]) for i in (0, 2, 3)]
    np.testing.assert_allclose([a for _, a in actions[:3]], expected, atol=1e-6)
    features = set(dataset.features)
    assert {"observation.images.wrist_image", "observation.state", "action"} <= features
    assert not features & {"observation.images.scene_image", "scene_image", "wrist_image", "joints", "target_pose"}


def test_keep_idle_and_umi_stats(tmp_path):
    _record(tmp_path / "raw")
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="umi", keep_idle=True, umi_drop_n_last_frames=1)

    actions, _ = _actions(tmp_path / "new")
    assert len(actions) == 8
    assert json.loads((tmp_path / "new" / "action_representation.json").read_text())["use_relative_actions"]


def test_delta_eef_is_the_recorded_encoding(tmp_path):
    poses, grippers, _ = _record(tmp_path / "raw")[0]
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="delta_eef", keep_idle=True)

    actions, _ = _actions(tmp_path / "new")
    start = euler_state_to_se3(START_STATE)
    previous = [(start, START_STATE[6])] + list(zip(poses, grippers))[:-1]
    expected = [
        abs_se3_to_relative_policy_action_converter(p, pg, t, g) for (p, pg), t, g in zip(previous, poses, grippers)
    ]
    np.testing.assert_allclose([a for _, a in actions[:4]], expected, atol=1e-5)


def test_joint_actions_and_state(tmp_path):
    _, grippers, joint_targets = _record(tmp_path / "raw", eef=False)[0]
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="abs_joints", state="joints", keep_idle=True)
    actions, dataset = _actions(tmp_path / "new")
    np.testing.assert_allclose(actions[2][1], np.append(joint_targets[2], grippers[2]), atol=1e-6)
    np.testing.assert_allclose(dataset[0]["observation.state"].numpy(), np.append(START_JOINTS, START_STATE[6]))

    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "delta", action="delta_joints", keep_idle=True)
    actions, _ = _actions(tmp_path / "delta")
    np.testing.assert_allclose(actions[2][1], np.append(joint_targets[2] - joint_targets[1], -0.02), atol=1e-6)


def test_joint_actions_from_eef_targets_with_ik(tmp_path, monkeypatch):
    poses, _, _ = _record(tmp_path / "raw", n_episodes=1)[0]
    # a fake solver: the joints are the target position, offset by the measured joints
    monkeypatch.setitem(prepare.IK_SOLVERS, "fake", lambda pose, joints: np.append(pose[:3, 3], joints[:3]))
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="abs_joints", keep_idle=True, ik="fake")

    actions, _ = _actions(tmp_path / "new")
    np.testing.assert_allclose(actions[2][1][:3], poses[2][:3, 3], atol=1e-6)
    np.testing.assert_allclose(actions[2][1][3:6], START_JOINTS[:3], atol=1e-6)


def test_invalid_requests_are_refused(tmp_path):
    _record(tmp_path / "raw", n_episodes=1)
    with pytest.raises(ValueError, match="state eef"):
        prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="umi", state="joints")
    with pytest.raises(ValueError, match="--ik"):
        prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="abs_joints")
    with pytest.raises(ValueError, match="cameras"):
        prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="abs_eef", cameras=["top_image"])

    recorder = LeRobotDatasetRecorder(
        _observation(START_JOINTS), np.zeros(7, dtype=np.float32), tmp_path / "old", "old", 10, use_videos=False
    )
    recorder.start_episode()
    recorder.record_step(_observation(START_JOINTS), np.zeros(7, dtype=np.float32))
    recorder.save_episode()
    recorder.finish_recording()
    with pytest.raises(ValueError, match="no recorded targets"):
        prepare.prepare_dataset(tmp_path / "old", tmp_path / "new", action="abs_eef")


def test_state_extras_are_appended_to_the_state(tmp_path):
    _record(tmp_path / "raw", n_episodes=1)
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="umi", keep_idle=True, umi_drop_n_last_frames=1,
                            state_extras=["hole_in_tcp"])  # fmt: skip
    _, dataset = _actions(tmp_path / "new")
    state = dataset[0]["observation.state"].numpy()
    assert dataset.features["observation.state"]["shape"] == (len(START_STATE) + 6,)
    np.testing.assert_allclose(state[: len(START_STATE)], START_STATE, atol=1e-6)  # eef state first (UMI)
    np.testing.assert_allclose(state[len(START_STATE) :], HOLE_IN_TCP, atol=1e-6)
    with pytest.raises(ValueError, match="state-extras"):
        prepare.prepare_dataset(tmp_path / "raw", tmp_path / "bad", action="abs_eef", state_extras=["nope"])


def test_audio_is_kept_with_its_stats_and_wrench_goes_into_the_state(tmp_path, monkeypatch):
    spectrogram = np.tile(np.array([0, 51, 102, 153, 204, 255], dtype=np.uint8)[:, None, None], (1, 4, 3))
    wrench = np.array([1.0, -2.0, 30.0, 0.1, -0.2, 0.3], dtype=np.float32)
    original = _observation
    monkeypatch.setattr(
        __import__(__name__), "_observation", lambda joints: {**original(joints), "spectogram_values": spectrogram,
                                                              "wrench_corrected": wrench}  # fmt: skip
    )
    _record(tmp_path / "raw", n_episodes=1)
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="umi", umi_drop_n_last_frames=1,
                            state_extras=["hole_in_tcp", "wrench_corrected"], audio="spectogram_values")  # fmt: skip
    _, dataset = _actions(tmp_path / "new")
    frame = dataset[0]
    assert prepare.AUDIO_KEY in dataset.features and "spectogram_values" not in dataset.features
    np.testing.assert_allclose(frame[prepare.AUDIO_KEY].numpy()[0, :, 0], spectrogram[:, 0, 0] / 255, atol=1e-6)
    np.testing.assert_allclose(frame["observation.state"].numpy()[-6:], wrench, atol=1e-6)
    stats = json.loads((tmp_path / "new" / prepare.AUDIO_STATS_FILE).read_text())
    values = spectrogram / 255
    np.testing.assert_allclose([stats["audio_norm_mean"], stats["audio_norm_std"]], [values.mean(), values.std()],
                               rtol=1e-5)  # fmt: skip
    with pytest.raises(ValueError, match="--audio"):
        prepare.prepare_dataset(tmp_path / "raw", tmp_path / "bad", action="abs_eef", audio="nope")


def test_relative_eef_state_and_rot6d_reference_pose(tmp_path):
    from robot_imitation_glue.preprocessing import euler_state_to_rot6d_pose, relative_rot6d_pose

    _record(tmp_path / "raw", n_episodes=3)
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="umi", state="relative_eef",
                            umi_drop_n_last_frames=1, state_extras=["hole_in_tcp"], drop_episodes=[1])  # fmt: skip
    actions, dataset = _actions(tmp_path / "new")
    assert dataset.meta.total_episodes == 2 and len(actions) == 6
    frame = dataset[0]
    np.testing.assert_allclose(frame[prepare.EEF_POSE_KEY].numpy(), euler_state_to_rot6d_pose(START_STATE), atol=1e-6)
    # the recorded pose never moves here: the previous pose in the current frame is the identity
    identity = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    np.testing.assert_allclose(
        frame["observation.state"].numpy(), [*identity, START_STATE[6], *HOLE_IN_TCP], atol=1e-6
    )
    representation = json.loads((tmp_path / "new" / "action_representation.json").read_text())
    assert representation["reference_pose_key"] == prepare.EEF_POSE_KEY and representation["pose_layout"] == "rot6d"

    # relative_rot6d_pose: a pose 1 cm further along the reference's own z axis is (0, 0, 0.01) from it
    moved = START_STATE.copy()
    moved[:3] += prepare.euler_state_to_se3(START_STATE)[:3, 2] * 0.01
    relative = relative_rot6d_pose(euler_state_to_rot6d_pose(moved), euler_state_to_rot6d_pose(START_STATE))
    np.testing.assert_allclose(relative, [0, 0, 0.01, 1, 0, 0, 0, 1, 0], atol=1e-6)
    with pytest.raises(ValueError, match="relative_eef"):
        prepare.prepare_dataset(tmp_path / "raw", tmp_path / "bad", action="umi", state="joints")


def test_state_extras_can_select_entries(tmp_path):
    assert prepare.parse_state_extra("hole_in_tcp") == ("hole_in_tcp", None)
    assert prepare.parse_state_extra("hole_in_tcp:0,1,3") == ("hole_in_tcp", (0, 1, 3))
    _record(tmp_path / "raw", n_episodes=1)
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="umi", umi_drop_n_last_frames=1,
                            state_extras=["hole_in_tcp:0,1,3,4,5"])  # fmt: skip
    _, dataset = _actions(tmp_path / "new")
    np.testing.assert_allclose(dataset[0]["observation.state"].numpy()[len(START_STATE) :],
                               HOLE_IN_TCP[[0, 1, 3, 4, 5]], atol=1e-6)  # fmt: skip
    with pytest.raises(ValueError, match="out of range"):
        prepare.prepare_dataset(tmp_path / "raw", tmp_path / "bad", action="umi", state_extras=["hole_in_tcp:6"])


def test_seated_labels_become_the_last_action_value(tmp_path):
    _record(tmp_path / "raw", n_episodes=2)
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"0": {"seated_frame": 2}, "1": {"seated_frame": None}}))
    prepare.prepare_dataset(tmp_path / "raw", tmp_path / "new", action="umi", state="relative_eef",
                            umi_drop_n_last_frames=1, seated_labels=labels)  # fmt: skip
    actions, dataset = _actions(tmp_path / "new")
    assert dataset.features["action"]["shape"] == (11,)
    # kept frames 0, 2, 3 of each episode (frame 1 is idle): seated from frame 2 on in episode 0, never in episode 1
    assert [float(a[-1]) for _, a in actions] == [0, 1, 1, 0, 0, 0]
    stats = json.loads((tmp_path / "new" / "meta" / "stats.json").read_text())["action"]
    assert stats["min"][-1] == 0 and stats["max"][-1] == 1  # passed through the relative actions unchanged
    with pytest.raises(ValueError, match="seated-labels"):
        prepare.prepare_dataset(tmp_path / "raw", tmp_path / "bad", action="delta_eef", seated_labels=labels)
