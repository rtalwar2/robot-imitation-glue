"""Prepare a recorded dataset for training: choose the action space, the state and the cameras.

collect_data records the absolute target of every step (`target_pose` [xyz, rot6d] or `target_joints`, and
`target_gripper`) next to the observations (`state` [xyz, extrinsic xyz euler, gripper], `joints`,
`gripper_state`, images). This builds a new dataset from those, with:

`--action` (each action ends with the gripper):
    abs_eef       [xyz, rot6d, gripper width] absolute target in the robot base frame (10)
    umi           abs_eef + the relative action stats of a `policy.use_relative_actions` policy (UMI-style, the
                  relative chunks are made during training); needs --state eef or relative_eef
    delta_eef     [dxyz, d-euler xyz, d-gripper] w.r.t. the previous target, in its frame (7); the encoding of
                  `abs_se3_to_relative_policy_action_converter` (UR3 / OpenVLA)
    abs_joints    [joints, gripper width] absolute target; from `target_joints`, or from `target_pose` with --ik
    delta_joints  [d-joints, d-gripper] w.r.t. the previous target
`--state`, as `observation.state`:
    eef           the recorded `state` [xyz, extrinsic xyz euler, gripper width]; with --action umi the policy's
                  relative actions are expressed in the frame of its pose (the policy sees the absolute Euler pose)
    relative_eef  UMI's relative proprioception: [the previous step's EEF pose in the frame of the current one
                  (xyz, rot6d), gripper width] (10). The absolute pose is stored as `observation.eef_pose`
                  [xyz, rot6d], the reference of the relative actions only (the configs' policy
                  `relative_actions_reference_key`; not a policy input). No Euler angles reach the policy, and
                  nothing in its input depends on where in the workspace the task is. "Previous step" is the
                  previous recorded frame (one control step back, also when idle frames are dropped), as at
                  inference.
    joints        [joints, gripper width]
`--cameras`: the images to keep, as `observation.images.<name>`; all other images are dropped
`--state-extras`: recorded vectors appended to `observation.state`, after the state (e.g. `hole_in_tcp`, the target
    hole's position and normal in the TCP frame, recorded by ur5station/plugs/collect_plug_demos.py); the state
    stays first. `key:0,1,3` appends only those entries (e.g.
    `hole_in_tcp:0,1,3,4,5`: the hole's x, y and normal, without its z). Force-torque (`wrench_corrected`) goes in
    here too: lerobot's diffusion policy only conditions on `observation.state`
`--audio`: a recorded spectrogram image (e.g. `spectogram_values`, recorded by collect_plug_demos), kept as
    `observation.audio.spectogram_values`, the key the diffusion_audio policy's audio encoder reads. Its mean / std
    over the prepared frames go to `audio_stats.json` in the new dataset: the policy's `audio_norm_mean/std`

`--drop-episodes`: episode indices of the recorded dataset to leave out.
`--seated-labels`: a JSON {episode index: {"seated_frame": frame index or null}, ...} (e.g. the plug seat labels,
    outputs/plugs/seat_labels/seat_labels.json): every action gets one more value, 1.0 from that frame of its episode
    on and 0.0 before (an episode with null, or not in the file: 0.0 throughout). The policy learns to predict
    the event with its actions (an auxiliary output, e.g. its stop signal at inference); it comes after the
    gripper, so the UMI relative actions pass it through unchanged.

Frames whose target equals the previous one (e.g. the phone's "hold to move" released) are dropped, so a policy does
not learn to stand still; --keep-idle keeps them. For the delta actions the first frame of an episode is relative to
the measured pose / joints.

The arguments default to the constants below: edit them here, or override them on the command line.

example:
    python -m robot_imitation_glue.lerobot_dataset.prepare_dataset --root datasets/green_cup_pickup --action umi
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from robot_imitation_glue.collect_data import TARGET_GRIPPER_KEY, TARGET_JOINTS_KEY, TARGET_POSE_KEY
from robot_imitation_glue.lerobot_dataset.relative_action_stats import (
    DROP_N_LAST_FRAMES,
    HORIZON,
    N_OBS_STEPS,
    write_relative_action_stats,
)
from robot_imitation_glue.lerobot_dataset.transform_dataset import transform_dataset
from robot_imitation_glue.preprocessing import (
    abs_se3_to_relative_policy_action_converter,
    concatenate_state,
    euler_state_to_rot6d_pose,
    euler_state_to_se3,
    policy_action_to_abs_se3_converter,
    relative_rot6d_pose,
    repeated_targets,
)

# defaults of the command line arguments: edit them here or override them on the command line.
DATASET_ROOT = "datasets/green_cup_pickup"
NEW_DATASET_ROOT = None  # None: <root>_<action>
ACTION = "umi"
STATE = "eef"
CAMERAS = ["wrist_image"]
STATE_EXTRAS = []
DROP_EPISODES = []
SEATED_LABELS = None
AUDIO = None
KEEP_IDLE = False
IK = None  # for abs_joints / delta_joints from EEF targets, see IK_SOLVERS
# for --action umi: the values of the policy config
UMI_HORIZON = HORIZON
UMI_N_OBS_STEPS = N_OBS_STEPS
UMI_DROP_N_LAST_FRAMES = DROP_N_LAST_FRAMES

# recorder features kept as they are, everything else is rebuilt or dropped
PASSED_THROUGH = ("next.reward", "next.success", "seed")
AUDIO_KEY = "observation.audio.spectogram_values"
AUDIO_STATS_FILE = "audio_stats.json"
ACTIONS = ["abs_eef", "umi", "delta_eef", "abs_joints", "delta_joints"]
STATES = ["eef", "relative_eef", "joints"]
EEF_POSE_KEY = "observation.eef_pose"


def _ur5e_schunk_ik(target_pose: np.ndarray, current_joints: np.ndarray) -> np.ndarray:
    """UR5e with the Schunk gripper: the IK solution closest to the measured joints."""
    from ur_analytic_ik import ur5e

    from robot_imitation_glue.preprocessing import tcp_offset_transform

    return np.array(ur5e.inverse_kinematics_closest_with_tcp(target_pose, tcp_offset_transform(), *current_joints)[0])


# --ik: (target 4x4 TCP pose, measured joints) -> joint target
IK_SOLVERS = {"ur5e_schunk": _ur5e_schunk_ik}


def _pose(target_pose) -> np.ndarray:
    """4x4 pose of a recorded [xyz, rot6d] target."""
    return policy_action_to_abs_se3_converter(None, None, np.append(target_pose[:9], 0.0))[0]


def parse_state_extra(extra: str) -> tuple[str, tuple[int, ...] | None]:
    """`key` -> (key, None): the whole vector; `key:0,1,3` -> (key, (0, 1, 3)): those entries only."""
    key, _, indices = extra.partition(":")
    return key, tuple(int(i) for i in indices.split(",")) if indices else None


def _stack(frames: pd.DataFrame, key: str) -> np.ndarray:
    """(N, D) array of a feature; lerobot stores 1-element features as a scalar per frame."""
    values = np.stack(frames[key].to_numpy()).astype(np.float64)
    return values.reshape(len(frames), -1)


def episode_actions(frames: pd.DataFrame, action: str, ik=None) -> tuple[np.ndarray, np.ndarray]:
    """(the actions (N, D), the absolute targets (N, D') the idle frames are detected on) of one episode."""
    gripper = _stack(frames, TARGET_GRIPPER_KEY)
    if action in ("abs_eef", "umi", "delta_eef"):
        if TARGET_POSE_KEY not in frames:
            raise ValueError(f"--action {action} needs {TARGET_POSE_KEY} (EEF actions) in the dataset")
        targets = np.concatenate([_stack(frames, TARGET_POSE_KEY), gripper], axis=1)
        if action != "delta_eef":
            return targets, targets
        state = _stack(frames, "state")
        previous_pose, previous_gripper = euler_state_to_se3(state[0]), state[0, 6]
        deltas = []
        for target in targets:
            pose = _pose(target)
            delta = abs_se3_to_relative_policy_action_converter(previous_pose, previous_gripper, pose, target[9])
            deltas.append(delta)
            previous_pose, previous_gripper = pose, target[9]
        return np.stack(deltas), targets

    # joint actions
    measured_joints = _stack(frames, "joints")
    if TARGET_JOINTS_KEY in frames:
        joints = _stack(frames, TARGET_JOINTS_KEY)
    elif TARGET_POSE_KEY in frames and ik is not None:
        poses = [_pose(pose) for pose in _stack(frames, TARGET_POSE_KEY)]
        joints = np.stack([ik(pose, current) for pose, current in zip(poses, measured_joints)])
    else:
        raise ValueError(f"--action {action} needs {TARGET_JOINTS_KEY}, or {TARGET_POSE_KEY} and --ik")
    targets = np.concatenate([joints, gripper], axis=1)
    if action == "abs_joints":
        return targets, targets
    previous = np.concatenate([measured_joints[:1], _stack(frames, "gripper_state")[:1]], axis=1)
    return np.diff(np.concatenate([previous, targets]), axis=0), targets


def actions_lookup(root: Path, action: str, keep_idle: bool, ik=None) -> dict[tuple[int, int], np.ndarray | None]:
    """{(episode_index, frame_index): action, or None for a dropped frame}, from the parquet files."""
    files = sorted((root / "data").glob("**/*.parquet"))
    available = set(pq.read_schema(files[0]).names)
    if TARGET_GRIPPER_KEY not in available:
        raise ValueError(f"{root} has no recorded targets, record with collect_data.example_recording_observation")
    wanted = ["state", "joints", "gripper_state", TARGET_POSE_KEY, TARGET_JOINTS_KEY, TARGET_GRIPPER_KEY]
    columns = ["episode_index", "frame_index"] + [key for key in wanted if key in available]
    frames = pd.concat(pd.read_parquet(f, columns=columns) for f in files)
    frames = frames.sort_values(["episode_index", "frame_index"])

    lookup = {}
    for episode, episode_frames in frames.groupby("episode_index"):
        actions, targets = episode_actions(episode_frames, action, ik)
        idle = np.zeros(len(actions), dtype=bool) if keep_idle else repeated_targets(targets)
        for frame_index, frame_action, drop in zip(episode_frames["frame_index"], actions, idle):
            lookup[(int(episode), int(frame_index))] = None if drop else frame_action.astype(np.float32)
        print(f"episode {episode}: keeping {int((~idle).sum())} / {len(idle)} frames")
    return lookup


def relative_eef_lookup(root: Path) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """{(episode_index, frame_index): (absolute EEF pose [xyz, rot6d], relative state [previous pose in the current
    frame (xyz, rot6d), gripper width])} of every recorded frame; the first frame of an episode is its own previous."""
    files = sorted((root / "data").glob("**/*.parquet"))
    frames = pd.concat(pd.read_parquet(f, columns=["episode_index", "frame_index", "state"]) for f in files)
    lookup = {}
    for episode, episode_frames in frames.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        states = _stack(episode_frames, "state")
        poses = [euler_state_to_rot6d_pose(state) for state in states]
        for i, frame_index in enumerate(episode_frames["frame_index"]):
            relative = relative_rot6d_pose(poses[max(i - 1, 0)], poses[i])
            lookup[(int(episode), int(frame_index))] = (poses[i], np.append(relative, states[i, 6]).astype(np.float32))
    return lookup


def prepare_dataset(  # noqa: C901
    root: Path,
    new_root: Path,
    action: str = ACTION,
    state: str = STATE,
    cameras: list[str] = CAMERAS,
    keep_idle: bool = KEEP_IDLE,
    ik: str | None = IK,
    umi_horizon: int = UMI_HORIZON,
    umi_n_obs_steps: int = UMI_N_OBS_STEPS,
    umi_drop_n_last_frames: int = UMI_DROP_N_LAST_FRAMES,
    state_extras: list[str] = STATE_EXTRAS,
    audio: str | None = AUDIO,
    drop_episodes: list[int] = DROP_EPISODES,
    seated_labels: Path | None = SEATED_LABELS,
):
    if action == "umi" and state not in ("eef", "relative_eef"):
        raise ValueError(
            "--action umi needs --state eef or relative_eef, the relative actions are expressed in the frame of the "
            "EEF pose"
        )
    eef_lookup = relative_eef_lookup(root) if state == "relative_eef" else None
    extras = [parse_state_extra(extra) for extra in state_extras]
    lookup = actions_lookup(root, action, keep_idle, IK_SOLVERS[ik] if ik else None)
    if seated_labels is not None:
        if action not in ("abs_eef", "umi"):
            raise ValueError(f"--seated-labels needs absolute EEF actions (abs_eef or umi), not {action}")
        labels = json.loads(Path(seated_labels).read_text())
        seated = {int(episode): label.get("seated_frame") for episode, label in labels.items()}
        for (episode, frame_index), frame_action in lookup.items():
            if frame_action is not None:
                seated_frame = seated.get(episode)
                value = float(seated_frame is not None and frame_index >= seated_frame)
                lookup[(episode, frame_index)] = np.append(frame_action, value).astype(np.float32)
        print(f"seated labels from {seated_labels}: {sum(v is not None for v in seated.values())} episodes seat")
    action_dim = len(next(a for a in lookup.values() if a is not None))
    renamed = {"state": "observation.state", **{camera: f"observation.images.{camera}" for camera in cameras}}
    if audio:
        renamed[audio] = AUDIO_KEY
    audio_moments = np.zeros(3)  # count, sum, sum of squares of the kept spectrogram values

    def features_transform(features):
        images = [key for key, feature in features.items() if feature["dtype"] in ("video", "image")]
        if any(camera not in images for camera in cameras):
            raise ValueError(f"--cameras {cameras}: {root} has the images {images}")
        if audio and audio not in images:
            raise ValueError(f"--audio {audio}: {root} has the images {images}")
        kept = {key: features[key] for key in PASSED_THROUGH if key in features}
        kept.update({renamed[key]: feature for key, feature in features.items() if key in renamed})
        kept["action"] = {**features["action"], "shape": (action_dim,)}
        if state == "joints":
            kept["observation.state"] = {**features["state"], "shape": (features["joints"]["shape"][0] + 1,)}
        if state == "relative_eef":
            kept["observation.state"] = {**features["state"], "shape": (10,), "names": None}
            kept[EEF_POSE_KEY] = {**features["state"], "shape": (9,), "names": None}
        extra_dim = 0
        for key, indices in extras:
            if key not in features or len(features[key]["shape"]) != 1:
                raise ValueError(f"--state-extras {key}: not a recorded vector feature of {root}")
            size = features[key]["shape"][0]
            if indices is not None and not all(0 <= i < size for i in indices):
                raise ValueError(f"--state-extras {key}: indices {indices} out of range for its {size} values")
            extra_dim += size if indices is None else len(indices)
        if state_extras:
            state_feature = kept["observation.state"]
            kept["observation.state"] = {
                **state_feature,
                "shape": (state_feature["shape"][0] + extra_dim,),
                "names": None,
            }
        return kept

    def frame_transform(frame):
        frame_action = lookup[(frame["episode_index"], frame["frame_index"])]
        if frame_action is None:
            return None
        new_frame = {renamed[key]: value for key, value in frame.items() if key in renamed}
        new_frame.update({key: frame[key] for key in ("task", *PASSED_THROUGH) if key in frame})
        if state == "relative_eef":
            new_frame[EEF_POSE_KEY], new_frame["observation.state"] = eef_lookup[
                (frame["episode_index"], frame["frame_index"])
            ]
        if state == "joints":
            new_frame["observation.state"] = concatenate_state(frame["joints"].numpy(), frame["gripper_state"].numpy())
        if state_extras:
            parts = [np.asarray(new_frame["observation.state"], dtype=np.float32).reshape(-1)]
            for key, indices in extras:
                values = np.asarray(frame[key], dtype=np.float32).reshape(-1)
                parts.append(values if indices is None else values[list(indices)])
            new_frame["observation.state"] = np.concatenate(parts)
        new_frame["action"] = frame_action
        if audio:
            values = np.asarray(new_frame[AUDIO_KEY], dtype=np.float64)
            audio_moments[:] += (values.size, values.sum(), np.square(values).sum())
        return new_frame

    transform_dataset(
        root_dir=str(root),
        new_root_dir=str(new_root),
        new_repo_id=Path(new_root).name,
        transform_fn=frame_transform,
        transform_features_fn=features_transform,
        episodes_to_drop=list(drop_episodes) or None,
    )
    if audio:
        count, total, total_squared = audio_moments
        mean = total / count
        stats = {
            "audio_norm_mean": mean,
            "audio_norm_std": float(np.sqrt(max(total_squared / count - mean**2, 1e-12))),
        }
        (Path(new_root) / AUDIO_STATS_FILE).write_text(json.dumps(stats, indent=2))
        print(f"spectrogram {audio} -> {AUDIO_KEY}: {stats}")
    if action == "umi":
        reference = {"state_key": EEF_POSE_KEY, "pose_layout": "rot6d"} if state == "relative_eef" else {}
        write_relative_action_stats(
            new_root,
            horizon=umi_horizon,
            n_obs_steps=umi_n_obs_steps,
            drop_n_last_frames=umi_drop_n_last_frames,
            **reference,
        )
    print(f"prepared dataset: {new_root} (action {action}, {action_dim} dims; state {state} + {state_extras}; "
          f"cameras {cameras}; audio {audio})")  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(DATASET_ROOT), help="recorded dataset")
    parser.add_argument("--new-root", type=Path, default=NEW_DATASET_ROOT, help="default: <root>_<action>")
    parser.add_argument("--action", default=ACTION, choices=ACTIONS)
    parser.add_argument("--state", default=STATE, choices=STATES)
    parser.add_argument("--cameras", nargs="+", default=CAMERAS, help="image keys of the recorded dataset to keep")
    parser.add_argument("--keep-idle", action="store_true", default=KEEP_IDLE, help="keep frames without motion")
    parser.add_argument("--state-extras", nargs="*", default=STATE_EXTRAS, help="vectors appended to the state")
    parser.add_argument("--audio", default=AUDIO, help="recorded spectrogram image key, kept as " + AUDIO_KEY)
    parser.add_argument("--drop-episodes", nargs="*", type=int, default=DROP_EPISODES, help="episodes to leave out")
    parser.add_argument("--seated-labels", type=Path, default=SEATED_LABELS, help="JSON of seated_frame per episode")
    parser.add_argument("--ik", default=IK, choices=list(IK_SOLVERS), help="EEF target -> joints, for joint actions")
    parser.add_argument("--horizon", type=int, default=UMI_HORIZON, help="umi: policy.horizon")
    parser.add_argument("--n-obs-steps", type=int, default=UMI_N_OBS_STEPS, help="umi: policy.n_obs_steps")
    parser.add_argument("--drop-n-last-frames", type=int, default=UMI_DROP_N_LAST_FRAMES, help="umi: policy value")
    args = parser.parse_args()
    new_root = args.new_root or args.root.with_name(f"{args.root.name}_{args.action}")
    prepare_dataset(
        args.root,
        new_root,
        args.action,
        args.state,
        args.cameras,
        args.keep_idle,
        args.ik,
        args.horizon,
        args.n_obs_steps,
        args.drop_n_last_frames,
        state_extras=args.state_extras,
        audio=args.audio,
        drop_episodes=args.drop_episodes,
        seated_labels=args.seated_labels,
    )


if __name__ == "__main__":
    main()
