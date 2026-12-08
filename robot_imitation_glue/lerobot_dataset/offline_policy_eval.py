"""
Offline (open-loop) evaluation of a plug policy on recorded episodes: no robot. The policy gets the recorded
observations of an episode step by step, exactly as eval_plug_policy feeds it live (the same agent, action chunks of
n_action_steps, the observation history of the policy), and its predictions are compared with the episode's ground
truth: the recorded action (the operator's absolute target pose + gripper) and, in a dataset prepared with
--seated-labels, the seated label (action[10]).

    python -m robot_imitation_glue.lerobot_dataset.offline_policy_eval \
        --checkpoint
        outputs/train/plugs/plugs_light_umi_rel_seat_wrist_scene/checkpoints/100000/pretrained_model
    python -m robot_imitation_glue.lerobot_dataset.offline_policy_eval --policy dit \
        --checkpoint
        outputs/train/plugs/dit_pooled_seat_wrist_scene/policy_step100000.ckpt --episode 3 5

DATASET must be in the training format (prepare_dataset: observation.state, observation.eef_pose, the images and the
spectrogram), e.g. plugs_light_umi_rel_seat. Open loop means the policy never sees the consequence of its own
actions, so this measures how well it reproduces the operator, not whether it would insert the plug.
NOTE: the plug policies were trained on all episodes of plugs_light_umi_rel(_seat); on those episodes this shows
how well the policy fits its training data. Only new demos (prepared the same way) are held out.

Per episode: OUT_DIR/<checkpoint run>/<dataset>/episode_NNN.png (predicted vs recorded x, y, z, gripper and seated
over time) and metrics.json (all episodes: position error in mm, gripper error in mm, seated accuracy and when the
prediction first crosses SEATED_THRESHOLD vs the label).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

DATASET = "datasets/plugs_light_umi_rel_seat"
POLICY = "dit"  # or "dit"
"outputs/train/plugs/dit_dino_rel_wrist/policy_step100000.ckpt"
"outputs/train/plugs/dit_dino_rel_wrist_scene/policy_step100000.ckpt"
"outputs/train/plugs/dit_dino_seat_wrist/policy_step100000.ckpt"
"outputs/train/plugs/dit_dino_seat_wrist_scene/policy_step100000.ckpt"
"outputs/train/plugs/dit_pooled_rel_wrist/policy_step100000.ckpt"
"outputs/train/plugs/dit_pooled_rel_wrist_scene/policy_step100000.ckpt"
"outputs/train/plugs/dit_pooled_seat_wrist/policy_step100000.ckpt"
"outputs/train/plugs/dit_pooled_seat_wrist_scene/policy_step100000.ckpt"
"outputs/train/plugs/dit_tokens_rel_wrist/policy_step100000.ckpt"
"outputs/train/plugs/dit_tokens_rel_wrist_scene/policy_step100000.ckpt"
"outputs/train/plugs/dit_tokens_seat_wrist/policy_step100000.ckpt"
"outputs/train/plugs/dit_tokens_seat_wrist_scene/policy_step100000.ckpt"
"outputs/train/plugs/plugs_light_umi_rel_seat_wrist/checkpoints/100000/pretrained_model"
"outputs/train/plugs/plugs_light_umi_rel_seat_wrist_scene/checkpoints/100000/pretrained_model"
"outputs/train/plugs/plugs_light_umi_rel_wrist/checkpoints/100000/pretrained_model"
"outputs/train/plugs/plugs_light_umi_rel_wrist_scene/checkpoints/100000/pretrained_model"
CHECKPOINT = "outputs/train/plugs/dit_dino_rel_wrist/policy_step100000.ckpt"
DEVICE = "cuda"
EPISODES = [0]  # e.g. [0, 3]; None: all
OUT_DIR = "outputs/plugs/offline_eval"
SEATED_THRESHOLD = 0.5  # eval_plug_policy's
# (name, plot scale, unit) of each action value: absolute target [xyz, rot6d = the rotation's x and y axes, gripper,
# seated (datasets prepared with --seated-labels)]
ACTION_NAMES = [
    ("x", 1000.0, " mm"), ("y", 1000.0, " mm"), ("z", 1000.0, " mm"),
    ("rot x-axis x", 1.0, ""), ("rot x-axis y", 1.0, ""), ("rot x-axis z", 1.0, ""),
    ("rot y-axis x", 1.0, ""), ("rot y-axis y", 1.0, ""), ("rot y-axis z", 1.0, ""),
    ("gripper", 1000.0, " mm"), ("seated", 1.0, ""),
]  # fmt: skip

WRIST_KEY, SCENE_KEY = "observation.images.wrist_image", "observation.images.scene_image"
AUDIO_KEY, STATE_KEY, EEF_POSE_KEY = "observation.audio.spectogram_values", "observation.state", "observation.eef_pose"


def to_hwc(value, uint8):
    """A lerobot frame tensor (CHW float in [0, 1]) as the station gives it: HWC, uint8 for camera images."""
    image = np.asarray(value, dtype=np.float32).transpose(1, 2, 0)
    return np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8) if uint8 else image


def policy_observation(frame, inputs):
    """The agent's observation (as eval_plug_policy.PolicyObservation builds it live) from a training-format frame."""
    observation = {
        STATE_KEY: np.asarray(frame[STATE_KEY], np.float32),
        EEF_POSE_KEY: np.asarray(frame[EEF_POSE_KEY], np.float32),
    }
    for key in inputs:
        if key in (WRIST_KEY, SCENE_KEY):
            observation[key] = to_hwc(frame[key], uint8=True)
        elif key == AUDIO_KEY:
            observation[key] = to_hwc(frame[key], uint8=False)
    return observation


def run_episode(agent, dataset, start, end, inputs, max_steps=None):
    """(predicted actions, recorded actions), one row per step, the policy queried like the live loop."""
    agent.reset()
    predicted, recorded = [], []
    for index in range(start, end if max_steps is None else min(end, start + max_steps)):
        frame = dataset[index]
        predicted.append(np.asarray(agent.get_action(policy_observation(frame, inputs)), np.float32))
        recorded.append(np.asarray(frame["action"], np.float32))
    return np.stack(predicted), np.stack(recorded)


def first_crossing(values, threshold=SEATED_THRESHOLD):
    above = np.flatnonzero(values > threshold)
    return int(above[0]) if len(above) else None


def rot6d_to_matrix(rot6d):
    """(N, 6) [x-axis, y-axis] -> (N, 3, 3) rotation matrices (Gram-Schmidt, as the action converters)."""
    x = rot6d[:, :3] / np.linalg.norm(rot6d[:, :3], axis=1, keepdims=True)
    y = rot6d[:, 3:6] - np.sum(x * rot6d[:, 3:6], axis=1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], axis=2)


def rotation_error_deg(predicted_rot6d, recorded_rot6d):
    """(N,) angle in degrees of the rotation between the predicted and the recorded orientation."""
    relative = np.einsum("nji,njk->nik", rot6d_to_matrix(predicted_rot6d), rot6d_to_matrix(recorded_rot6d))
    cos = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def episode_metrics(predicted, recorded, fps):
    """Errors of the predicted vs the recorded action of one episode."""
    position_error = np.linalg.norm(predicted[:, :3] - recorded[:, :3], axis=1) * 1000.0
    metrics = {
        "steps": len(predicted),
        "position_error_mm_mean": float(position_error.mean()),
        "position_error_mm_median": float(np.median(position_error)),
        "position_error_mm_p90": float(np.percentile(position_error, 90)),
        "z_error_mm_mean": float(np.mean(np.abs(predicted[:, 2] - recorded[:, 2])) * 1000.0),
        "rotation_error_deg_mean": float(rotation_error_deg(predicted[:, 3:9], recorded[:, 3:9]).mean()),
        "gripper_error_mm_mean": float(np.mean(np.abs(predicted[:, 9] - recorded[:, 9])) * 1000.0),
    }
    if predicted.shape[1] > 10 and recorded.shape[1] > 10:
        predicted_seated, label = predicted[:, 10] > SEATED_THRESHOLD, recorded[:, 10] > SEATED_THRESHOLD
        first_predicted, first_label = first_crossing(predicted[:, 10]), first_crossing(recorded[:, 10])
        metrics.update({
            "seated_accuracy": float(np.mean(predicted_seated == label)),
            "seated_label_steps": int(label.sum()),
            "seated_predicted_steps": int(predicted_seated.sum()),
            "seated_label_first_s": None if first_label is None else first_label / fps,
            "seated_predicted_first_s": None if first_predicted is None else first_predicted / fps,
        })  # fmt: skip
    return metrics


def plot_episode(title, predicted, recorded, fps):
    import matplotlib.pyplot as plt

    n = min(predicted.shape[1], recorded.shape[1])
    n_cols = 2
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 1.9 * n_rows + 1.2), sharex=True, squeeze=False)
    t = np.arange(len(predicted)) / fps
    for i in range(n):
        ax = axes[i // n_cols, i % n_cols]
        name, scale, unit = ACTION_NAMES[i] if i < len(ACTION_NAMES) else (f"action[{i}]", 1.0, "")
        ax.plot(t, recorded[:, i] * scale, color="k", lw=1.2, label="recorded (ground truth)")
        ax.plot(t, predicted[:, i] * scale, color="tab:orange", lw=1, label="policy")
        error = np.mean(np.abs(predicted[:, i] - recorded[:, i])) * scale
        ax.set_title(f"[{i}] {name}  (mean |error| {error:.3g}{unit})", fontsize=9, loc="left")
        ax.grid(alpha=0.3)
        if i == 10:
            ax.axhline(SEATED_THRESHOLD, color="tab:green", ls=":", lw=1)
            ax.set_ylim(-0.05, 1.05)
    for i in range(n, n_rows * n_cols):
        axes[i // n_cols, i % n_cols].axis("off")
        # the plot above an empty slot is the last of its column: give it the time axis
        axes[i // n_cols - 1, i % n_cols].xaxis.set_tick_params(labelbottom=True)
        axes[i // n_cols - 1, i % n_cols].set_xlabel("time in the episode (s)")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time in the episode (s)")
    axes[-1, 0].xaxis.set_tick_params(labelbottom=True)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def metrics_line(m):
    line = f"position {m['position_error_mm_mean']:.1f} mm (z {m['z_error_mm_mean']:.1f}), "
    line += f"gripper {m['gripper_error_mm_mean']:.1f} mm"
    if "seated_accuracy" in m:
        fmt = lambda s: "never" if s is None else f"{s:.1f} s"  # noqa: E731
        line += (f", seated acc {m['seated_accuracy']:.2f} (label {fmt(m['seated_label_first_s'])}, "
                 f"policy {fmt(m['seated_predicted_first_s'])})")  # fmt: skip
    return line


def run_name(checkpoint):
    """outputs/train/plugs/<run>/... -> <run>."""
    parts = Path(checkpoint).parts
    return parts[parts.index("plugs") + 1] if "plugs" in parts[:-1] else Path(checkpoint).parent.name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=("lerobot", "dit"), default=POLICY)
    parser.add_argument("--checkpoint", default=CHECKPOINT, required=CHECKPOINT is None)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--episode", type=int, nargs="*", default=EPISODES, help="episode indices (default: all)")
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--max-steps", type=int, default=None, help="only the first N steps of each episode")
    parser.add_argument("--out", default=OUT_DIR)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from robot_imitation_glue.ur5station.plugs.eval_plug_policy import load_policy

    agent, inputs, state_dim = load_policy(args.policy, args.checkpoint, args.device)
    dataset = LeRobotDataset(repo_id="local", root=args.dataset)
    if dataset.meta.features[STATE_KEY]["shape"][0] != state_dim:
        raise SystemExit(f"{args.dataset}: state {dataset.meta.features[STATE_KEY]['shape']}, the policy {state_dim}")
    missing = [key for key in inputs + [EEF_POSE_KEY] if key not in dataset.meta.features]
    if missing:
        raise SystemExit(f"{args.dataset} has no {missing}: use a dataset in the training format")
    fps = dataset.meta.fps
    episodes = args.episode if args.episode else list(range(dataset.meta.total_episodes))
    out_dir = Path(args.out) / run_name(args.checkpoint) / Path(args.dataset).name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.checkpoint}: inputs {inputs}; {args.dataset}: episodes {episodes} -> {out_dir}")

    results = {}
    for episode in episodes:
        meta = dataset.meta.episodes[episode]
        started = time.time()
        predicted, recorded = run_episode(
            agent, dataset, meta["dataset_from_index"], meta["dataset_to_index"], inputs, args.max_steps
        )
        metrics = episode_metrics(predicted, recorded, fps)
        results[episode] = metrics
        title = f"{run_name(args.checkpoint)} on {Path(args.dataset).name} episode {episode} (open loop)\n"
        title += metrics_line(metrics)
        fig = plot_episode(title, predicted, recorded, fps)
        fig.savefig(out_dir / f"episode_{episode:03d}.png", dpi=110)
        plt.close(fig)
        np.savez(out_dir / f"episode_{episode:03d}.npz", predicted=predicted, recorded=recorded)
        print(f"episode {episode} ({time.time() - started:.0f} s): {metrics_line(metrics)}")

    keys = [k for k in next(iter(results.values())) if isinstance(results[episodes[0]][k], float) and "first" not in k]
    mean = {k: float(np.mean([m[k] for m in results.values()])) for k in keys}
    summary = {"checkpoint": str(args.checkpoint), "dataset": str(args.dataset), "episodes": results, "mean": mean}
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("mean over episodes: " + ", ".join(f"{k} {v:.2f}" for k, v in mean.items()))
    print(out_dir / "metrics.json")


if __name__ == "__main__":
    main()
