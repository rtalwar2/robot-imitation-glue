"""
Curves of recorded plug episodes (eval rollouts of eval_plug_policy, or demos of collect_plug_demos) over time:
force, the TCP's height above the hole (measured and commanded), the sideways offset from the hole, the gripper
(measured and commanded) and, for the seat policies, their seated output. Reads the parquet files only (no video),
so it is fast and needs no hardware.

    python -m robot_imitation_glue.lerobot_dataset.plot_episode_curves                     # latest eval dataset
    python -m robot_imitation_glue.lerobot_dataset.plot_episode_curves dit_pooled_rel_wrist_scene --episode 3
    python -m robot_imitation_glue.lerobot_dataset.plot_episode_curves lerobot_seat_wrist_scene            # all
    python -m robot_imitation_glue.lerobot_dataset.plot_episode_curves datasets/<any dataset dir> --episode 0 2
    python -m robot_imitation_glue.lerobot_dataset.plot_episode_curves lerobot_rel_wrist --overview

The dataset is a directory, or a name under EVAL_ROOT (the --dataset names of the eval commands); without one,
DATASET, or else the most recently recorded dataset under EVAL_ROOT. The title of each
episode has its label, stop reason and comment from <dataset>/rollout_labels.jsonl. --overview draws the force and
height of all episodes of the dataset in one figure, coloured by label. Figures go to OUT_DIR/<dataset name>/
(--show also opens them).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

EVAL_ROOT = "datasets/eval_plugs"
DATASET = None  # a directory or a name under EVAL_ROOT; None: the most recently recorded dataset under EVAL_ROOT
EPISODES = None  # e.g. [0, 3]; None: all episodes
OUT_DIR = "outputs/plugs/eval_curves"
MAX_FORCE_N = 120.0  # eval_plug_policy's force stop
SEATED_THRESHOLD = 0.5  # eval_plug_policy's seated stop
CONTACT_FORCE_N = 5.0
LABEL_COLORS = {"y": "tab:green", "p": "tab:orange", "n": "tab:red", None: "tab:gray"}
LABEL_NAMES = {"y": "seated", "p": "partial", "n": "not in", None: "unlabelled"}
COLUMNS = ["episode_index", "timestamp", "wrench_corrected", "hole_in_tcp", "robot_pose", "target_pose",
           "gripper_state", "target_gripper", "policy_seated", "next.reward"]  # fmt: skip


def resolve_dataset(name):
    """A dataset directory, or a name under EVAL_ROOT."""
    path = Path(name)
    if (path / "meta" / "info.json").exists():
        return path
    if (Path(EVAL_ROOT) / name / "meta" / "info.json").exists():
        return Path(EVAL_ROOT) / name
    raise SystemExit(f"no dataset at {path} or {Path(EVAL_ROOT) / name}")


def latest_dataset(root=EVAL_ROOT):
    """The dataset under `root` whose episodes were written last."""
    datasets = [p.parents[1] for p in Path(root).glob("*/meta/info.json")]
    if not datasets:
        raise SystemExit(f"no datasets under {root}: pass one")
    latest = max(
        datasets,
        key=lambda d: (
            max(f.stat().st_mtime for f in d.glob("data/*/*.parquet")) if any(d.glob("data/*/*.parquet")) else 0
        ),
    )
    print(f"dataset: {latest} (the most recently recorded under {root})")
    return latest


def load_frames(dataset_dir):
    """All frames of the dataset (the COLUMNS it has), sorted by episode and time."""
    files = sorted(Path(dataset_dir).glob("data/*/*.parquet"))
    if not files:
        raise SystemExit(f"{dataset_dir} has no data files")
    import pyarrow.parquet as pq

    frames = []
    for f in files:
        available = pq.read_schema(f).names
        frames.append(pd.read_parquet(f, columns=[c for c in COLUMNS if c in available]))
    return pd.concat(frames, ignore_index=True).sort_values(["episode_index", "timestamp"], kind="stable")


def load_labels(dataset_dir):
    """{episode: rollout_labels.jsonl entry} (empty for a dataset without one, e.g. demos)."""
    path = Path(dataset_dir) / "rollout_labels.jsonl"
    if not path.exists():
        return {}
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {e["episode"]: e for e in entries}


def column(frame, key, width=None):
    """A (n, width) float array of a vector column, or NaNs if the dataset does not have it."""
    if key not in frame:
        return np.full((len(frame), width or 1), np.nan)
    return np.stack(frame[key].to_numpy()).reshape(len(frame), -1).astype(float)


def episode_curves(frame):
    """The plotted signals of one episode's frames, lengths in mm and forces in N."""
    t = column(frame, "timestamp")[:, 0]
    wrench = column(frame, "wrench_corrected", 6)
    hole = column(frame, "hole_in_tcp", 6) * 1000.0
    robot_z = column(frame, "robot_pose", 6)[:, 2] * 1000.0
    target_z = column(frame, "target_pose", 9)[:, 2] * 1000.0
    return {
        "t": t - t[0],
        "force": np.linalg.norm(wrench[:, :3], axis=1),
        "fz": wrench[:, 2],
        # the hole in the TCP frame: z is how far the hole lies ahead of the TCP along the gripper (above it: > 0)
        "height": hole[:, 2],
        "offset": np.hypot(hole[:, 0], hole[:, 1]),
        # how far the commanded z is below the measured one: the push the controller is asked to make
        "push_mm": robot_z - target_z,
        "gripper": column(frame, "gripper_state")[:, 0] * 1000.0,
        "gripper_target": column(frame, "target_gripper")[:, 0] * 1000.0,
        "seated": column(frame, "policy_seated")[:, 0],
    }


def summary(curves):
    """Numbers for the title: peak force, time of first contact, number of pushes above 20 N."""
    force = curves["force"]
    contact = np.flatnonzero(force > CONTACT_FORCE_N)
    pushing = force > 20.0
    pushes = int(pushing[0]) + int(np.sum(pushing[1:] & ~pushing[:-1]))
    first = f"{curves['t'][contact[0]]:.0f} s" if len(contact) else "none"
    return f"peak {force.max():.0f} N, contact {first}, {pushes} pushes > 20 N, {curves['t'][-1]:.0f} s"


def title(name, episode, label_entry, curves):
    label = label_entry.get("label") if label_entry else None
    text = f"{name}  episode {episode}: {LABEL_NAMES.get(label, label)}"
    if label_entry:
        text += f" (stopped: {label_entry.get('stopped')})"
    text += f"\n{summary(curves)}"
    if label_entry and label_entry.get("comment"):
        text += f"\n\"{label_entry['comment']}\""
    return text


def plot_episode(name, episode, curves, label_entry=None):
    import matplotlib.pyplot as plt

    has_seated = np.isfinite(curves["seated"]).any()
    n_rows = 5 if has_seated else 4
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, 2.1 * n_rows + 1.2), sharex=True)
    t = curves["t"]

    ax = axes[0]
    ax.plot(t, curves["force"], color="k", lw=1, label="|F|")
    ax.plot(t, -curves["fz"], color="tab:blue", lw=0.8, alpha=0.7, label="-Fz")
    ax.axhline(MAX_FORCE_N, color="tab:red", ls=":", lw=1, label=f"stop {MAX_FORCE_N:.0f} N")
    ax.set_ylabel("force (N)")
    ax.legend(loc="upper left", fontsize=8, ncol=3)

    ax = axes[1]
    ax.plot(t, curves["height"], color="k", lw=1, label="hole z in TCP frame")
    ax.axhline(0.0, color="gray", lw=0.6)
    ax.set_ylabel("height (mm)")
    twin = ax.twinx()
    twin.plot(t, curves["push_mm"], color="tab:purple", lw=0.8, alpha=0.7, label="measured - commanded z")
    twin.set_ylabel("push (mm)", color="tab:purple")
    ax.legend(loc="upper left", fontsize=8)
    twin.legend(loc="upper right", fontsize=8)

    ax = axes[2]
    ax.plot(t, curves["offset"], color="k", lw=1)
    ax.set_ylabel("xy offset\nfrom hole (mm)")

    ax = axes[3]
    ax.plot(t, curves["gripper"], color="k", lw=1, label="measured")
    ax.plot(t, curves["gripper_target"], color="tab:orange", lw=1, ls="--", label="commanded")
    ax.set_ylabel("gripper (mm)")
    ax.legend(loc="upper left", fontsize=8)

    if has_seated:
        ax = axes[4]
        ax.plot(t, curves["seated"], color="k", lw=1)
        ax.axhline(SEATED_THRESHOLD, color="tab:green", ls=":", lw=1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("policy seated")

    axes[-1].set_xlabel("time since the policy started (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title(name, episode, label_entry, curves), fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_overview(name, episodes, labels):
    """Force and height of all episodes, one line each, coloured by label."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for episode, curves in episodes.items():
        label = labels.get(episode, {}).get("label")
        color = LABEL_COLORS.get(label, "tab:gray")
        axes[0].plot(curves["t"], curves["force"], color=color, lw=0.8, alpha=0.8)
        axes[1].plot(curves["t"], curves["height"], color=color, lw=0.8, alpha=0.8)
        axes[1].annotate(str(episode), (curves["t"][-1], curves["height"][-1]), fontsize=7, color=color)
    counts = {key: sum(labels.get(e, {}).get("label") == key for e in episodes) for key in LABEL_NAMES}
    for key, n in counts.items():
        if n:
            axes[0].plot([], [], color=LABEL_COLORS[key], label=f"{LABEL_NAMES[key]} ({n})")
    axes[0].axhline(MAX_FORCE_N, color="tab:red", ls=":", lw=1)
    axes[0].set_ylabel("|F| (N)")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].axhline(0.0, color="gray", lw=0.6)
    axes[1].set_ylabel("hole z in TCP frame (mm)")
    axes[1].set_xlabel("time since the policy started (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f"{name}: {len(episodes)} episodes", fontsize=10)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "dataset", nargs="?", default=DATASET,
        help=f"dataset directory, or a name under {EVAL_ROOT} (default: the most recently recorded one there)",
    )  # fmt: skip
    parser.add_argument("--episode", type=int, nargs="*", default=EPISODES, help="episode indices (default: all)")
    parser.add_argument("--overview", action="store_true", help="also all episodes in one figure")
    parser.add_argument("--out", default=OUT_DIR)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset_dir = resolve_dataset(args.dataset) if args.dataset else latest_dataset()
    name = dataset_dir.name
    frames = load_frames(dataset_dir)
    labels = load_labels(dataset_dir)
    available = sorted(frames["episode_index"].unique().tolist())
    selected = available if not args.episode else args.episode
    missing = sorted(set(selected) - set(available))
    if missing:
        raise SystemExit(f"{name} has no episodes {missing} (it has {available[0]}..{available[-1]})")
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes = {e: episode_curves(g) for e, g in frames.groupby("episode_index") if e in selected or args.overview}
    for episode in selected:
        fig = plot_episode(name, episode, episodes[episode], labels.get(episode))
        path = out_dir / f"episode_{episode:03d}.png"
        fig.savefig(path, dpi=110)
        print(f"{path}  {summary(episodes[episode])}")
        if not args.show:
            plt.close(fig)
    if args.overview:
        fig = plot_overview(name, episodes, labels)
        path = out_dir / "overview.png"
        fig.savefig(path, dpi=110)
        print(path)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
