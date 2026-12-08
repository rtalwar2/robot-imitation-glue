"""
Where the attention pooling of a DiT tokens policy (train_dit --pooling attention) looks: for frames of a recorded
episode, every camera image with each learned query's attention map (averaged over the heads, last attention-pooled
encoder layer) upsampled from the patch grid onto the image, plus the share of each query's attention on every input
(cameras, spectrogram, proprio).

    python -m robot_imitation_glue.lerobot_dataset.plot_attention_maps
    python -m robot_imitation_glue.lerobot_dataset.plot_attention_maps --checkpoint outputs/train/plugs/<run>/policy.ckpt \\
        --dataset datasets/plugs_otherlight_umi_rel --episode 3 --frames 100 400 650

The frames default to the approach (evenly spread over the episode) plus, with a seated label (datasets prepared with
--seated-labels), 2 s and 0.5 s before the first seated frame and the seated frame itself. The inputs are
preprocessed exactly as DiTAgent does at inference (center crop, ...). Output:
OUT_DIR/<run>/episode_NNN/frame_NNNNN.png. Runs on the GPU if there is one (inference only).
"""

import argparse
import math
from pathlib import Path

import numpy as np

from robot_imitation_glue.lerobot_dataset.offline_policy_eval import (
    EEF_POSE_KEY,
    SEATED_THRESHOLD,
    STATE_KEY,
    policy_observation,
    run_name,
)

CHECKPOINT = None  # e.g. outputs/train/plugs/dit_tokens_apool_seat_wrist_scene/policy_step100000.ckpt
DATASET = "datasets/plugs_light_umi_rel_seat"
EPISODE = 0
FRAMES = None  # frame indices within the episode; None: APPROACH_FRACTIONS + around the seated label
APPROACH_FRACTIONS = (0.05, 0.2, 0.35, 0.5, 0.65)
SEATED_OFFSETS_S = (-2.0, -0.5, 0.0)
DEVICE = "cuda"
OUT_DIR = "outputs/plugs/attention_maps"


def token_grid(encoder, n_tokens, height, width):
    """(prefix tokens, grid rows, grid cols) of an encoder's tokens for an (height, width) input, or None if they are
    not a spatial grid of that input (AST: frequency x time patches with overlap)."""
    from robot_imitation_glue.baseline.dit_policy import DinoV3Encoder, SpatialImageEncoder

    if isinstance(encoder, DinoV3Encoder):
        patch = encoder.model.config.patch_size
        rows, cols = height // patch, width // patch
    elif isinstance(encoder, SpatialImageEncoder):
        rows, cols = math.ceil(height / 32), math.ceil(width / 32)
    else:
        return None
    prefix = n_tokens - rows * cols  # DINOv3: CLS + registers
    return (prefix, rows, cols) if prefix >= 0 else None


def default_frames(dataset, start, end):
    """Frame indices within the episode: the approach, plus around the first seated label if there is one."""
    n = end - start
    frames = [int(f * n) for f in APPROACH_FRACTIONS]
    actions = np.stack([np.asarray(dataset.hf_dataset[i]["action"]) for i in range(start, end)])
    if actions.shape[1] > 10:
        seated = np.flatnonzero(actions[:, 10] > SEATED_THRESHOLD)
        if len(seated):
            frames += [int(seated[0] + s * dataset.meta.fps) for s in SEATED_OFFSETS_S]
    return sorted({min(max(f, 0), n - 1) for f in frames})


def plot_frame(title, images, maps, layout, grids, keys):
    """images: {key: CHW float}, maps: (K, N) head-averaged weights, grids: {key: (prefix, rows, cols) or None}."""
    import matplotlib.pyplot as plt
    import torch.nn.functional as F

    n_queries = maps.shape[0]
    cameras = [key for key in keys if grids.get(key) is not None]
    fig, axes = plt.subplots(
        len(cameras), n_queries + 1, figsize=(2.6 * (n_queries + 1), 1.9 * len(cameras) + 1.4), squeeze=False
    )
    spans = {key: (start, stop) for key, start, stop in layout}
    for row, key in enumerate(cameras):
        image = images[key].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        prefix, rows, cols = grids[key]
        start, stop = spans[key]
        axes[row, 0].imshow(image)
        axes[row, 0].set_ylabel(key.split(".")[-1], fontsize=8)
        for q in range(n_queries):
            grid = maps[q, start + prefix : stop].reshape(1, 1, rows, cols)
            heat = F.interpolate(grid, size=image.shape[:2], mode="nearest")[0, 0].cpu().numpy()
            ax = axes[row, q + 1]
            ax.imshow(image)
            ax.imshow(heat, cmap="inferno", alpha=0.6, vmin=0.0, vmax=float(maps[q].max()))
            if row == 0:
                share = ", ".join(
                    f"{k.split('.')[-1][:5]} {float(maps[q, s:e].sum()):.0%}" for k, s, e in layout if e > s
                )
                ax.set_title(f"query {q}\n{share}", fontsize=6)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title("input (as the policy sees it)", fontsize=7)
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=CHECKPOINT, required=CHECKPOINT is None)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--episode", type=int, default=EPISODE)
    parser.add_argument("--frames", type=int, nargs="*", default=FRAMES, help="frame indices within the episode")
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--out", default=OUT_DIR)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from robot_imitation_glue.baseline.dit_agent import DiTAgent

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    keys = list(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"]["camera_keys"])
    # the agent only for its preprocessing (as at inference) and normalizer; the reference pose is not used here
    agent = DiTAgent(
        args.checkpoint,
        camera_key_mapping={key: key for key in keys},
        state_key=STATE_KEY,
        device=device,
        reference_key=EEF_POSE_KEY,
    )
    policy = agent.policy
    if not getattr(policy, "pooled_layers", None):
        raise SystemExit(
            f"{args.checkpoint}: no attention pooling (train_dit --architecture tokens --pooling attention)"
        )

    dataset = LeRobotDataset(repo_id="local", root=args.dataset)
    meta = dataset.meta.episodes[args.episode]
    start, end = meta["dataset_from_index"], meta["dataset_to_index"]
    frames = args.frames if args.frames else default_frames(dataset, start, end)
    out_dir = Path(args.out) / run_name(args.checkpoint) / f"episode_{args.episode:03d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    layer = policy.pooled_layers[-1]
    print(f"{args.checkpoint}: inputs {keys}, attention-pooled layers {policy.pooled_layers} (plotting {layer})")

    for frame_index in frames:
        frame = dataset[start + frame_index]
        observation = policy_observation(frame, keys)
        images = {key: agent._preprocess(key, observation[key]).to(device) for key in keys}
        state = torch.from_numpy(np.asarray(observation[STATE_KEY], np.float32))[None].to(device)
        with torch.no_grad():
            maps, layout = policy.attention_maps(images, agent.proprio_normalizer.normalize(state))
        weights = maps[-1][0].float().mean(dim=0)  # (K, N), averaged over the heads
        grids = {}
        for key, encoder, (_, s, e) in zip(keys, policy.encoders, layout):
            grids[key] = token_grid(encoder, e - s, images[key].shape[-2], images[key].shape[-1])
        seated = ""
        action = np.asarray(frame["action"])
        if action.shape[0] > 10:
            seated = f", seated label {int(action[10] > SEATED_THRESHOLD)}"
        title = (
            f"{run_name(args.checkpoint)}: {Path(args.dataset).name} episode {args.episode} frame {frame_index} "
            f"({frame_index / dataset.meta.fps:.1f} s{seated}); encoder layer {layer}, mean over heads"
        )
        fig = plot_frame(title, {k: v[0] for k, v in images.items()}, weights, layout, grids, keys)
        fig.savefig(out_dir / f"frame_{frame_index:05d}.png", dpi=110)
        plt.close(fig)
        print(out_dir / f"frame_{frame_index:05d}.png")


if __name__ == "__main__":
    main()
