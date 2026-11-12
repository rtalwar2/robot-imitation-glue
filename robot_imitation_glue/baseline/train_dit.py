"""Train the DiT flow-matching policy on a recorded dataset.

Same plumbing as `robot_imitation_glue.baseline.train` (lerobot only reads the frames from disk, the model and
the loop are plain pytorch), but the policy predicts a chunk of future actions instead of a single action, so
the dataset yields action chunks and the loop uses the AdamW + warmup/cosine + gradient clipping recipe that
diffusion transformers need.

example:
    python -m robot_imitation_glue.baseline.train_dit \
      --dataset-root datasets/pick-cube \
      --image-keys observation.images.scene_image observation.images.wrist_image \
      --output-dir outputs/baseline-dit

`--relative-actions`: UMI-style relative actions, as `policy.use_relative_actions` of the lerobot diffusion policy.
The dataset keeps absolute EEF targets [xyz, rot6d, ...] (prepare_dataset --action umi); every action chunk is
re-expressed in the frame of the observed pose before normalisation. That pose is `--reference-key` as [xyz, rot6d]
(e.g. observation.eef_pose of prepare_dataset --state relative_eef, not a policy input), or without it the
[xyz, extrinsic xyz euler] start of the state; and `DiTAgent` converts the predictions back to absolute targets with the pose they were predicted
from. Any image key can be an input, e.g. the spectrogram `observation.audio.spectogram_values` (encoded like a
camera image).

`--architecture`: "pooled" (the small DiT: one pooled feature vector per camera) or "tokens" (closer to DiT-Block
Policy: spatial resnet tokens, a transformer encoder, per-layer adaLN conditioning; see dit_policy.py). Its size
arguments default to that architecture's values (pooled: hidden 256, 4 layers, 4 heads, lr 1e-4, warmup 500; tokens:
DiT-Block Policy's hidden 512, 6 layers, 8 heads, feed-forward 2048, dropout 0.1, lr 3e-4, warmup 2000).
`--image-size 0` keeps every image at its own resolution and aspect ratio (only the random crop of `--crop-ratio`);
the default (128) resizes every image to that square, as the BC baseline.
Modern options (all off by default): `--vision-encoder dinov3` (tokens: a DINOv3 ViT-S/16 per camera, gated weights:
accept the DINOv3 License on Hugging Face) and `--audio-encoder ast` (tokens: the AudioSet AST on the raw
spectrogram, normalized with the dataset's audio_stats.json), both fine-tuned at `--encoder-lr-scale` x the learning
rate; `--ema` (the saved policy is an exponential moving average of the weights), `--time-sampling logit_normal`,
`--bf16`.
`--steps` trains for that many optimizer steps instead of `--epochs`, with a checkpoint every `--save-every-steps`
(policy_step<N>.ckpt) and the last one as policy.ckpt.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm

from robot_imitation_glue.baseline.dit_policy import TIME_SAMPLINGS, ASTEncoder, DinoV3Encoder, make_dit_policy
from robot_imitation_glue.baseline.policy import (
    PROPRIO_CONSTANT_STD,
    Normalizer,
    crop_image,
    resize_image,
    save_checkpoint,
    to_chw_float_image,
)
from robot_imitation_glue.baseline.train import BCDataset, LeRobotDataset, set_seed


class DiTDataset(BCDataset):
    """`BCDataset` that returns a chunk of `prediction_horizon` future actions plus a validity mask.

    The future actions are queried through lerobot's `delta_timestamps` mechanism (see `make_dataset`): lerobot
    clamps the queried indices to the boundaries of the episode and flags the clamped entries as padding, so a
    chunk never mixes actions of two episodes and the mask marks exactly the in-episode timesteps.
    """

    def __init__(
        self,
        lerobot_dataset,
        image_keys,
        state_key,
        action_key,
        image_size,
        prediction_horizon: int,
        crop_ratio=1.0,
        relative_actions: bool = False,
        reference_key: str | None = None,
        raw_keys: tuple[str, ...] = (),
    ):
        super().__init__(lerobot_dataset, image_keys, state_key, action_key, image_size, crop_ratio)
        # images passed as they are, without crop or resize (spectrograms for an audio encoder: AST needs all mel bins)
        self.raw_keys = set(raw_keys)
        self.prediction_horizon = prediction_horizon
        self.relative_actions = relative_actions
        self.reference_key = reference_key
        if reference_key is not None and reference_key not in self.dataset.features:
            raise ValueError(f"reference key '{reference_key}' not found in the dataset")

    def preprocess_images(self, sample: dict) -> dict[str, torch.Tensor]:
        """as BCDataset (random crop, resize), except `raw_keys`, which are only converted to CHW float."""
        images = {}
        for key in self.image_keys:
            image = to_chw_float_image(sample[key])
            if key not in self.raw_keys:
                image = crop_image(image, self.crop_ratio, random_crop=True)
                image = resize_image(image.unsqueeze(0), self.image_size).squeeze(0)
            images[key] = image
        return images

    def __getitem__(self, idx: int):
        sample = self.dataset[idx]
        images = self.preprocess_images(sample)
        proprio = sample[self.state_key].float()
        actions = sample[self.action_key].float()
        assert actions.shape == (self.prediction_horizon, actions.shape[-1]), (
            f"expected an action chunk of {self.prediction_horizon} steps, got {tuple(actions.shape)}. "
            "Was the LeRobotDataset created with delta_timestamps?"
        )
        if self.relative_actions:
            from lerobot.processor.se3_relative_action_processor import absolute_to_relative_pose_actions

            if self.reference_key is None:
                reference, layout = proprio, "euler"
            else:
                reference, layout = sample[self.reference_key].float(), "rot6d"
            actions = absolute_to_relative_pose_actions(actions.unsqueeze(0), reference.unsqueeze(0), layout)[0]
        is_pad = sample[f"{self.action_key}_is_pad"]
        return images, proprio, actions, (~is_pad).float()


def make_dataset(args, root=None) -> DiTDataset:
    """The delta timestamps depend on the fps of the dataset, which is only known once the metadata is read, so
    the dataset is opened twice (the first time only to read the fps, which is cheap)."""
    kwargs = dict(
        repo_id="local", root=str(root or args.dataset_root), download_videos=False, video_backend=args.video_backend
    )
    fps = LeRobotDataset(**kwargs).fps
    delta_timestamps = {args.action_key: [i / fps for i in range(args.prediction_horizon)]}
    lerobot_dataset = LeRobotDataset(**kwargs, delta_timestamps=delta_timestamps)
    return DiTDataset(
        lerobot_dataset,
        args.image_keys,
        args.state_key,
        args.action_key,
        args.image_size,
        args.prediction_horizon,
        args.crop_ratio,
        args.relative_actions,
        args.reference_key,
        raw_keys=tuple(args.audio_keys) if args.audio_encoder == "ast" else (),
    )


def compute_normalization_stats(dataloader: DataLoader) -> tuple[Normalizer, Normalizer]:
    """One pass over the dataset to compute the mean/std of the proprioception and the action vectors.

    Padded (out-of-episode) actions are dropped, they would bias the statistics towards the last action of every
    episode."""
    proprios, actions = [], []
    for _, proprio, action, mask in tqdm(dataloader, desc="Computing normalization stats", leave=False):
        proprios.append(proprio)
        actions.append(action[mask.bool()])
    proprios = torch.cat(proprios)
    actions = torch.cat(actions)
    proprio_normalizer = Normalizer(proprios.mean(dim=0), proprios.std(dim=0), constant_std=PROPRIO_CONSTANT_STD)
    return proprio_normalizer, Normalizer(actions.mean(dim=0), actions.std(dim=0))


class EMA:
    """Exponential moving average of a model's weights, the weights that are evaluated (Diffusion Policy, DiT).

    The decay warms up as in diffusers' EMAModel (inv_gamma 1, power 3/4): decay = 1 - (1 + step)^-0.75, capped at
    `max_decay`, so the average does not drag the random initial weights along for long. Buffers are copied."""

    def __init__(self, model: torch.nn.Module, max_decay: float = 0.9999, power: float = 0.75):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.max_decay, self.power, self.step = max_decay, power, 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step += 1
        decay = min(self.max_decay, max(0.0, 1.0 - (1.0 + self.step) ** -self.power))
        for averaged, current in zip(self.model.parameters(), model.parameters()):
            averaged.lerp_(current.detach(), 1.0 - decay)
        for averaged, current in zip(self.model.buffers(), model.buffers()):
            averaged.copy_(current)


def make_lr_scheduler(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.01):
    """Linear warmup followed by a cosine decay to `min_lr_ratio` of the base learning rate."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(args) -> None:  # noqa: C901
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = make_dataset(args)
    stats_dataset = dataset
    sampler = None
    if args.mix_dataset_root:
        # co-training: each sample comes from the mix dataset (e.g. sim demos) with probability --mix-ratio; the
        # normalization statistics stay those of --dataset-root (the deployment domain)
        mix = make_dataset(args, root=args.mix_dataset_root)
        weights = torch.cat([torch.full((len(dataset),), (1 - args.mix_ratio) / len(dataset)),
                             torch.full((len(mix),), args.mix_ratio / len(mix))])  # fmt: skip
        dataset = ConcatDataset([dataset, mix])
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True,
                                        generator=torch.Generator().manual_seed(args.seed))  # fmt: skip
        print(f"Mixing {len(stats_dataset)} frames of {args.dataset_root} with {len(mix)} of {args.mix_dataset_root} "
              f"at mix ratio {args.mix_ratio}")  # fmt: skip
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    print(f"Training on {len(dataset)} frames.")

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # a separate pass without drop_last, so every frame contributes to the statistics
    stats_dataloader = DataLoader(stats_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    proprio_normalizer, action_normalizer = compute_normalization_stats(stats_dataloader)
    proprio_normalizer, action_normalizer = proprio_normalizer.to(device), action_normalizer.to(device)

    sizes = dict(hidden_dim=args.hidden_dim, n_layers=args.n_layers, n_heads=args.n_heads)
    sizes["time_sampling"] = args.time_sampling
    if args.architecture == "tokens":
        sizes.update(ff_dim=args.ff_dim, dropout=args.dropout, vision_encoder=args.vision_encoder)
        sizes.update(audio_encoder=args.audio_encoder, audio_keys=args.audio_keys)
        if args.audio_encoder == "ast":
            # the spectrogram's time dimension (AST position embeddings) and the dataset's audio statistics
            stats = json.loads((Path(args.dataset_root) / "audio_stats.json").read_text())
            audio_key = next(key for key in args.image_keys if key in args.audio_keys)
            sizes.update(audio_time_dim=int(dataset[0][0][audio_key].shape[-2]), audio_norm_mean=stats["audio_norm_mean"],
                         audio_norm_std=stats["audio_norm_std"])  # fmt: skip
        if (args.vision_encoder == "dinov3" or args.audio_encoder == "ast") and not args.use_imagenet_pretrained:
            raise ValueError(
                "--vision-encoder dinov3 / --audio-encoder ast need --use-imagenet-pretrained (their weights)"
            )
    elif args.vision_encoder != "resnet" or args.audio_encoder != "resnet":
        raise ValueError("--vision-encoder / --audio-encoder need --architecture tokens")
    policy = make_dit_policy(
        architecture=args.architecture,
        camera_keys=args.image_keys,
        proprio_dim=proprio_normalizer.mean.shape[0],
        action_dim=action_normalizer.mean.shape[0],
        prediction_horizon=args.prediction_horizon,
        pretrained_backbone=args.use_imagenet_pretrained,
        **sizes,
    ).to(device)
    print(f"DiT ({args.architecture}) with {sum(p.numel() for p in policy.parameters()) / 1e6:.1f}M parameters.")

    total_steps = args.steps or args.epochs * len(dataloader)
    epochs = math.ceil(total_steps / len(dataloader))
    print(f"{total_steps} steps = {total_steps / len(dataloader):.1f} epochs of {len(dataloader)} batches")
    # pretrained transformer encoders (DINOv3, AST) are fine-tuned at --encoder-lr-scale x the learning rate
    slow = {id(p) for e in policy.encoders if isinstance(e, (DinoV3Encoder, ASTEncoder)) for p in e.parameters()}
    groups = [
        {"params": [p for p in policy.parameters() if id(p) not in slow], "lr": args.learning_rate},
        {
            "params": [p for p in policy.parameters() if id(p) in slow],
            "lr": args.learning_rate * args.encoder_lr_scale,
        },
    ]
    optimizer = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=args.weight_decay)
    scheduler = make_lr_scheduler(optimizer, args.warmup_steps, total_steps)
    ema = EMA(policy, args.ema_max_decay) if args.ema else None
    autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16)

    def save(path):
        save_checkpoint(
            path,
            ema.model if ema is not None else policy,  # with --ema the averaged weights are the policy
            proprio_normalizer,
            action_normalizer,
            args.image_size,
            args.crop_ratio,
            extra={"relative_actions": args.relative_actions, "reference_key": args.reference_key, "step": step,
                   "ema": ema is not None, "mix_dataset_root": args.mix_dataset_root,
                   "mix_ratio": args.mix_ratio if args.mix_dataset_root else 0.0},  # fmt: skip
        )
        print(f"Saved checkpoint to {path}")

    step = 0
    for epoch in range(1, epochs + 1):
        policy.train()
        loss_sum, n_batches = 0.0, 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for images, proprio, action, mask in pbar:
            images = {key: value.to(device, non_blocking=True) for key, value in images.items()}
            proprio = proprio_normalizer.normalize(proprio.to(device, non_blocking=True))
            action = action_normalizer.normalize(action.to(device, non_blocking=True))
            mask = mask.to(device, non_blocking=True)

            with autocast:
                loss = policy.compute_loss(images, proprio, action, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(policy)

            loss_sum += loss.item()
            n_batches += 1
            step += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            if args.steps and step % args.save_every_steps == 0:
                save(output_dir / f"policy_step{step}.ckpt")
            if step >= total_steps:
                break

        print(
            f"Epoch {epoch:03d} | step {step} | train_loss={loss_sum / max(n_batches, 1):.6f} | "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )
        if step >= total_steps:
            break

        if not args.steps and epoch % args.save_every == 0:
            save(output_dir / "policy.ckpt")

    save(output_dir / "policy.ckpt")
    print("Training complete.")


# per --architecture: the small pooled DiT's values, and DiT-Block Policy's (dit-policy experiments/agent/diffusion.yaml,
# finetune.yaml) for the tokens DiT
ARCHITECTURE_DEFAULTS = {
    "pooled": dict(hidden_dim=256, n_layers=4, n_heads=4, learning_rate=1e-4, warmup_steps=500),
    "tokens": dict(hidden_dim=512, n_layers=6, n_heads=8, learning_rate=3e-4, warmup_steps=2000),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train the DiT flow-matching policy on a LeRobot format dataset")
    parser.add_argument("--dataset-root", type=str, required=True, help="Path to the dataset root on disk")
    parser.add_argument(
        "--image-keys", type=str, nargs="+", required=True, help="Image feature keys to use as camera inputs"
    )
    parser.add_argument(
        "--mix-dataset-root", type=str, default=None, help="a second dataset (same keys) to co-train on, e.g. sim demos"
    )
    parser.add_argument(
        "--mix-ratio", type=float, default=0.5, help="with --mix-dataset-root: the fraction of samples drawn from it"
    )
    parser.add_argument("--state-key", type=str, default="observation.state", help="Proprioception feature key")
    parser.add_argument("--action-key", type=str, default="action", help="Action feature key")
    parser.add_argument("--output-dir", type=str, default="outputs/baseline-dit", help="Directory to save checkpoints")

    parser.add_argument(
        "--image-size", type=int, default=128, help="resized to this square; 0: every image at its own resolution"
    )
    parser.add_argument(
        "--crop-ratio",
        type=float,
        default=0.9,
        help="Images are cropped to this fraction of their height and width before resizing: a random crop during "
        "training (augmentation), a center crop at inference. 1 disables",
    )
    parser.add_argument("--prediction-horizon", type=int, default=16, help="Number of future actions to predict")
    parser.add_argument("--architecture", choices=["pooled", "tokens"], default="pooled")
    parser.add_argument("--hidden-dim", type=int, default=None, help="default: pooled 256, tokens 512")
    parser.add_argument("--n-layers", type=int, default=None, help="default: pooled 4, tokens 6")
    parser.add_argument("--n-heads", type=int, default=None, help="default: pooled 4, tokens 8")
    parser.add_argument("--vision-encoder", choices=["resnet", "dinov3"], default="resnet", help="tokens: cameras")
    parser.add_argument("--audio-encoder", choices=["resnet", "ast"], default="resnet", help="tokens: --audio-keys")
    parser.add_argument(
        "--audio-keys", nargs="*", default=["observation.audio.spectogram_values"], help="image keys that are audio"
    )
    parser.add_argument("--encoder-lr-scale", type=float, default=0.1, help="lr factor of DINOv3 / AST")
    parser.add_argument("--time-sampling", choices=list(TIME_SAMPLINGS), default="uniform", help="flow time t")
    parser.add_argument("--ema", action="store_true", help="evaluate (save) an EMA of the weights")
    parser.add_argument("--ema-max-decay", type=float, default=0.9999)
    parser.add_argument("--bf16", action="store_true", help="bf16 autocast for the forward pass (CUDA)")
    parser.add_argument("--ff-dim", type=int, default=2048, help="tokens: transformer feed-forward width")
    parser.add_argument("--dropout", type=float, default=0.1, help="tokens: transformer dropout")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=None, help="optimizer steps (instead of --epochs)")
    parser.add_argument("--save-every-steps", type=int, default=25000, help="with --steps")
    parser.add_argument("--learning-rate", type=float, default=None, help="default: pooled 1e-4, tokens 3e-4")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=None, help="default: pooled 500, tokens 2000")
    parser.add_argument("--grad-clip", type=float, default=10.0, help="Max gradient norm")
    parser.add_argument("--save-every", type=int, default=10, help="Save a checkpoint every n epochs")
    parser.add_argument("--video-backend", type=str, default="pyav", choices=["pyav", "torchcodec", "video_reader"])
    parser.add_argument(
        "--use-imagenet-pretrained",
        action="store_true",
        help="pretrained encoder weights: resnet18 ImageNet, DINOv3 LVD-1689M, AST AudioSet (needed for dinov3 / ast)",
    )
    parser.add_argument(
        "--relative-actions", action="store_true", help="UMI-style relative actions (absolute EEF targets in the data)"
    )
    parser.add_argument(
        "--reference-key", default=None, help="relative actions: the [xyz, rot6d] reference pose (default: the state)"
    )
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu, defaults to cuda if available")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    defaults = ARCHITECTURE_DEFAULTS[args.architecture]
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


if __name__ == "__main__":
    train(parse_args())
