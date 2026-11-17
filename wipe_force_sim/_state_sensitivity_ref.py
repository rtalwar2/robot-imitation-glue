"""Which inputs move a trained policy's actions? (The bottle's audio-sensitivity test, applied to the plug sim.)

    python state_sensitivity.py --checkpoint <pretrained_model> --dataset <its training dataset root> [--frames 100]

On N random training frames, one input part is replaced by the same part from another random frame (both
observation steps), and the predicted action chunk is compared with the unperturbed prediction under the SAME
diffusion noise (DDIM is deterministic given the noise), so any change is caused by the input alone. The
reference is the run-to-run spread: the same input under two different noises. Reported: mean displacement of
the chunk's predicted positions (relative actions, i.e. in the tool frame at the observation), in mm.
Parts: tcp pose (state 0:6), wrist F/T (6:12), goal (12:18), wrist image.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES  # noqa: E402

from robot_imitation_glue.agents.lerobot_agent import make_lerobot_policy_for_inference  # noqa: E402

IMG = "observation.images.wrist_image"
STATE = "observation.state"
PARTS = {"tcp pose (6)": slice(0, 6), "wrist F/T (6)": slice(6, 12), "goal (6)": slice(12, 18)}


def predict(policy, pre, post, state: torch.Tensor, image: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Chunk positions (B, n_action_steps, 3) in metres, for raw (B, 2, 18) state and (B, 2, 3, H, W) images."""
    batch = pre({STATE: state.clone(), IMG: image.clone()})
    batch[OBS_IMAGES] = torch.stack([batch[IMG]], dim=-4)
    with torch.no_grad():
        actions, _ = policy.diffusion.generate_actions(batch, noise=noise)
    return post(actions)[..., :3].cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    policy, pre, post = make_lerobot_policy_for_inference(str(args.checkpoint))
    policy.diffusion.num_inference_steps = 10  # as in eval.py
    dt = 1.0 / 10
    ds = LeRobotDataset(args.dataset.name, root=args.dataset, delta_timestamps={STATE: [-dt, 0.0], IMG: [-dt, 0.0]})
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(ds), args.frames, replace=False)
    donors = rng.permutation(idx)
    items = [ds[int(i)] for i in idx]
    donor_items = [ds[int(i)] for i in donors]
    state = torch.stack([it[STATE] for it in items])
    image = torch.stack([it[IMG] for it in items])
    d_state = torch.stack([it[STATE] for it in donor_items])
    d_image = torch.stack([it[IMG] for it in donor_items])

    cfg = policy.config
    shape = (args.frames, cfg.horizon, cfg.action_feature.shape[0])
    gen = torch.Generator().manual_seed(args.seed)
    noise_a = torch.randn(shape, generator=gen).to(policy.config.device)
    noise_b = torch.randn(shape, generator=gen).to(policy.config.device)

    def disp(a, b):
        return 1000 * (a - b).norm(dim=-1).mean().item()

    base = predict(policy, pre, post, state, image, noise_a)
    floor = disp(base, predict(policy, pre, post, state, image, noise_b))
    rows = [("same input, other diffusion noise", floor)]
    for name, sl in PARTS.items():
        s = state.clone()
        s[..., sl] = d_state[..., sl]
        rows.append((f"swap {name}", disp(base, predict(policy, pre, post, s, image, noise_a))))
    rows.append(("swap wrist image", disp(base, predict(policy, pre, post, state, d_image, noise_a))))
    reach = 1000 * base.norm(dim=-1).mean().item()
    print(f"{args.checkpoint.parent.name}: {args.frames} frames; mean predicted displacement within a chunk {reach:.1f} mm")
    print(f"{'input changed':36s} {'chunk moves (mm)':>16s} {'x run-to-run':>12s}")
    for name, v in rows:
        print(f"{name:36s} {v:16.2f} {v / floor:12.1f}")


if __name__ == "__main__":
    main()
