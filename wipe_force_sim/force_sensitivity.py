"""Swap test (PLAN §4 "F/T use"): which inputs move a trained policy's actions, on contact frames?

    python force_sensitivity.py --checkpoint <pretrained_model> --dataset ../datasets/wipe_force_sim/wipe_force_100_imp \
        [--frames 200] [--json results/swap/<run>.json]

Use the dataset the model was trained on (its F/T version). Frames: N random frames of the 100 demos with
load > 0.5 N (metrics.CONTACT_N), both observation steps (t-1, t). One input part is replaced by the same part of
another random contact frame (both steps), and the predicted chunk is compared with the unperturbed prediction under
the SAME diffusion noise (DDIM is deterministic given the noise), so any change comes from the input alone.
Reference: the run-to-run spread (same input, other noise). Reported: mean displacement of the chunk's predicted
positions (relative actions = in the tool frame at the observation), mm, and as a multiple of the run-to-run spread.
Parts: pose (relative_eef, 9), F/T (6), corners (12), image, command. The command swap replaces the setpoint by one of
the OTHER two training setpoints (random), so it never swaps a value for itself.
Also the force response: the wrist fz (both steps) shifted by +-DELTA_N; mean change of the predicted tool-frame z,
mm per N (positive = the tool moves up / away when the force reads higher, the right reflex).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES  # noqa: E402

from metrics import CONTACT_N  # noqa: E402
from policy_obs import COMMAND, CORNERS, EEF_POSE_KEY, FT, REL, STATE_KEY, WRIST_KEY  # noqa: E402
from robot_imitation_glue.agents.lerobot_agent import make_lerobot_policy  # noqa: E402

PARTS = {"pose (9)": REL, "F/T (6)": FT, "corners (12)": CORNERS}
FZ = FT[2]
DELTA_N = 2.0
TRAIN_SETPOINTS = np.array([3.0, 7.0, 11.0])


def predict(policy, pre, post, state, image, eef, noise) -> torch.Tensor:
    """chunk positions (B, horizon, 3) in metres (relative), for raw (B, 2, 28) state, (B, 2, 3, H, W) images."""
    batch = pre({STATE_KEY: state.clone(), WRIST_KEY: image.clone(), EEF_POSE_KEY: eef.clone()})
    batch[OBS_IMAGES] = torch.stack([batch[WRIST_KEY]], dim=-4)
    with torch.no_grad():
        actions = policy.diffusion.generate_actions(batch, noise=noise)
    return post(actions)[..., :3].cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    policy, pre, post = make_lerobot_policy(str(args.checkpoint))
    policy.diffusion.num_inference_steps = 10  # as in eval.py
    dt = 0.1
    ds = LeRobotDataset(args.dataset.name, root=args.dataset,
                        delta_timestamps={STATE_KEY: [-dt, 0.0], WRIST_KEY: [-dt, 0.0], EEF_POSE_KEY: [-dt, 0.0]})
    load = np.stack(ds.hf_dataset["instrumentation"])[:, 0]
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(np.flatnonzero(load > CONTACT_N), args.frames, replace=False)
    donors = rng.permutation(idx)
    items, donor_items = [ds[int(i)] for i in idx], [ds[int(i)] for i in donors]
    stack = lambda its, k: torch.stack([it[k] for it in its])  # noqa: E731
    state, image, eef = stack(items, STATE_KEY), stack(items, WRIST_KEY), stack(items, EEF_POSE_KEY)
    d_state, d_image = stack(donor_items, STATE_KEY), stack(donor_items, WRIST_KEY)

    cfg = policy.config
    shape = (args.frames, cfg.horizon, cfg.output_features["action"].shape[0])
    gen = torch.Generator().manual_seed(args.seed)
    noise_a = torch.randn(shape, generator=gen).to(cfg.device)
    noise_b = torch.randn(shape, generator=gen).to(cfg.device)

    def disp(a, b):
        return 1000 * (a - b).norm(dim=-1).mean().item()

    base = predict(policy, pre, post, state, image, eef, noise_a)
    floor = disp(base, predict(policy, pre, post, state, image, eef, noise_b))
    out = {"checkpoint": str(args.checkpoint), "dataset": str(args.dataset), "frames": args.frames,
           "run_to_run_mm": round(floor, 3)}
    for sign in (+1, -1):
        s = state.clone()
        s[..., FZ] += sign * DELTA_N
        dz = (predict(policy, pre, post, s, image, eef, noise_a) - base)[..., 2]
        out[f"dz_per_N_{'plus' if sign > 0 else 'minus'}"] = round(1000 * dz.mean().item() / (sign * DELTA_N), 4)
    out["force_response_mm_per_N"] = round((out["dz_per_N_plus"] + out["dz_per_N_minus"]) / 2, 4)
    swaps = {}
    for name, sl in PARTS.items():
        s = state.clone()
        s[..., sl] = d_state[..., sl]
        swaps[name] = disp(base, predict(policy, pre, post, s, image, eef, noise_a))
    swaps["image"] = disp(base, predict(policy, pre, post, state, d_image, eef, noise_a))
    s = state.clone()
    cmd = s[:, -1, COMMAND].numpy()
    other = np.array([rng.choice(TRAIN_SETPOINTS[TRAIN_SETPOINTS != c]) for c in cmd], np.float32)
    s[..., COMMAND] = torch.from_numpy(other)[:, None]
    swaps["command"] = disp(base, predict(policy, pre, post, s, image, eef, noise_a))
    out["swap_mm"] = {k: round(v, 3) for k, v in swaps.items()}
    out["swap_x_run_to_run"] = {k: round(v / floor, 2) for k, v in swaps.items()}
    print(f"{args.checkpoint}: force response {out['force_response_mm_per_N']:+.3f} mm/N; run-to-run {floor:.2f} mm")
    for k, v in swaps.items():
        print(f"  swap {k:14s} {v:7.2f} mm  {v / floor:6.1f}x")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
