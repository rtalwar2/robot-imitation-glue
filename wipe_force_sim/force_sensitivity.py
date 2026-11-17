"""Does a trained wiping policy USE its wrist F/T? (The user's hypothesis: the load cell as an auxiliary target
teaches it to.)

    python force_sensitivity.py --checkpoint <pretrained_model> --dataset ../datasets/wipe_sim/wipe_train_200 \
        [--frames 200] [--json out.json]

1. Force response. On contact frames (load > 1 N), the wrist force along the tool axis (state fz, both observation
   steps) is shifted by +-DELTA_N and the predicted chunk is compared with the unshifted one under the SAME diffusion
   noise. Reported: the mean change of the predicted positions along the tool axis, mm per N (positive = moves
   up / away when the force reads higher, the right reflex). The expert's own reflex is the PI loop's gain.
2. Input swaps (the plug sim's state_sensitivity.py): one input part replaced by another frame's, chunk displacement
   in mm and as a multiple of the run-to-run spread (same input, other noise).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "peg_sim_experiment"))
import state_sensitivity as plug  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from robot_imitation_glue.agents.lerobot_agent import make_lerobot_policy_for_inference  # noqa: E402

PARTS = {"tcp pose (6)": slice(0, 6), "wrist F/T (6)": slice(6, 12), "goal corners (12)": slice(12, 24)}
FZ = 8  # observation.state index of the wrist force along the tool axis
DELTA_N = 5.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    policy, pre, post = make_lerobot_policy_for_inference(str(args.checkpoint))
    policy.diffusion.num_inference_steps = 10
    dt = 0.1
    ds = LeRobotDataset(args.dataset.name, root=args.dataset,
                        delta_timestamps={plug.STATE: [-dt, 0.0], plug.IMG: [-dt, 0.0]})
    load = np.stack(ds.hf_dataset["instrumentation"])[:, 0]
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(np.nonzero(load > 1.0)[0], args.frames, replace=False)
    donors = rng.permutation(idx)
    items, donor_items = [ds[int(i)] for i in idx], [ds[int(i)] for i in donors]
    state = torch.stack([it[plug.STATE] for it in items])
    image = torch.stack([it[plug.IMG] for it in items])
    d_state = torch.stack([it[plug.STATE] for it in donor_items])
    d_image = torch.stack([it[plug.IMG] for it in donor_items])

    cfg = policy.config
    shape = (args.frames, cfg.horizon, cfg.action_feature.shape[0])
    gen = torch.Generator().manual_seed(args.seed)
    noise_a = torch.randn(shape, generator=gen).to(cfg.device)
    noise_b = torch.randn(shape, generator=gen).to(cfg.device)

    def disp(a, b):
        return 1000 * (a - b).norm(dim=-1).mean().item()

    base = plug.predict(policy, pre, post, state, image, noise_a)
    floor = disp(base, plug.predict(policy, pre, post, state, image, noise_b))
    out = {"checkpoint": str(args.checkpoint), "frames": args.frames, "run_to_run_mm": round(floor, 3)}
    for sign in (+1, -1):
        s = state.clone()
        s[..., FZ] += sign * DELTA_N
        dz = (plug.predict(policy, pre, post, s, image, noise_a) - base)[..., 2]  # tool-frame z (relative actions)
        out[f"dz_per_N_{'plus' if sign > 0 else 'minus'}"] = round(1000 * dz.mean().item() / (sign * DELTA_N), 4)
    out["force_response_mm_per_N"] = round((out["dz_per_N_plus"] + out["dz_per_N_minus"]) / 2, 4)
    swaps = {}
    for name, sl in PARTS.items():
        s = state.clone()
        s[..., sl] = d_state[..., sl]
        swaps[name] = disp(base, plug.predict(policy, pre, post, s, image, noise_a))
    swaps["wrist image"] = disp(base, plug.predict(policy, pre, post, state, d_image, noise_a))
    out["swap_mm"] = {k: round(v, 3) for k, v in swaps.items()}
    out["swap_x_run_to_run"] = {k: round(v / floor, 2) for k, v in swaps.items()}
    print(f"{args.checkpoint.parent.name}: force response {out['force_response_mm_per_N']:+.3f} mm/N "
          f"(+{DELTA_N:g} N: {out['dz_per_N_plus']:+.3f}, -{DELTA_N:g} N: {out['dz_per_N_minus']:+.3f}); run-to-run {floor:.2f} mm")
    for k, v in swaps.items():
        print(f"  swap {k:20s} {v:7.2f} mm  {v / floor:6.1f}x")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
