"""B3b: a Gaussian splat of the cell from the wrist frames of the FIT episodes (runs in ~/tools/splat_env).

The sheet is static across episodes (registered hole xy within 1.6 / 0.2 mm), and the camera poses are known from the
robot (base_T_tcp @ tcp_T_camera), so all frames are used in the robot base frame directly, no SfM. Frames: every
frame before the plug release (the scene is static then); the plug + fingers in the bottom centre are masked out of
the loss. Every 10th frame is held back for validation. Gaussians start on a 30 x 30 cm patch at the hole's height
plus a few above it, and are densified / pruned with gsplat's DefaultStrategy.

usage: ~/tools/splat_env/bin/python plug_twin/train_splat.py [--steps 7000]
outputs: out/splat/splat.pt (Gaussian parameters), out/splat/val_*.png (real | splat), out/splat/metrics.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import DefaultStrategy, rasterization

sys.path.insert(0, "plug_twin")
import camera  # noqa: E402

CACHE = "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels/cache"
FIT = [0, 2, 4, 6, 8, 10]
OUT = Path("plug_twin/out/splat")
OCCLUDER = (60, 260, 110, 180)


def load_views():
    """(images (N,H,W,3) float [0,1], world-to-camera (N,4,4), masks (N,H,W), val flags (N,))."""
    images, viewmats, masks, val = [], [], [], []
    mask = np.ones((camera.HEIGHT, camera.WIDTH), np.float32)
    x0, x1, y0, y1 = OCCLUDER
    mask[y0:y1, x0:x1] = 0.0
    T_tcp_cam = camera.tcp_T_camera()
    for ep in FIT:
        z = np.load(f"{CACHE}/ep{ep}.npz")
        grip = z["grip"] * 1000
        release = int(np.argmax(grip > np.median(grip[:40]) + 3))
        for f in range(0, release):
            images.append(z["wrist"][f].astype(np.float32) / 255.0)
            viewmats.append(np.linalg.inv(camera.base_T_tcp(z["pose"][f].astype(float)) @ T_tcp_cam))
            masks.append(mask)
            val.append(f % 10 == 5)
    return np.stack(images), np.stack(viewmats).astype(np.float32), np.stack(masks), np.array(val)


def ssim(a, b):
    """mean SSIM of (1,3,H,W) images (11x11 gaussian window)."""
    c1, c2 = 0.01**2, 0.03**2
    g = torch.exp(-((torch.arange(11, device=a.device) - 5) ** 2) / (2 * 1.5**2))
    w = (g[:, None] * g[None, :] / g.sum() ** 2).expand(3, 1, 11, 11)
    mu_a, mu_b = F.conv2d(a, w, padding=5, groups=3), F.conv2d(b, w, padding=5, groups=3)
    s_a = F.conv2d(a * a, w, padding=5, groups=3) - mu_a**2
    s_b = F.conv2d(b * b, w, padding=5, groups=3) - mu_b**2
    s_ab = F.conv2d(a * b, w, padding=5, groups=3) - mu_a * mu_b
    return (((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (s_a + s_b + c2))).mean()


def init_gaussians(centre, n=60000, device="cuda"):
    rng = np.random.default_rng(0)
    patch = centre + np.column_stack(
        [rng.uniform(-0.15, 0.15, n), rng.uniform(-0.15, 0.15, n), rng.normal(0, 0.01, n)]
    )
    above = centre + np.column_stack([rng.uniform(-0.15, 0.15, n // 4), rng.uniform(-0.15, 0.15, n // 4),
                                      rng.uniform(0.0, 0.15, n // 4)])  # fmt: skip
    means = np.concatenate([patch, above]).astype(np.float32)
    m = len(means)
    params = {
        "means": torch.tensor(means, device=device),
        "scales": torch.full((m, 3), math.log(0.003), device=device),
        "quats": torch.tensor(rng.normal(size=(m, 4)), dtype=torch.float32, device=device),
        "opacities": torch.full((m,), -2.0, device=device),
        "colors": torch.full((m, 3), 0.0, device=device),  # logits, sigmoid -> colour
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in params.items()})


def render(params, viewmat, K, width=camera.WIDTH, height=camera.HEIGHT):
    image, alpha, info = rasterization(
        params["means"], F.normalize(params["quats"], dim=-1), params["scales"].exp(),
        torch.sigmoid(params["opacities"]), torch.sigmoid(params["colors"]), viewmat[None], K[None], width, height,
        packed=False, backgrounds=torch.zeros(1, 3, device=viewmat.device),
    )  # fmt: skip
    return image[0], alpha[0], info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=7000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    images, viewmats, masks, val = load_views()
    reg = json.load(open("plug_twin/out/hole_register.json"))
    centre = np.mean([reg[str(e)]["corrected_centre"] for e in FIT], axis=0)
    params = init_gaussians(centre, device=device)
    lrs = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3}
    optimizers = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
    strategy = DefaultStrategy(refine_stop_iter=int(args.steps * 0.6), verbose=False, absgrad=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=0.3)
    K = torch.tensor(camera.K, dtype=torch.float32, device=device)
    train_idx = np.flatnonzero(~val)
    imgs = torch.tensor(images, device=device)
    vms = torch.tensor(viewmats, device=device)
    msk = torch.tensor(masks, device=device)
    rng = np.random.default_rng(0)
    for step in range(args.steps):
        i = int(rng.choice(train_idx))
        image, alpha, info = render(params, vms[i], K)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        m = msk[i][..., None]
        l1 = (torch.abs(image - imgs[i]) * m).sum() / (m.sum() * 3)
        loss = 0.8 * l1 + 0.2 * (1 - ssim((image * m).permute(2, 0, 1)[None], (imgs[i] * m).permute(2, 0, 1)[None]))
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step % 1000 == 0:
            print(f"step {step} loss {loss.item():.4f} gaussians {len(params['means'])}", flush=True)
    # validation: held-back frames of the fit episodes
    errors, saved = [], 0
    with torch.no_grad():
        for i in np.flatnonzero(val):
            image, _, _ = render(params, vms[i], K)
            m = msk[i][..., None]
            errors.append(float((torch.abs(image - imgs[i]) * m).sum() / (m.sum() * 3) * 255))
            if saved < 6 and i % 7 == 0:
                import cv2

                pair = np.hstack([images[i], image.clamp(0, 1).cpu().numpy()])
                cv2.imwrite(
                    str(OUT / f"val_{saved}.png"), cv2.cvtColor((pair * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                )
                saved += 1
    torch.save({k: v.detach().cpu() for k, v in params.items()}, OUT / "splat.pt")
    metrics = {"val_mean_abs_err_0_255": float(np.mean(errors)), "n_val": len(errors), "n_train": len(train_idx),
               "gaussians": len(params["means"]), "steps": args.steps}  # fmt: skip
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
    print(metrics)


if __name__ == "__main__":
    main()
