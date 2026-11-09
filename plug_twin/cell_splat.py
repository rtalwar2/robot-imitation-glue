"""B21: ONE plug-free splat of the cell from ALL wrist frames (approach, pushes, lift), for renders at camera poses the
demos never visited (perturbed sim demos, closed-loop sim evaluation).

The old renderer used per-state splats fine-tuned on narrow sets of views (state_splats.py); away from those views
they break (black smears, floaters). Here the cell is static apart from the plug, so every frame of every episode
supervises one splat, with the gripper (SAM 3 gripper mask / finger sprite) AND the plug (SAM 3 plug mask, dilated)
masked out of the loss; the plug is rendered as a separate posed object on top (render.render_wrist_posed).

Optional --plane: Gaussians within PLANE_BAND_M of the sheet are pulled onto the sheet plane and flattened (the sheet
is planar: keeps it a surface instead of a cloud that only looks right from the training views).

Leave-one-episode-out check (--holdout ep): train without that episode, then score every one of its frames
(masked L1, 0-255) binned by the camera's distance to the nearest training camera -> how the error grows away from
the training views. --pre-release-only reproduces the old base splat's frame selection for comparison.

    ~/tools/splat_env: python plug_twin/cell_splat.py [--holdout 4] [--plane] [--pre-release-only] [--steps 15000]
outputs: out/splat/cell[_tag].pt, out/splat/cell[_tag]_loo.json (with --holdout)
"""

import argparse
import json
import sys

import cv2
import numpy as np
import torch
from gsplat import DefaultStrategy

sys.path.insert(0, "plug_twin")
sys.path.insert(0, "plug_twin/twin_b")
import camera  # noqa: E402
import finger_sprites  # noqa: E402
import train_splat as ts  # noqa: E402
from state_splats import finger_mask  # noqa: E402

OUT = "plug_twin/out/splat"
PLUG_DILATE = 15
REFINE_STOP = 4500
BALANCE_MM = 10.0  # view-balanced sampling: each frame weighted by 1 / (frames with a camera within this distance)
PLANE_BAND_M = 0.004
BINS_MM = [0, 5, 10, 20, 40, 80, 1000]


def episode_views(ep, pre_release_only=False):
    z = np.load(f"{ts.CACHE}/ep{ep}.npz")
    z = {k: z[k] for k in ("grip", "pose", "wrist")}  # decompress once (z[k][f] per frame re-reads the whole array)
    grip = z["grip"] * 1000
    release = int(np.argmax(grip > np.median(grip[:40]) + 3))
    gm, valid = finger_sprites.gripper_masks(ep)
    plug = np.load(f"plug_twin/out/sam3/ep{ep}.npz")["plug"] > 0
    T = camera.tcp_T_camera()
    frames = range(release) if pre_release_only else range(len(grip))
    imgs, vms, masks, cams = [], [], [], []
    kernel = np.ones((PLUG_DILATE, PLUG_DILATE), np.uint8)
    for f in frames:
        m = finger_mask(z["grip"][f], gm[f] if valid[f] else None)
        if pre_release_only:
            x0, x1, y0, y1 = ts.OCCLUDER
            m[y0:y1, x0:x1] = 0.0
        m = m * (1 - cv2.dilate(plug[f].astype(np.uint8), kernel))
        cam = camera.base_T_tcp(z["pose"][f].astype(float)) @ T
        imgs.append(z["wrist"][f].astype(np.float32) / 255)
        vms.append(np.linalg.inv(cam))
        masks.append(m.astype(np.float32))
        cams.append(cam[:3, 3])
    return np.stack(imgs), np.stack(vms).astype(np.float32), np.stack(masks), np.stack(cams)


def train(episodes, steps, plane=False, pre_release_only=False, uniform=False, dev="cuda"):
    views = [episode_views(e, pre_release_only) for e in episodes]
    imgs, vms, masks, cams = (np.concatenate(a) for a in zip(*views))
    hole = np.array(json.load(open("plug_twin/out/hole_triangulated.json"))["hole_centre"])
    reg = json.load(open("plug_twin/out/hole_register.json"))
    centre = np.mean([reg[str(e)]["corrected_centre"] for e in ts.FIT], axis=0)
    params = ts.init_gaussians(centre, device=dev)
    lrs = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3}
    opts = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
    # densify only early (as train_splat's 7000-step run: refine until 4200); refining / opacity resets for longer
    # made the loss climb back (0.04 -> 0.15) and the error double. Position lr decays to 1 % over the run.
    strategy = DefaultStrategy(refine_stop_iter=REFINE_STOP, verbose=False, absgrad=False)
    strategy.check_sanity(params, opts)
    st = strategy.initialize_state(scene_scale=0.3)
    K = torch.tensor(camera.K, dtype=torch.float32, device=dev)
    I = torch.tensor(imgs, device=dev)
    V = torch.tensor(vms, device=dev)
    M = torch.tensor(masks, device=dev)
    z_sheet = float(centre[2])
    rng = np.random.default_rng(0)
    # most frames are close-up pushes: uniform sampling starves the few far views (the hover at the start became a
    # blur). Weight each frame by the inverse local density of camera positions.
    dens = np.array([(np.linalg.norm(cams - c, axis=1) < BALANCE_MM / 1000).sum() for c in cams])
    prob = np.ones(len(dens)) / len(dens) if uniform else (1.0 / dens) / (1.0 / dens).sum()
    order = rng.choice(len(I), size=steps, p=prob)
    for step in range(steps):
        i = int(order[step])
        image, _, info = ts.render(params, V[i], K)
        strategy.step_pre_backward(params, opts, st, step, info)
        m = M[i][..., None]
        l1 = (torch.abs(image - I[i]) * m).sum() / (m.sum() * 3)
        loss = 0.8 * l1 + 0.2 * (1 - ts.ssim((image * m).permute(2, 0, 1)[None], (I[i] * m).permute(2, 0, 1)[None]))
        if plane:
            dz = params["means"][:, 2] - z_sheet
            near = dz.abs() < PLANE_BAND_M
            if near.any():
                loss = loss + 10.0 * (dz[near] ** 2).mean() / PLANE_BAND_M**2 * 1e-2
                s = params["scales"][near].exp()
                loss = loss + 1e-2 * (s.min(dim=1).values / (s.max(dim=1).values + 1e-6)).mean()
        loss.backward()
        strategy.step_post_backward(params, opts, st, step, info)
        for g in opts["means"].param_groups:
            g["lr"] = lrs["means"] * 0.01 ** (step / steps)
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        if step % 2000 == 0:
            print(f"step {step} loss {loss.item():.4f} gaussians {len(params['means'])}", flush=True)
    del hole
    return params, cams


def score(params, ep, train_cams, dev="cuda"):
    imgs, vms, masks, cams = episode_views(ep)
    K = torch.tensor(camera.K, dtype=torch.float32, device=dev)
    d = np.array([np.linalg.norm(train_cams - c, axis=1).min() * 1000 for c in cams])
    err, tiles = [], []
    with torch.no_grad():
        for i in range(len(imgs)):
            img = ts.render(params, torch.tensor(vms[i], device=dev), K)[0].clamp(0, 1).cpu().numpy()
            m = masks[i][..., None]
            err.append(float((np.abs(img - imgs[i]) * m).sum() / (m.sum() * 3 + 1e-6) * 255))
            if i % max(1, len(imgs) // 6) == 0 and len(tiles) < 6:
                tiles.append(np.hstack([imgs[i], img]))
    err = np.array(err)
    bins = []
    for lo, hi in zip(BINS_MM[:-1], BINS_MM[1:]):
        sel = (d >= lo) & (d < hi)
        if sel.any():
            bins.append({"mm": [lo, hi], "n": int(sel.sum()), "err": round(float(err[sel].mean()), 2),
                         "err_p90": round(float(np.percentile(err[sel], 90)), 2)})  # fmt: skip
    return {"holdout": ep, "mean_err": round(float(err.mean()), 2), "bins": bins}, np.vstack(tiles), d, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=None)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--plane", action="store_true")
    ap.add_argument("--pre-release-only", action="store_true")
    ap.add_argument("--uniform", action="store_true", help="uniform frame sampling (no view balancing)")
    ap.add_argument("--episodes", default=",".join(map(str, ts.FIT)))
    a = ap.parse_args()
    eps = [int(e) for e in a.episodes.split(",") if int(e) != a.holdout]
    tag = ("_pre" if a.pre_release_only else "") + ("_plane" if a.plane else "") + ("_uni" if a.uniform else "")
    tag += f"_ho{a.holdout}" if a.holdout is not None else ""
    params, cams = train(eps, a.steps, a.plane, a.pre_release_only, a.uniform)
    torch.save({k: v.detach().cpu() for k, v in params.items()}, f"{OUT}/cell{tag}.pt")
    np.save(f"{OUT}/cell{tag}_cams.npy", cams)
    if a.holdout is not None:
        res, tiles, d, err = score(params, a.holdout, cams)
        res.update(train_episodes=eps, steps=a.steps, plane=a.plane, pre_release_only=a.pre_release_only)
        json.dump(res, open(f"{OUT}/cell{tag}_loo.json", "w"), indent=1)
        np.savez(f"{OUT}/cell{tag}_loo_frames.npz", d=d, err=err)
        cv2.imwrite(f"{OUT}/cell{tag}_loo.png", cv2.cvtColor((tiles * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
