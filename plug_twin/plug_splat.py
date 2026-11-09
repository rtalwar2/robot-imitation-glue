"""B22: the plug as its own splat ON ITS KNOWN SHAPE, rendered over the plug-free cell splat (cell_splat.py).

The plug cut out of the seated state splat (plug_gaussians.py) inherited that splat's poor depth (+-10 mm), so it
only looked right near the seated training views. Here the Gaussians sit on the plug's surface -- the MuJoCo twin's
shape (mj_physics: flange R_CAP x H_FLANGE, dome R_DOME on top up to H_CAP) -- as flat discs oriented along the surface,
and only their colour, opacity and in-surface size are learned, plus one global offset of the plug (the hole's
triangulated height is uncertain by ~3 mm). Trained on the seated frames (seat + 3 to the end, incl. the lift: the
plug's pose is known there: centred on the hole, flange on the sheet) of the FIT episodes, against the full image
(minus the gripper) with the cell splat frozen behind it.

    ~/tools/splat_env: python plug_twin/plug_splat.py [cell splat = out/splat/cell.pt]
outputs: out/splat/plug_shape.pt (Gaussians in the base frame at the seated pose), out/splat/plug_shape_val.png
"""

import json
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

sys.path.insert(0, "plug_twin")
sys.path.insert(0, "plug_twin/twin_b")
import camera  # noqa: E402
import finger_sprites  # noqa: E402
import mj_physics as M  # noqa: E402
import train_splat as ts  # noqa: E402
from state_splats import finger_mask  # noqa: E402

STEPS = 4000
SPACING_M = 0.0008


def surface_points():
    """(N, 3) points and (N, 3) unit normals on the plug (frame: hole centre on the sheet's top, z up)."""
    pts, nrm = [], []

    def disc(r0, r1, z):
        for r in np.arange(r0 + SPACING_M / 2, r1, SPACING_M):
            k = max(6, int(2 * np.pi * r / SPACING_M))
            a = np.arange(k) * 2 * np.pi / k
            pts.append(np.column_stack([r * np.cos(a), r * np.sin(a), np.full(k, z)]))
            nrm.append(np.tile([0, 0, 1.0], (k, 1)))

    def side(r, z0, z1):
        k = int(2 * np.pi * r / SPACING_M)
        a = np.arange(k) * 2 * np.pi / k
        for z in np.arange(z0 + SPACING_M / 2, z1, SPACING_M):
            pts.append(np.column_stack([r * np.cos(a), r * np.sin(a), np.full(k, z)]))
            nrm.append(np.column_stack([np.cos(a), np.sin(a), np.zeros(k)]))

    pts.append(np.zeros((1, 3)) + [0, 0, M.H_CAP])
    nrm.append(np.array([[0, 0, 1.0]]))
    disc(0.0, M.R_DOME, M.H_CAP)  # dome top
    side(M.R_DOME, M.H_FLANGE, M.H_CAP)  # dome side
    disc(M.R_DOME, M.R_CAP, M.H_FLANGE)  # flange top (annulus)
    side(M.R_CAP, 0.0, M.H_FLANGE)  # flange rim
    return np.concatenate(pts), np.concatenate(nrm)


def normal_quats(n):
    """(w, x, y, z) quaternions rotating the local z axis onto the normals (the discs' flat axis)."""
    z = np.array([0, 0, 1.0])
    q = []
    for v in n:
        c = np.cross(z, v)
        d = float(z @ v)
        if np.linalg.norm(c) < 1e-9:
            q.append([1, 0, 0, 0] if d > 0 else [0, 1, 0, 0])
            continue
        q.append(np.r_[1 + d, c] / np.linalg.norm(np.r_[1 + d, c]))
    return np.array(q, np.float32)


def seated_views(labels):
    imgs, vms, masks = [], [], []
    T = camera.tcp_T_camera()
    for ep in ts.FIT:
        z = np.load(f"{ts.CACHE}/ep{ep}.npz")
        z = {k: z[k] for k in ("grip", "pose", "wrist")}
        gm, valid = finger_sprites.gripper_masks(ep)
        for f in range(labels[str(ep)]["seated_frame"] + 3, len(z["grip"])):
            imgs.append(z["wrist"][f].astype(np.float32) / 255)
            vms.append(np.linalg.inv(camera.base_T_tcp(z["pose"][f].astype(float)) @ T))
            masks.append(finger_mask(z["grip"][f], gm[f] if valid[f] else None))
    return np.stack(imgs), np.stack(vms).astype(np.float32), np.stack(masks)


def main():
    dev = "cuda"
    cell_path = sys.argv[1] if len(sys.argv) > 1 else "plug_twin/out/splat/cell.pt"
    labels = json.load(open("outputs/plugs/seat_labels/seat_labels.json"))
    hole = np.array(json.load(open("plug_twin/out/hole_triangulated.json"))["hole_centre"])
    bg = {k: v.to(dev) for k, v in torch.load(cell_path).items()}
    rel = bg["means"] - torch.tensor(hole, dtype=torch.float32, device=dev)  # as render.cell_without_hole_light
    keep = ~((torch.linalg.norm(rel[:, :2], dim=1) < 0.012) & (rel[:, 2] > -0.03) & (rel[:, 2] < 0.012))
    bg = {k: v[keep] for k, v in bg.items()}
    pts, nrm = surface_points()
    n = len(pts)
    base_means = torch.tensor(pts + hole, dtype=torch.float32, device=dev)
    quats = torch.tensor(normal_quats(nrm), device=dev)
    P = torch.nn.ParameterDict({
        "colors": torch.nn.Parameter(torch.full((n, 3), -2.5, device=dev)),  # dark rubber to start
        "opacities": torch.nn.Parameter(torch.full((n,), 2.0, device=dev)),
        "scales_xy": torch.nn.Parameter(torch.full((n, 2), float(np.log(SPACING_M * 0.8)), device=dev)),
        "offset": torch.nn.Parameter(torch.zeros(3, device=dev)),
    })  # fmt: skip
    opt = torch.optim.Adam([
        {"params": [P["colors"]], "lr": 2e-2}, {"params": [P["opacities"]], "lr": 5e-2},
        {"params": [P["scales_xy"]], "lr": 5e-3}, {"params": [P["offset"]], "lr": 2e-4},
    ])  # fmt: skip
    imgs, vms, masks = seated_views(labels)
    val = np.arange(len(imgs)) % 10 == 5
    I, V, Mk = (torch.tensor(a, device=dev) for a in (imgs, vms, masks))
    K = torch.tensor(camera.K, dtype=torch.float32, device=dev)
    flat = float(np.log(1e-5))

    def render(i):
        scales = torch.cat([P["scales_xy"], torch.full((n, 1), flat, device=dev)], 1).exp()
        img, _, _ = rasterization(
            torch.cat([bg["means"], base_means + P["offset"]]),
            torch.cat([F.normalize(bg["quats"], dim=-1), quats]),
            torch.cat([bg["scales"].exp(), scales]),
            torch.sigmoid(torch.cat([bg["opacities"], P["opacities"]])),
            torch.sigmoid(torch.cat([bg["colors"], P["colors"]])),
            V[i][None], K[None], camera.WIDTH, camera.HEIGHT, packed=False,
        )  # fmt: skip
        return img[0]

    rng = np.random.default_rng(0)
    train = np.flatnonzero(~val)
    for step in range(STEPS):
        i = int(rng.choice(train))
        img = render(i)
        m = Mk[i][..., None]
        l1 = (torch.abs(img - I[i]) * m).sum() / (m.sum() * 3)
        loss = 0.8 * l1 + 0.2 * (1 - ts.ssim((img * m).permute(2, 0, 1)[None], (I[i] * m).permute(2, 0, 1)[None]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.4f} offset mm {(P['offset'] * 1000).detach().cpu().numpy().round(2)}",
                  flush=True)  # fmt: skip
    errs, tiles = [], []
    with torch.no_grad():
        for k, i in enumerate(np.flatnonzero(val)):
            img = render(i).clamp(0, 1).cpu().numpy()
            errs.append(float((np.abs(img - imgs[i]) * masks[i][..., None]).sum() / (masks[i].sum() * 3) * 255))
            if k % 8 == 0 and len(tiles) < 6:
                tiles.append(np.hstack([imgs[i], img]))
    cv2.imwrite("plug_twin/out/splat/plug_shape_val.png",
                cv2.cvtColor((np.vstack(tiles) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))  # fmt: skip
    scales = torch.cat([P["scales_xy"], torch.full((n, 1), flat, device=dev)], 1)
    torch.save({"means": (base_means + P["offset"]).detach().cpu(), "quats": quats.cpu(), "scales": scales.detach().cpu(),
                "opacities": P["opacities"].detach().cpu(), "colors": P["colors"].detach().cpu()},
               "plug_twin/out/splat/plug_shape.pt")  # fmt: skip
    print(json.dumps({"gaussians": n, "val_err": round(float(np.mean(errs)), 2), "frames": len(imgs),
                      "offset_mm": (P["offset"] * 1000).detach().cpu().numpy().round(2).tolist()}), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
