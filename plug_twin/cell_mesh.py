"""B23: a textured MESH of the cell (the sheet panel around the hole) for mesh renderers (MuJoCo now, Blender later).

Geometry: the cell splat's (cell_splat.py) expected depth, rendered from the real wrist views (view-balanced subset),
back-projected to base-frame points and fused into a height map z(x, y) on a GRID_MM grid (median per cell, holes
filled, smoothed); the hole itself is cut out (radius R_HOLE). The camera looks down at the panel, so a height map
covers what the wrist camera sees.
Texture: every real frame (gripper + plug masked, SAM 3) projected onto the mesh; per texel the median colour (the
lamp's moving highlights are suppressed: a diffuse, view-independent appearance, rendered unlit).

    ~/tools/splat_env (activated): python plug_twin/cell_mesh.py
outputs: out/mesh/cell.obj (+ cell.png texture, cell_coverage.png), out/mesh/cell.json (grid definition)
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from scipy import ndimage

sys.path.insert(0, "plug_twin")
sys.path.insert(0, "plug_twin/twin_b")
import camera  # noqa: E402
import cell_splat  # noqa: E402
import train_splat as ts  # noqa: E402

OUT = Path("plug_twin/out/mesh")
HALF_MM = (110.0, 90.0)  # grid half extent along base x / y around the hole
GRID_MM = 1.0
TEX_PER_MM = 4  # texture resolution
R_HOLE_MM = 10.0
N_DEPTH_VIEWS = 600


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    hole = np.array(json.load(open("plug_twin/out/hole_triangulated.json"))["hole_centre"])
    p = {k: v.to(dev) for k, v in torch.load("plug_twin/out/splat/cell.pt").items()}
    views = [cell_splat.episode_views(e) for e in ts.FIT]
    imgs, vms, masks, cams = (np.concatenate(a) for a in zip(*views))
    K = torch.tensor(camera.K, dtype=torch.float32, device=dev)
    Kinv = np.linalg.inv(camera.K)
    # 1. depth fusion
    rng = np.random.default_rng(0)
    dens = np.array([(np.linalg.norm(cams - c, axis=1) < 0.01).sum() for c in cams])
    sel = rng.choice(len(cams), size=min(N_DEPTH_VIEWS, len(cams)), replace=False, p=(1 / dens) / (1 / dens).sum())
    nx, ny = int(2 * HALF_MM[0] / GRID_MM), int(2 * HALF_MM[1] / GRID_MM)
    cells = [[] for _ in range(nx * ny)]
    vv, uu = np.mgrid[0 : camera.HEIGHT : 2, 0 : camera.WIDTH : 2]
    rays = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], 1) @ Kinv.T
    for i in sel:
        with torch.no_grad():
            out, alpha, _ = rasterization(
                p["means"], F.normalize(p["quats"], dim=-1), p["scales"].exp(), torch.sigmoid(p["opacities"]),
                torch.sigmoid(p["colors"]), torch.tensor(vms[i], device=dev)[None], K[None], camera.WIDTH,
                camera.HEIGHT, packed=False, render_mode="RGB+ED",
            )  # fmt: skip
        depth = out[0, ..., 3].cpu().numpy()[::2, ::2].ravel()
        a = alpha[0, ..., 0].cpu().numpy()[::2, ::2].ravel()
        m = masks[i][::2, ::2].ravel() > 0.5
        ok = (a > 0.95) & m & (depth > 0.03)
        pc = rays[ok] * depth[ok, None]
        cam_T = np.linalg.inv(vms[i])
        pw = pc @ cam_T[:3, :3].T + cam_T[:3, 3]
        gx = ((pw[:, 0] - hole[0]) * 1000 + HALF_MM[0]) / GRID_MM
        gy = ((pw[:, 1] - hole[1]) * 1000 + HALF_MM[1]) / GRID_MM
        inside = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
        for c, z in zip((gy[inside].astype(int) * nx + gx[inside].astype(int)), pw[inside, 2]):
            cells[c].append(z)
    count = np.array([len(c) for c in cells]).reshape(ny, nx)
    zmap = np.array([np.median(c) if len(c) >= 5 else np.nan for c in cells]).reshape(ny, nx)
    valid = ~np.isnan(zmap)
    # fill unseen cells from the nearest seen ones, then smooth (the splat's depth is noisy at the mm scale)
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    zf = zmap[tuple(idx)]
    zf = ndimage.median_filter(zf, size=5)
    zf = ndimage.gaussian_filter(zf, 2.0)
    # the sheet around the hole is flat (the twin's physics plane): blend to the hole's height within 20 mm
    xs = (np.arange(nx) + 0.5) * GRID_MM - HALF_MM[0]
    ys = (np.arange(ny) + 0.5) * GRID_MM - HALF_MM[1]
    X, Y = np.meshgrid(xs, ys)
    r = np.hypot(X, Y)
    w = np.clip((r - 20) / 15, 0, 1)
    zf = (1 - w) * hole[2] + w * zf
    print("height map: seen cells", int(valid.sum()), "of", valid.size,
          "z range mm", np.round((np.nanpercentile(zmap, [2, 50, 98]) - hole[2]) * 1000, 1))  # fmt: skip
    # 2. texture: median of the frames projected onto the height map
    tw, th = int(2 * HALF_MM[0] * TEX_PER_MM), int(2 * HALF_MM[1] * TEX_PER_MM)
    tx = ((np.arange(tw) + 0.5) / TEX_PER_MM - HALF_MM[0])
    ty = ((np.arange(th) + 0.5) / TEX_PER_MM - HALF_MM[1])
    TX, TY = np.meshgrid(tx, ty)
    TZ = ndimage.map_coordinates(zf, [(TY + HALF_MM[1]) / GRID_MM - 0.5, (TX + HALF_MM[0]) / GRID_MM - 0.5], order=1,
                                 mode="nearest")  # fmt: skip
    P = np.stack([hole[0] + TX.ravel() / 1000, hole[1] + TY.ravel() / 1000, TZ.ravel()], 1)
    samples = []
    tex_sel = rng.choice(len(cams), size=min(400, len(cams)), replace=False, p=(1 / dens) / (1 / dens).sum())
    for i in tex_sel:
        V = vms[i]
        pc = P @ V[:3, :3].T + V[:3, 3]
        uv = pc @ camera.K.T
        u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
        ok = (pc[:, 2] > 0.03) & (u >= 0) & (u < camera.WIDTH - 1) & (v >= 0) & (v < camera.HEIGHT - 1)
        col = np.full((len(P), 3), np.nan, np.float32)
        ui, vi = u[ok].astype(int), v[ok].astype(int)
        good = masks[i][vi, ui] > 0.5
        idx_ok = np.flatnonzero(ok)[good]
        col[idx_ok] = imgs[i][vi[good], ui[good]]
        samples.append(col.astype(np.float16))
    S = np.stack(samples).astype(np.float32)
    cover = (~np.isnan(S[..., 0])).sum(0).reshape(th, tw)
    tex = np.nanmedian(S, axis=0).reshape(th, tw, 3)
    hole_px = np.hypot(TX, TY) < R_HOLE_MM
    tex[np.isnan(tex)] = np.nanmedian(tex)
    tex[hole_px] = 0.0
    cv2.imwrite(str(OUT / "cell.png"), cv2.cvtColor((np.clip(tex[::-1], 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(OUT / "cell_coverage.png"), np.clip(cover[::-1] * 4, 0, 255).astype(np.uint8))
    # 3. mesh (vertices relative to the hole centre, metres), hole cut out, UV = planar
    verts, uvs, faces = [], [], []
    vid = -np.ones((ny + 1, nx + 1), int)
    gx = np.arange(nx + 1) * GRID_MM - HALF_MM[0]
    gy = np.arange(ny + 1) * GRID_MM - HALF_MM[1]
    zc = ndimage.map_coordinates(zf, np.meshgrid(np.arange(ny + 1) - 0.5, np.arange(nx + 1) - 0.5, indexing="ij"),
                                 order=1, mode="nearest")  # fmt: skip
    for j in range(ny + 1):
        for i in range(nx + 1):
            vid[j, i] = len(verts)
            verts.append((gx[i] / 1000, gy[j] / 1000, zc[j, i] - hole[2]))
            uvs.append(((gx[i] + HALF_MM[0]) / (2 * HALF_MM[0]), (gy[j] + HALF_MM[1]) / (2 * HALF_MM[1])))
    for j in range(ny):
        for i in range(nx):
            cx, cy = (gx[i] + gx[i + 1]) / 2, (gy[j] + gy[j + 1]) / 2
            if np.hypot(cx, cy) < R_HOLE_MM:
                continue
            a, b, c, d = vid[j, i], vid[j, i + 1], vid[j + 1, i + 1], vid[j + 1, i]
            faces += [(a, b, c), (a, c, d)]
    with open(OUT / "cell.obj", "w") as f:
        for v in verts:
            f.write("v %.6f %.6f %.6f\n" % v)
        for t in uvs:
            f.write("vt %.6f %.6f\n" % t)
        for a, b, c in faces:
            f.write(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n")
    json.dump({"hole_centre": hole.tolist(), "half_mm": HALF_MM, "grid_mm": GRID_MM, "tex_per_mm": TEX_PER_MM},
              open(OUT / "cell.json", "w"), indent=1)  # fmt: skip
    print("mesh", len(verts), "vertices", len(faces), "faces; texture", tw, "x", th, flush=True)


if __name__ == "__main__":
    main()
