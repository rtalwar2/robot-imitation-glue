"""Which Gaussians of each state splat are the PLUG: those whose centre falls inside the SAM 3 plug mask in > 80 % of
that state's training frames in which they are in view (>= 20 views). Image-space selection, because the splat's
depth is poor (the plug Gaussians spread over +-10 mm in height). Used by the posed wrist render
(twin_b/render.render_wrist_posed): the plug from the seated splat is moved by the physics' plug pose; the other
states' plugs are removed from their backgrounds.   ~/tools/splat_env: python plug_twin/plug_gaussians.py
Output: out/splat/plug_gauss_idx_<state>.npy (+ plug_gauss_idx.npy = seated, the posed plug).
"""

import json
import sys

import numpy as np
import torch

sys.path.insert(0, "plug_twin")
import camera  # noqa: E402
import finger_sprites as fs  # noqa: E402
from state_splats import state_frames  # noqa: E402

FRACTION, MIN_VIEWS, NEAR_M = 0.8, 20, 0.045


def plug_indices(state, labels, hole):
    p = torch.load(f"plug_twin/out/splat/state_{state}.pt")
    m = p["means"].numpy()
    near = np.flatnonzero(np.linalg.norm(m - hole, axis=1) < NEAR_M)
    M = m[near]
    K, T = np.array(camera.K), camera.tcp_T_camera()
    in_view, in_mask = np.zeros(len(M)), np.zeros(len(M))
    for ep in fs.FIT:
        z = np.load(f"{fs.CACHE}/ep{ep}.npz")
        pm = np.load(f"plug_twin/out/sam3/ep{ep}.npz")["plug"] > 0
        for f in state_frames(z, ep, state, labels):
            if not pm[f].any():
                continue
            V = np.linalg.inv(camera.base_T_tcp(z["pose"][f].astype(float)) @ T)
            pc = M @ V[:3, :3].T + V[:3, 3]
            uv = pc @ K.T
            u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
            ok = (pc[:, 2] > 0.02) & (u >= 0) & (u < camera.WIDTH) & (v >= 0) & (v < camera.HEIGHT)
            in_view[ok] += 1
            in_mask[np.flatnonzero(ok)] += pm[f][v[ok].astype(int), u[ok].astype(int)]
    sel = (in_mask / np.maximum(in_view, 1) > FRACTION) & (in_view >= MIN_VIEWS)
    return near[sel]


def main():
    labels = json.load(open("outputs/plugs/seat_labels/seat_labels.json"))
    hole = np.array(json.load(open("plug_twin/out/hole_triangulated.json"))["hole_centre"])
    for state in ("on_hole", "partial", "seated"):
        idx = plug_indices(state, labels, hole)
        np.save(f"plug_twin/out/splat/plug_gauss_idx_{state}.npy", idx)
        if state == "seated":
            np.save("plug_twin/out/splat/plug_gauss_idx.npy", idx)
        print(state, "plug gaussians", len(idx), flush=True)


if __name__ == "__main__":
    main()
