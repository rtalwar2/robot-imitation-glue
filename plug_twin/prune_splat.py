"""B3c: remove the Gaussians the training never supervised: those whose centre never projects into an UNMASKED pixel
of any training view (they sit in the always-occluded bottom-centre region and show up as blobs once the gripper
moves), plus the nearly transparent ones. Re-renders the validation grid. Runs in ~/tools/splat_env."""

import json
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "plug_twin")
import camera  # noqa: E402
import train_splat as ts  # noqa: E402


def main():
    params = torch.load("plug_twin/out/splat/splat.pt")
    images, viewmats, masks, val = ts.load_views()
    means = params["means"].numpy().astype(np.float64)
    seen = np.zeros(len(means), dtype=bool)
    hom = np.c_[means, np.ones(len(means))]
    for vm, mask in zip(viewmats[~val], masks[~val]):
        p = (vm @ hom.T).T[:, :3]
        front = p[:, 2] > 0.01
        uv = (camera.K @ p.T).T
        uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-9)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inside = front & (u >= 0) & (u < camera.WIDTH) & (v >= 0) & (v < camera.HEIGHT)
        idx = np.flatnonzero(inside)
        seen[idx[mask[v[idx], u[idx]] > 0]] = True
    opaque = torch.sigmoid(params["opacities"]).numpy() > 0.02
    keep = seen & opaque
    pruned = {k: v[torch.from_numpy(keep)] for k, v in params.items()}
    torch.save(pruned, "plug_twin/out/splat/splat_pruned.pt")
    # validation renders + error, as in train_splat
    device = "cuda"
    p = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(device)) for k, v in pruned.items()})
    K = torch.tensor(camera.K, dtype=torch.float32, device=device)
    errs, tiles = [], []
    with torch.no_grad():
        for n, i in enumerate(np.flatnonzero(val)):
            img, _, _ = ts.render(p, torch.tensor(viewmats[i], device=device), K)
            img = img.clamp(0, 1).cpu().numpy()
            m = masks[i][..., None]
            errs.append(float((np.abs(img - images[i]) * m).sum() / (m.sum() * 3) * 255))
            if n % 12 == 0 and len(tiles) < 6:
                tiles.append(np.hstack([images[i], img]))
    grid = np.vstack([np.hstack(tiles[k : k + 2]) for k in range(0, len(tiles) - 1, 2)])
    cv2.imwrite(
        "plug_twin/out/splat/val_grid_pruned.png", cv2.cvtColor((grid * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    )
    result = {"kept": int(keep.sum()), "removed_unseen": int((~seen).sum()), "removed_transparent": int((seen & ~opaque).sum()),
              "val_mean_abs_err_0_255": float(np.mean(errs))}  # fmt: skip
    json.dump(result, open("plug_twin/out/splat/prune.json", "w"), indent=2)
    print(result)


if __name__ == "__main__":
    main()
