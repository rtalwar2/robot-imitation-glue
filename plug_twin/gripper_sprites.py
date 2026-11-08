"""B4a: photo sprites (RGBA, in the wrist image) of the gripper, which is rigid in the camera frame.

Foreground = |real frame - splat background| > THRESH (blurred). Per state, colour = per-pixel median of the real
frames where the pixel is foreground, alpha = how often it is foreground (only pixels in the bottom part of the image,
where the gripper is). States: "held" (fingers ~24 mm around the plug, the hover frames before the release) and
"closed" (empty fingers at ~0-4 mm, the frames after the lift: the released plug is far below, out of the way).
Runs in ~/tools/splat_env. Output: out/sprites/{held,closed}.png (RGBA) + preview.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "plug_twin")
import camera  # noqa: E402
import train_splat as ts  # noqa: E402

THRESH = 0.12
OUT = Path("plug_twin/out/sprites")
REGION_Y0 = 100  # the gripper is in the bottom of the image
GRIPPER_BOX = {"held": (95, 225, 115), "closed": (115, 205, 140)}  # x0, x1, y0 per state (rigid in the camera frame)


def frames_for(z, state):
    grip = z["grip"] * 1000
    release = int(np.argmax(grip > np.median(grip[:40]) + 3))
    if state == "held":
        return list(range(max(release - 60, 0), release - 2))
    zz = z["pose"][:, 2]
    low = release + int(np.argmin(zz[release:]))
    after = [f for f in range(low, len(zz)) if zz[f] > zz[low] + 0.04 and grip[f] < 6]
    return after


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    p = torch.load("plug_twin/out/splat/splat_pruned.pt")
    P = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(dev)) for k, v in p.items()})
    K = torch.tensor(camera.K, dtype=torch.float32, device=dev)
    T = camera.tcp_T_camera()
    previews = []
    for state in ("held", "closed"):
        colours, fgs = [], []
        for ep in ts.FIT:
            z = np.load(f"{ts.CACHE}/ep{ep}.npz")
            for f in frames_for(z, state):
                vm = torch.tensor(
                    np.linalg.inv(camera.base_T_tcp(z["pose"][f].astype(float)) @ T), dtype=torch.float32, device=dev
                )
                with torch.no_grad():
                    bg = ts.render(P, vm, K)[0].clamp(0, 1).cpu().numpy()
                real = z["wrist"][f].astype(np.float32) / 255
                fg = cv2.GaussianBlur(np.abs(real - bg).mean(axis=2), (5, 5), 0) > THRESH
                fg[:REGION_Y0] = False
                colours.append(real)
                fgs.append(fg)
        colours, fgs = np.stack(colours), np.stack(fgs)
        alpha = fgs.mean(axis=0)
        masked = np.where(fgs[..., None], colours, np.nan)
        colour = np.nan_to_num(np.nanmedian(masked, axis=0), nan=0.0)
        alpha = np.where(alpha > 0.5, 1.0, alpha / 0.5 * 0.5)  # solid where the gripper is most of the time
        alpha[alpha < 0.25] = 0.0
        box = np.zeros_like(alpha, dtype=bool)
        x0, x1, y0 = GRIPPER_BOX[state]
        box[y0:, x0:x1] = True
        alpha[~box] = 0.0  # the fingers (and the held plug) can only be in the bottom centre
        rgba = np.dstack([colour, alpha])
        cv2.imwrite(str(OUT / f"{state}.png"), cv2.cvtColor((rgba * 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA))
        print(
            state, len(colours), "frames, sprite covers", round(float((alpha > 0).mean() * 100), 1), "% of the image"
        )
        crop = (colour * alpha[..., None] * 255).astype(np.uint8)[110:, 80:240]
        previews.append(cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(str(OUT / "preview.png"), cv2.cvtColor(np.hstack(previews), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
