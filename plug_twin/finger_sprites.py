"""B8: finger photo sprites per gripper-width range, cut out of the real frames with the SAM 3 masks (sam3_masks.py).

The gripper is rigid in the camera frame except for the finger width. Per FIT frame the SAM 3 "metal jaw" mask is the
gripper (fingers + jaws); frames where SAM 3 missed it or took the whole sheet are skipped (VALID_AREA_PX, must touch
the bottom edge). Per width bin: colour = per-pixel median over the bin's frames where the pixel is masked, alpha = mask
frequency (solid above 0.5). The plug-in-gripper frames give the "held" sprite: gripper + the SAM 3 plug mask near the
bottom edge. Runs in the project env (no splat needed). Output: out/sprites/fingers_<lo>-<hi>mm.png + preview.
"""

import json

import cv2
import numpy as np

CACHE = "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels/cache"
FIT = [0, 2, 4, 6, 8, 10]

# narrow bins where the demos have many frames (a wide bin smears the moving black fingertips below the 45 % alpha
# cut-off -- they vanished from the 28-50 mm sprite); other widths shift the nearest sprite's fingers (render.py)
BINS_MM = [(-1, 1.5), (1.5, 4), (4, 7), (9, 13), (33, 39)]
HELD = "held"  # the plug in the gripper (hover frames before the release), background = the empty cell
VALID_AREA_PX = (300, 6000)
PLUG_Y0 = 110  # the held plug's mask: only below this row (not the hole / a plug seen far away)


def gripper_masks(ep):
    """(T, H, W) bool SAM 3 gripper masks of an episode, and (T,) whether each is valid."""
    g = np.load(f"plug_twin/out/sam3/ep{ep}.npz")["gripper"] > 0
    area = g.sum((1, 2))
    return g, (area > VALID_AREA_PX[0]) & (area < VALID_AREA_PX[1]) & g[:, -3:, :].any((1, 2))


def main():
    acc = {b: ([], []) for b in [*BINS_MM, HELD]}
    widths = {b: [] for b in [*BINS_MM, HELD]}
    for ep in FIT:
        z = np.load(f"{CACHE}/ep{ep}.npz")
        grip = z["grip"] * 1000
        release = int(np.argmax(grip > np.median(grip[:40]) + 3))
        gm, valid = gripper_masks(ep)
        plug = np.load(f"plug_twin/out/sam3/ep{ep}.npz")["plug"] > 0
        plug[:, :PLUG_Y0] = False
        for f in np.flatnonzero(valid):
            if f < release - 2:
                b, fg = HELD, gm[f] | plug[f]
            elif f < release:
                continue
            else:
                b, fg = next((b for b in BINS_MM if b[0] < grip[f] <= b[1]), None), gm[f]
            if b is None:
                continue
            acc[b][0].append(z["wrist"][f].astype(np.float32) / 255)
            widths[b].append(float(grip[f]))
            acc[b][1].append(fg)
    previews, info = [], {}
    for key, (colours, fgs) in acc.items():
        lo, hi = (None, None) if key == HELD else key
        if not colours:
            continue
        colours, fgs = np.stack(colours), np.stack(fgs)
        freq = fgs.mean(axis=0)
        colour = np.nan_to_num(np.nanmedian(np.where(fgs[..., None], colours, np.nan), axis=0))
        alpha = np.clip((freq - 0.45) / 0.2, 0, 1)  # 0 below 45 % of the frames, solid above 65 %
        # keep only what is connected to the bottom edge (the gripper enters the image there): no detached ghosts
        n, lab = cv2.connectedComponents((alpha > 0).astype(np.uint8))
        bottom = set(np.unique(lab[-2:, :])) - {0}
        alpha[~np.isin(lab, list(bottom))] = 0.0
        rgba = np.dstack([colour, alpha])
        name = "held" if key == HELD else f"fingers_{lo}-{hi}mm"
        cv2.imwrite(
            f"plug_twin/out/sprites/{name}.png", cv2.cvtColor((rgba * 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA)
        )
        info[name] = {
            "frames": len(colours),
            "width_mm": [24, 24] if key == HELD else [lo, hi],
            "mean_width_mm": float(np.mean(widths[key])),
            "coverage_pct": round(float((alpha > 0).mean() * 100), 2),
        }
        c = (colour * alpha[..., None] + 0.3 * (1 - alpha[..., None]))[110:, 80:240]
        previews.append(
            cv2.resize((c * 255).astype(np.uint8), (c.shape[1] * 2, c.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        )
    json.dump(info, open("plug_twin/out/sprites/fingers.json", "w"), indent=2)
    cv2.imwrite("plug_twin/out/sprites/fingers_preview.png", cv2.cvtColor(np.hstack(previews), cv2.COLOR_RGB2BGR))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
