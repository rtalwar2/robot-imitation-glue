"""B4b: the closed (empty) fingers, derived from the clean "held" sprite: the two finger regions (placed by hand on
out/sprites/held_grid.png: inner faces ~45 px apart for the 24 mm grip, ~1.9 px/mm) without the black plug pixels,
each shifted ~22 px (12 mm) towards the centre. Runs in ~/tools/splat_env (only numpy / cv2)."""

import json

import cv2
import numpy as np

FINGERS = {"left": ((120, 140, 152), +22), "right": ((180, 206, 152), -22)}  # (x0, x1, y0), closing shift (px)


def main():
    held = cv2.cvtColor(cv2.imread("plug_twin/out/sprites/held.png", cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    held = held.astype(np.float32) / 255
    h, w = held.shape[:2]
    out = np.zeros_like(held)
    for (x0, x1, y0), shift in FINGERS.values():
        region = np.zeros((h, w), bool)
        region[y0:, x0:x1] = True
        finger = region & (held[..., 3] > 0) & (held[..., :3].mean(axis=2) > 0.2)  # not the black plug
        ys, xs = np.nonzero(finger)
        out[ys, np.clip(xs + shift, 0, w - 1)] = held[ys, xs]
    cv2.imwrite("plug_twin/out/sprites/closed.png", cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA))
    json.dump({"px_per_mm_at_fingers": 45 / 24, "held_width_mm": 24, "fingers": FINGERS},
              open("plug_twin/out/sprites/sprites.json", "w"), indent=2)  # fmt: skip


if __name__ == "__main__":
    main()
