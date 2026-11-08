"""B-only signal: where the released plug rests relative to the hole, measured from below (scene camera).

Per episode: the hole circle (centre, radius in px; seat_labels hole_geom.json) and, on the frames between the release
and the first push (plug resting, no contact), the centroid of the dark region (the plug seen through the hole) inside
1.6 hole radii. offset = (centroid - hole centre) / R * 10 mm (hole radius 10 mm), in IMAGE axes (u right, v down).
Also returned for every frame (the persistent shift after each push = partial insertion seen from below).
"""

import json
import sys

import numpy as np

CACHE = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels"
)
OUT = "plug_twin/out/scene_offset.json"
DARK = 60  # grey level: the plug / hole interior is dark, the lit sheet bright


def dark_centroid(frame, cx, cy, radius):
    grey = frame.astype(np.float32).mean(axis=2)
    h, w = grey.shape
    yy, xx = np.mgrid[0:h, 0:w]
    window = (xx - cx) ** 2 + (yy - cy) ** 2 <= (1.6 * radius) ** 2
    mask = window & (grey < DARK)
    if mask.sum() < 20:
        return np.array([np.nan, np.nan]), 0.0
    return np.array([xx[mask].mean() - cx, yy[mask].mean() - cy]) / radius * 10.0, mask.sum() / (np.pi * radius**2)


def main():
    geo = json.load(open(f"{CACHE}/hole_geom.json"))
    result = {}
    for ep in range(12):
        z = np.load(f"{CACHE}/cache/ep{ep}.npz")
        g = geo[str(ep)]
        fz, grip = z["wrench"][:, 2], z["grip"] * 1000
        hold = np.median(grip[:40])
        release = int(np.argmax(grip > hold + 3))
        first_push = release + int(np.argmax(fz[release:] > 5.0))
        offsets = np.array([dark_centroid(f, g["cx"], g["cy"], g["R"])[0] for f in z["scene"]])
        rest = offsets[release + 5 : max(first_push - 1, release + 6)]
        result[ep] = {"release": release, "first_push": first_push,
                      "rest_offset_mm_img": np.nanmedian(rest, axis=0).round(2).tolist(),
                      "per_frame_offset_mm_img": np.round(offsets, 2).tolist()}  # fmt: skip
        print(
            ep, "release", release, "first push", first_push, "rest offset (img, mm)", result[ep]["rest_offset_mm_img"]
        )
    json.dump(result, open(OUT, "w"))


if __name__ == "__main__":
    main()
