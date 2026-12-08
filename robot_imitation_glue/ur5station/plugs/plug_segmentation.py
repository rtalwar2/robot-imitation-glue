"""
Segment the plugs on the wooden tray in a wrist-camera frame and group them into types (classical CV, no learning).

    python -m robot_imitation_glue.ur5station.plugs.plug_segmentation --image outputs/plugs/plate_view/image.png

Lighting-relative: the tray is the largest wood-hued region (hue is stable, brightness and saturation are not). Inside
it, black plugs are clearly darker than the tray's median (seeded darker still, so wood grain does not attach), white plugs clearly brighter and less saturated. Only
round, solid, plug-sized blobs count. Type ids: 0 = white, then black types by increasing size.

Writes <image stem>_segmented.png and <image stem>_plugs.json.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

WOOD_HUE = (3, 28)
WOOD_MIN_S = 60
TRAY_CLOSE_PX = 15  # larger bridges the rail to the wooden board next to the tray
TRAY_ERODE_PX = 15
BORDER_PX = 20  # plugs cut by the image border are not used
BLACK_SEED_V_FRACTION = 0.45  # black: seeded below this fraction of the tray median V (dark wood grain: ~0.55)
BLACK_V_FRACTION = 0.65  # ... and grown below this one, at most BLACK_GROW_PX from a seed (the plug's lit rim)
BLACK_GROW_PX = 5
WHITE_V_FRACTION = 1.3  # white: V above this fraction of the tray median ...
WHITE_S_FRACTION = 0.75  # ... and S below this fraction of it
MIN_PLUG_AREA_PX = 800
MAX_PLUG_AREA_PX = 12000
MAX_AXIS_RATIO = 1.6
MIN_SOLIDITY = 0.85
N_BLACK_TYPES = 3
TYPE_COLORS = [(255, 255, 0), (0, 200, 0), (0, 0, 255), (255, 0, 255), (0, 165, 255), (255, 128, 0)]


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def tray_mask(hsv):
    """The tray, plugs on it included (filled), shrunk away from its rim."""
    h, s = hsv[..., 0], hsv[..., 1]
    wood = (((h >= WOOD_HUE[0]) & (h <= WOOD_HUE[1]) & (s >= WOOD_MIN_S)) * 255).astype(np.uint8)
    wood = cv2.morphologyEx(wood, cv2.MORPH_OPEN, ellipse(5))
    wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, ellipse(TRAY_CLOSE_PX))
    contours, _ = cv2.findContours(wood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    if contours:
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, (255,), -1)
    mask = cv2.erode(mask, ellipse(TRAY_ERODE_PX))
    mask[:BORDER_PX], mask[-BORDER_PX:], mask[:, :BORDER_PX], mask[:, -BORDER_PX:] = 0, 0, 0, 0
    return mask, wood


def describe(mask):
    """Area, centre, ellipse axes and axis ratio of a binary plug mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    (cx, cy), (w, h), angle = cv2.fitEllipse(contour)
    return {
        "center_px": [float(cx), float(cy)],
        "area_px": float(cv2.contourArea(contour)),
        "axes_px": [float(max(w, h)), float(min(w, h))],
        "axis_ratio": float(max(w, h) / min(w, h)),
        "ellipse_angle_deg": float(angle),
        "contour": contour,
    }


def blobs(mask, color):
    """One filled, plug-sized blob per connected component of `mask`."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse(5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(15))  # a plug's lit top can split it into a ring
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    plugs = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not MIN_PLUG_AREA_PX <= area <= MAX_PLUG_AREA_PX or len(contour) < 5:
            continue
        if area / cv2.contourArea(cv2.convexHull(contour)) < MIN_SOLIDITY:
            continue
        filled = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(filled, [contour], -1, (255,), -1)
        plug = {"color": color, "mask": filled, **describe(filled)}
        if plug["axis_ratio"] <= MAX_AXIS_RATIO:
            plugs.append(plug)
    return plugs


def cluster_black_types(plugs, n_types=N_BLACK_TYPES, seed=0):
    """Type index per black plug (0 = smallest mean area), k-means on standardised (log area, axis ratio)."""
    if len(plugs) < n_types:
        return list(range(len(plugs)))
    features = np.array([[np.log(p["area_px"]), p["axis_ratio"]] for p in plugs], np.float32)
    scaled = (features - features.mean(0)) / (features.std(0) + 1e-9)
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    _, labels, _ = cv2.kmeans(scaled, n_types, np.zeros((len(plugs), 1), np.int32), criteria, 20, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    order = np.argsort([features[labels == k, 0].mean() for k in range(n_types)])
    rank = {int(k): i for i, k in enumerate(order)}
    return [rank[int(label)] for label in labels]


def segment_plugs(image_bgr):
    """All plugs with a `type_id` (0 = white, 1.. = black types by size), numbered left to right, top to bottom."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    tray, wood = tray_mask(hsv)
    surface = (tray > 0) & (wood > 0)
    if surface.sum() < 1000:
        return []
    tray_v, tray_s = np.median(hsv[..., 2][surface]), np.median(hsv[..., 1][surface])
    v, s = hsv[..., 2].astype(np.float32), hsv[..., 1].astype(np.float32)
    seed = ((v < BLACK_SEED_V_FRACTION * tray_v) * 255).astype(np.uint8)
    dark = ((v < BLACK_V_FRACTION * tray_v) * 255).astype(np.uint8) & cv2.dilate(seed, ellipse(BLACK_GROW_PX)) & tray
    bright = (((v > WHITE_V_FRACTION * tray_v) & (s < WHITE_S_FRACTION * tray_s)) * 255).astype(np.uint8) & tray
    return number(blobs(dark, "black") + blobs(bright, "white"))


def number(plugs):
    """Give plugs a `type_id` and a `number` (left to right, top to bottom)."""
    black = [p for p in plugs if p["color"] == "black"]
    for plug in plugs:
        plug["type_id"] = 0
    for plug, type_index in zip(black, cluster_black_types(black)):
        plug["type_id"] = 1 + type_index
    plugs = sorted(plugs, key=lambda p: (round(p["center_px"][1] / 80), p["center_px"][0]))
    for index, plug in enumerate(plugs):
        plug["number"] = index
    return plugs


def draw(image_bgr, plugs):
    vis = image_bgr.copy()
    overlay = vis.copy()
    for plug in plugs:
        color = TYPE_COLORS[plug["type_id"] % len(TYPE_COLORS)]
        overlay[plug["mask"] > 0] = color
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for plug in plugs:
        color = TYPE_COLORS[plug["type_id"] % len(TYPE_COLORS)]
        cv2.drawContours(vis, [plug["contour"]], -1, color, 2)
        cx, cy = (int(v) for v in plug["center_px"])
        label = f"T{plug['type_id']}"
        cv2.putText(vis, label, (cx - 18, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(vis, label, (cx - 18, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    legend = ", ".join(f"T{t}: {sum(p['type_id'] == t for p in plugs)}" for t in sorted({p["type_id"] for p in plugs}))
    cv2.putText(vis, f"{len(plugs)} plugs | {legend}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
    cv2.putText(vis, f"{len(plugs)} plugs | {legend}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return vis


def to_json(plugs):
    keys = ("number", "type_id", "color", "center_px", "area_px", "axes_px", "axis_ratio", "ellipse_angle_deg")
    return [{k: plug[k] for k in keys} for plug in plugs]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default="outputs/plugs/plate_view/image.png")
    args = parser.parse_args()
    image_path = Path(args.image)
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise SystemExit(f"cannot read {image_path}")
    plugs = segment_plugs(image_bgr)
    out_image = image_path.with_name(f"{image_path.stem}_segmented.png")
    cv2.imwrite(str(out_image), draw(image_bgr, plugs))
    with open(image_path.with_name(f"{image_path.stem}_plugs.json"), "w") as f:
        json.dump(to_json(plugs), f, indent=2)
    for plug in to_json(plugs):
        print(
            f"plug {plug['number']:2d}: type T{plug['type_id']} {plug['color']:5s} at "
            f"({plug['center_px'][0]:.0f}, {plug['center_px'][1]:.0f}) px, area {plug['area_px']:.0f}, "
            f"axis ratio {plug['axis_ratio']:.2f}"
        )
    print(f"wrote {out_image}")


if __name__ == "__main__":
    main()
