"""
Segment the plugs on the plastic plate in a wrist-camera frame and group them into types (classical CV, no learning).

    python -m robot_imitation_glue.ur5station.plugs.plug_segmentation --image outputs/plugs/plate_view/image.png

- Black plugs: dark pixels (HSV value < DARK_V_MAX) inside the plate ROI, cleaned up morphologically, one contour each.
- White plugs: they barely differ in colour from the aluminium behind the transparent plate, but are round, bright and
  uniform, so: Hough circles whose inside is bright (WHITE_L_RANGE) and uniform (std < WHITE_L_STD_MAX), each refined
  to a mask with GrabCut.
- Types: white is one type; the black plugs are clustered by (log area, ellipse axis ratio) into N_BLACK_TYPES
  (k-means; small oval / big round / big slotted on the 2026-10-28 plate). Type ids: 0 = white, then black types
  by increasing size. Sizes are in pixels, so this assumes the camera views the plate from the saved plate pose.

Writes <image stem>_segmented.png (overlay: mask outline, type id, plug number) and <image stem>_plugs.json.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# plate region in the 1280x720 frame from the saved plate pose (outputs/plugs/plate_view): x0, y0, x1, y1
PLATE_ROI = (300, 40, 960, 585)  # 2026-11-05 plate view (was (360, 0, 1030, 540) for the 2026-10-28 one)
DARK_V_MAX = 80
PLUG_V_MARGIN = 15  # trim_shadow: a plug's pixels are at most this much lighter than its interior's 90th percentile
MIN_PLUG_AREA_PX = 1500
SHADOW_OPEN_PX = 31  # opening that cuts off thin shadow tails and rail grooves (~20-25 px; plugs are >= ~65 px wide)
WHITE_RADIUS_PX = (28, 45)
WHITE_L_RANGE = (150, 215)
WHITE_L_STD_MAX = 10
N_BLACK_TYPES = 3
TYPE_COLORS = [(255, 255, 0), (0, 200, 0), (0, 0, 255), (255, 0, 255), (0, 165, 255), (255, 128, 0)]


def roi_mask(shape, roi=PLATE_ROI):
    mask = np.zeros(shape[:2], np.uint8)
    x0, y0, x1, y1 = roi
    mask[y0:y1, x0:x1] = 255
    return mask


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


def trim_shadow(mask, value):
    """Drop the lighter dark pixels around a black plug (its shadow on the plate): keep pixels no lighter than the
    plug's own interior (90th percentile of HSV value) + PLUG_V_MARGIN, then the largest piece with its hole filled.
    None if nothing plug-sized is left."""
    inner = cv2.erode(mask, np.ones((15, 15), np.uint8)) > 0
    if inner.sum() < 50:
        return mask
    threshold = min(DARK_V_MAX, float(np.percentile(value[inner], 90)) + PLUG_V_MARGIN)
    trimmed = ((mask > 0) & (value < threshold)).astype(np.uint8) * 255
    trimmed = cv2.morphologyEx(trimmed, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(trimmed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_PLUG_AREA_PX:
        return None
    trimmed = np.zeros_like(mask)
    cv2.drawContours(trimmed, [largest], -1, 255, -1)  # filled: the plug's own hole / slot is lighter
    return trimmed


def segment_black(image_bgr, roi=PLATE_ROI):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    dark = ((hsv[..., 2] < DARK_V_MAX).astype(np.uint8) * 255) & roi_mask(image_bgr.shape, roi)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    plugs = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < MIN_PLUG_AREA_PX:
            continue
        mask = (labels == k).astype(np.uint8) * 255
        # fill the plug's own hole / slot so the mask is the whole plug
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(mask, contours, -1, 255, -1)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SHADOW_OPEN_PX,) * 2)
        )
        # the opening removes thin dark things entirely (rail grooves, edges) and can split off a tail: keep the
        # largest remaining piece if it is still plug-sized
        n_pieces, pieces, piece_stats, _ = cv2.connectedComponentsWithStats(mask)
        if n_pieces < 2:
            continue
        largest = 1 + int(np.argmax(piece_stats[1:, cv2.CC_STAT_AREA]))
        if piece_stats[largest, cv2.CC_STAT_AREA] < MIN_PLUG_AREA_PX:
            continue
        mask = (pieces == largest).astype(np.uint8) * 255
        mask = trim_shadow(mask, hsv[..., 2])
        if mask is None:
            continue
        plugs.append({"color": "black", "mask": mask, **describe(mask)})
    return plugs


def segment_white(image_bgr, roi=PLATE_ROI, exclude=None):
    gray = cv2.medianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), 7)
    lightness = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[..., 0]
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=60, param1=80, param2=30,
        minRadius=WHITE_RADIUS_PX[0], maxRadius=WHITE_RADIUS_PX[1],
    )  # fmt: skip
    inside_roi = roi_mask(image_bgr.shape, roi)
    plugs = []
    for x, y, r in circles[0] if circles is not None else []:
        x, y, r = int(round(x)), int(round(y)), int(round(r))
        if not inside_roi[min(y, inside_roi.shape[0] - 1), min(x, inside_roi.shape[1] - 1)]:
            continue
        if exclude is not None and exclude[min(y, exclude.shape[0] - 1), min(x, exclude.shape[1] - 1)]:
            continue  # a black plug
        core = np.zeros(gray.shape, np.uint8)
        cv2.circle(core, (x, y), int(r * 0.7), 255, -1)
        values = lightness[core > 0]
        if not (WHITE_L_RANGE[0] <= values.mean() <= WHITE_L_RANGE[1] and values.std() < WHITE_L_STD_MAX):
            continue
        plugs.append({"color": "white", "mask": grabcut_circle(image_bgr, x, y, r), **{"hough": [x, y, r]}})
    for plug in plugs:
        plug.update(describe(plug["mask"]))
    return plugs


def grabcut_circle(image_bgr, x, y, r):
    """Refine a detected circle to the plug's outline: sure plug inside 0.5 r, sure background outside 1.4 r."""
    h, w = image_bgr.shape[:2]
    pad = int(r * 1.6)
    x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + pad, w), min(y + pad, h)
    crop = image_bgr[y0:y1, x0:x1]
    gc = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)
    center = (x - x0, y - y0)
    cv2.circle(gc, center, int(r * 1.4), cv2.GC_PR_BGD, -1)
    cv2.circle(gc, center, int(r * 1.05), cv2.GC_PR_FGD, -1)
    cv2.circle(gc, center, int(r * 0.5), cv2.GC_FGD, -1)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(crop, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    plug = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
    plug = cv2.morphologyEx(plug, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SHADOW_OPEN_PX,) * 2))
    # keep the component under the centre
    n, labels = cv2.connectedComponents(plug)
    if n > 1 and labels[center[1], center[0]] > 0:
        plug = (labels == labels[center[1], center[0]]).astype(np.uint8) * 255
    mask = np.zeros((h, w), np.uint8)
    mask[y0:y1, x0:x1] = plug
    return mask


def cluster_black_types(plugs, n_types=N_BLACK_TYPES, seed=0):
    """Type index per black plug (0 = smallest mean area), k-means on standardised (log area, axis ratio)."""
    if len(plugs) < n_types:
        return list(range(len(plugs)))
    features = np.array([[np.log(p["area_px"]), p["axis_ratio"]] for p in plugs], np.float32)
    scaled = (features - features.mean(0)) / (features.std(0) + 1e-9)
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    _, labels, _ = cv2.kmeans(scaled, n_types, None, criteria, 20, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    order = np.argsort([features[labels == k, 0].mean() for k in range(n_types)])
    rank = {int(k): i for i, k in enumerate(order)}
    return [rank[int(label)] for label in labels]


def segment_plugs(image_bgr, roi=PLATE_ROI):
    """All plugs with a `type_id` (0 = white, 1.. = black types by size), numbered left to right, top to bottom."""
    black = segment_black(image_bgr, roi)
    black_union = np.zeros(image_bgr.shape[:2], np.uint8)
    for plug in black:
        black_union |= plug["mask"]
    white = segment_white(image_bgr, roi, exclude=black_union)
    for plug in white:
        plug["type_id"] = 0
    for plug, type_index in zip(black, cluster_black_types(black)):
        plug["type_id"] = 1 + type_index
    plugs = sorted(white + black, key=lambda p: (round(p["center_px"][1] / 80), p["center_px"][0]))
    for number, plug in enumerate(plugs):
        plug["number"] = number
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
