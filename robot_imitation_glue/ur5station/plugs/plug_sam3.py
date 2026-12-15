"""
Plug masks from SAM 3 with a text prompt; the tray, colour and size checks are those of plug_segmentation.

    python -m robot_imitation_glue.ur5station.plugs.plug_sam3 --image outputs/plugs/plate_view/image.png
"""

import argparse
import functools
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the venue may have no internet; weights are in the HF cache

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from robot_imitation_glue.ur5station.plugs import plug_segmentation as classical

MODEL_ID = "facebook/sam3"
PROMPT = "grommet"  # "black rubber plug" missed plugs under warm light and never found the white one
SCORE_THRESHOLD = 0.4
# a single plug on the tray in dim light: "grommet" 0.24-0.43, this 0.74-0.79 (2026-12-12 demo); its masks are added
# (black plugs only; duplicates of a plug are dropped in segment_plugs)
DARK_PROMPT = "black rubber grommet"
# a lone white plug: "grommet" 0.32-0.36 (< SCORE_THRESHOLD), this 0.93-0.95; on 38 tray views from recorded runs it
# added only real white plugs (2, both missed before) and nothing else, 2026-12-15
WHITE_PROMPT = "white grommet"
TRAY_PROMPT = "tray"  # "wooden tray" sometimes takes in the whole table
MASK_THRESHOLD = 0.5
# white: the plug's darkest quarter is this much brighter than the wood around it (glare on a black plug only lights
# part of it); light test: black <= 1.03, white >= 1.87
WHITE_CONTRAST = 1.4


@functools.cache
def model():
    processor = Sam3Processor.from_pretrained(MODEL_ID)
    sam = Sam3Model.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to("cuda").eval()
    return processor, sam


def masks(image_bgr, prompt=PROMPT, threshold=SCORE_THRESHOLD):
    """(uint8 mask, score) per instance SAM 3 finds for `prompt`."""
    processor, sam = model()
    rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    inputs = processor(images=rgb, text=prompt, return_tensors="pt").to(sam.device)
    inputs = {k: v.to(sam.dtype) if v.is_floating_point() else v for k, v in inputs.items()}
    with torch.inference_mode():
        out = sam(**inputs)
    result = processor.post_process_instance_segmentation(
        out, threshold=threshold, mask_threshold=MASK_THRESHOLD, target_sizes=[image_bgr.shape[:2]]
    )[0]
    found = result["masks"].cpu().numpy().astype(np.uint8) * 255
    return list(zip(found, result["scores"].float().cpu().numpy().tolist()))


def tray_mask(image_bgr):
    """Convex hull of SAM 3's best tray mask, shrunk from the rim like the classical one; None if no tray is seen.
    Unlike the wood-hue mask it survives glare and a hand over the tray."""
    found = masks(image_bgr, prompt=TRAY_PROMPT)
    if not found:
        return None
    contours, _ = cv2.findContours(max(found, key=lambda m: m[1])[0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tray = np.zeros(image_bgr.shape[:2], np.uint8)
    cv2.drawContours(tray, [cv2.convexHull(max(contours, key=cv2.contourArea))], -1, (255,), -1)
    return cv2.erode(tray, classical.ellipse(classical.TRAY_ERODE_PX))


def segment_plugs(image_bgr):
    """Same output as plug_segmentation.segment_plugs, plus a `score` per plug."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    tray = tray_mask(image_bgr)
    if tray is None:
        tray, _ = classical.tray_mask(hsv)
    if (tray > 0).sum() < 1000:
        return []
    v = hsv[..., 2]
    plugs = []
    found = masks(image_bgr) + masks(image_bgr, prompt=DARK_PROMPT) + masks(image_bgr, prompt=WHITE_PROMPT)
    for mask, score in sorted(found, key=lambda m: -m[1]):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        filled = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, (255,), -1)
        plug = classical.describe(filled)
        cx, cy = (int(c) for c in plug["center_px"])
        if any(p["mask"][cy, cx] for p in plugs):  # SAM 3 sometimes returns one plug twice
            continue
        if not tray[cy, cx] or not classical.MIN_PLUG_AREA_PX <= plug["area_px"] <= classical.MAX_PLUG_AREA_PX:
            continue
        if plug["axis_ratio"] > classical.MAX_AXIS_RATIO:
            continue
        ring = (cv2.dilate(filled, classical.ellipse(31)) > 0) & ~(cv2.dilate(filled, classical.ellipse(7)) > 0)
        white = np.percentile(v[filled > 0], 25) > WHITE_CONTRAST * np.median(v[ring])
        color = "white" if white else "black"
        plugs.append({"color": color, "mask": filled, "score": score, **plug})
    return classical.number(plugs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", nargs="+", default=["outputs/plugs/plate_view/image.png"])
    args = parser.parse_args()
    for path in map(Path, args.image):
        image_bgr = cv2.imread(str(path))
        plugs = segment_plugs(image_bgr)
        cv2.imwrite(str(path.with_name(f"{path.stem}_sam3.png")), classical.draw(image_bgr, plugs))
        found = ", ".join(f"{p["color"]} ({p["center_px"][0]:.0f},{p["center_px"][1]:.0f}) {p["score"]:.2f}" for p in plugs)
        print(f"{path.name}: {found}")


if __name__ == "__main__":
    main()
