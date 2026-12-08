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
MASK_THRESHOLD = 0.5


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


def segment_plugs(image_bgr):
    """Same output as plug_segmentation.segment_plugs, plus a `score` per plug."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    tray, wood = classical.tray_mask(hsv)
    surface = (tray > 0) & (wood > 0)
    if surface.sum() < 1000:
        return []
    tray_v = np.median(hsv[..., 2][surface])
    plugs = []
    for mask, score in masks(image_bgr):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        filled = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, (255,), -1)
        plug = classical.describe(filled)
        cx, cy = (int(v) for v in plug["center_px"])
        if not tray[cy, cx] or not classical.MIN_PLUG_AREA_PX <= plug["area_px"] <= classical.MAX_PLUG_AREA_PX:
            continue
        if plug["axis_ratio"] > classical.MAX_AXIS_RATIO:
            continue
        color = "white" if np.median(hsv[..., 2][filled > 0]) > tray_v else "black"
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
