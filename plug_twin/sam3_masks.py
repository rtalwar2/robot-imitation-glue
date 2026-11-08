"""SAM 3 (facebook/sam3, text prompts) masks of the wrist frames of the FIT episodes: "gripper" (prompt "metal jaw":
the fingers + the dark jaws) and "plug" (prompt "black rubber plug"). Saved per episode as out/sam3/ep<k>.npz
(uint8 masks, (T, 180, 320)), every frame. Runs in the project env (transformers 5.22 has Sam3), on the GPU."""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

CACHE = "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels/cache"
FIT = [0, 2, 4, 6, 8, 10]
PROMPTS = {"gripper": "metal jaw", "plug": "black rubber plug"}
OUT = Path("plug_twin/out/sam3")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = Sam3Model.from_pretrained("facebook/sam3", dtype=torch.float32).to("cuda").eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    for ep in (int(a) for a in sys.argv[1:]) if len(sys.argv) > 1 else FIT:
        frames = np.load(f"{CACHE}/ep{ep}.npz")["wrist"]
        masks = {k: np.zeros(frames.shape[:3], np.uint8) for k in PROMPTS}
        for t, img in enumerate(frames):
            im = Image.fromarray(img)
            for key, prompt in PROMPTS.items():
                inputs = proc(images=im, text=prompt, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out = model(**inputs)
                res = proc.post_process_instance_segmentation(out, threshold=0.3, mask_threshold=0.5,
                                                              target_sizes=[img.shape[:2]])[0]  # fmt: skip
                if len(res["masks"]):
                    masks[key][t] = res["masks"].cpu().numpy().any(axis=0)
        np.savez_compressed(OUT / f"ep{ep}.npz", **masks)
        print(ep, len(frames), "frames; gripper found in", int((masks["gripper"].sum((1, 2)) > 0).sum()),
              "plug in", int((masks["plug"].sum((1, 2)) > 0).sum()), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
