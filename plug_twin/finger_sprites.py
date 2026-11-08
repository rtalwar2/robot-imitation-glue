"""B8: finger photo sprites per gripper-width range, cut out of the real frames against the per-state splats.

The gripper is rigid in the camera frame except for the finger width. With the state splats (state_splats.py) as the
background of every phase -- empty cell before the release, plug on the hole until the seat, seated after -- the
foreground (|real - background| > THRESH) of the FIT episodes' frames is the gripper at that frame's width. Per width
bin: colour = per-pixel median over the bin's frames where the pixel is foreground, alpha = foreground frequency
(solid above 0.5), restricted to the bottom-centre gripper box. The plug-in-gripper frames keep their own "held"
sprite (sprites/held.png). Runs in ~/tools/splat_env. Output: out/sprites/fingers_<lo>-<hi>mm.png + preview.
"""

import json
import sys

import cv2
import numpy as np

sys.path.insert(0, "plug_twin")
sys.path.insert(0, "plug_twin/twin_b")
import camera  # noqa: E402
import render  # noqa: E402
import train_splat as ts  # noqa: E402

BINS_MM = [(-1, 2), (2, 10), (10, 20), (28, 50)]  # closed, nearly closed, half open, open
HELD = "held"  # the plug in the gripper (hover frames before the release), background = the empty cell
THRESH = 0.10
BOX = (90, 230, 110)  # x0, x1, y0


def main():
    labels = json.load(open("outputs/plugs/seat_labels/seat_labels.json"))
    camera.tcp_T_camera()
    acc = {b: ([], []) for b in [*BINS_MM, HELD]}
    for ep in ts.FIT:
        z = np.load(f"{ts.CACHE}/ep{ep}.npz")
        grip = z["grip"] * 1000
        release = int(np.argmax(grip > np.median(grip[:40]) + 3))
        seat = labels[str(ep)]["seated_frame"]
        for f in range(max(release - 60, 0), len(grip), 2):
            if f < release - 2:
                b, state = HELD, "empty"
            elif f < release:
                continue
            else:
                b = next((b for b in BINS_MM if b[0] < grip[f] <= b[1]), None)
                state = 2 if f >= seat else 0  # renderer states: "empty", 0 on the hole, 1 partly in, 2 seated
            if b is None:
                continue
            bg = render._render_layers(z["pose"][f], None, state)
            real = z["wrist"][f].astype(np.float32) / 255
            fg = cv2.GaussianBlur(np.abs(real - bg).mean(axis=2), (5, 5), 0) > THRESH
            box = np.zeros_like(fg)
            box[BOX[2] :, BOX[0] : BOX[1]] = True
            acc[b][0].append(real)
            acc[b][1].append(fg & box)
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
