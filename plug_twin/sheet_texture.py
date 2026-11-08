"""B3: a photo texture of the sheet around the hole, from the wrist frames of the FIT episodes.

The sheet near the hole is treated as the plane through the registered hole centre with the tag normal. A plane maps
to the image by a homography, so every frame before the plug release is warped into a hole-centred texture
(TEX_MM x TEX_MM_V at RES_MM per pixel; axes: a = base x projected into the plane, b = n x a); the plug and fingers in
the bottom centre of the image are masked out. The per-pixel median over all frames suppresses the lamp's moving
specular highlights (an approximation of the diffuse appearance). Away from the hole the real panel is curved, so
far texture regions blur: the coverage map says where the texture is trustworthy.

Outputs (out/): sheet_texture.png, sheet_coverage.png, sheet_texture.json (frame definition).
"""

import json
import sys

import cv2
import numpy as np

sys.path.insert(0, "plug_twin")
import camera  # noqa: E402

CACHE = "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels/cache"
FIT = [0, 2, 4, 6, 8, 10]
RES_MM = 0.25
TEX_MM, TEX_MM_V = 120.0, 80.0  # texture extent along a / b
STRIDE = 3  # every 3rd frame
OCCLUDER = (60, 260, 110, 180)  # x0, x1, y0, y1 of the plug + fingers in the 320x180 wrist image


def plane_frame(centre, normal):
    n = normal / np.linalg.norm(normal)
    a = np.array([1.0, 0, 0]) - n[0] * n
    a /= np.linalg.norm(a)
    return centre, a, np.cross(n, a), n


def texture_to_image_homography(robot_pose, centre, a, b, width_px, height_px):
    """H mapping texture pixel (col, row, 1) -> image pixel (u, v, 1)."""
    cam_T_base = np.linalg.inv(camera.base_T_tcp(robot_pose) @ camera.tcp_T_camera())
    R, t = cam_T_base[:3, :3], cam_T_base[:3, 3]
    s = RES_MM / 1000.0
    # plane point = centre + (col - W/2) * s * a + (row - H/2) * s * b
    A = np.column_stack([R @ (s * a), R @ (s * b), R @ (centre - width_px / 2 * s * a - height_px / 2 * s * b) + t])
    return camera.K @ A


def main():
    reg = json.load(open("plug_twin/out/hole_register.json"))
    w, h = int(TEX_MM / RES_MM), int(TEX_MM_V / RES_MM)
    samples, n_frames = [], 0
    image_mask = np.full((camera.HEIGHT, camera.WIDTH), 255, np.uint8)
    x0, x1, y0, y1 = OCCLUDER
    image_mask[y0:y1, x0:x1] = 0
    for ep in FIT:
        z = np.load(f"{CACHE}/ep{ep}.npz")
        r = reg[str(ep)]
        centre, a, b, _ = plane_frame(np.array(r["corrected_centre"]), np.array(r["normal"]))
        grip = z["grip"] * 1000
        release = int(np.argmax(grip > np.median(grip[:40]) + 3))
        for f in range(0, release, STRIDE):
            H = texture_to_image_homography(z["pose"][f].astype(float), centre, a, b, w, h)
            # image -> texture: warp with the inverse homography
            warped = cv2.warpPerspective(z["wrist"][f], np.linalg.inv(H), (w, h), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)  # fmt: skip
            valid = cv2.warpPerspective(image_mask, np.linalg.inv(H), (w, h), flags=cv2.INTER_NEAREST) > 0
            sample = warped.astype(np.float32)
            sample[~valid] = np.nan
            samples.append(sample.astype(np.float16))
            n_frames += 1
    stack = np.stack(samples).astype(np.float32)
    texture = np.nanmedian(stack, axis=0)
    coverage = np.isfinite(stack[..., 0]).sum(axis=0)
    texture = np.nan_to_num(texture, nan=0.0).clip(0, 255).astype(np.uint8)
    cv2.imwrite("plug_twin/out/sheet_texture.png", cv2.cvtColor(texture, cv2.COLOR_RGB2BGR))
    cv2.imwrite("plug_twin/out/sheet_coverage.png", (255 * coverage / max(coverage.max(), 1)).astype(np.uint8))
    json.dump({"res_mm": RES_MM, "extent_mm": [TEX_MM, TEX_MM_V], "axes": "a = base x projected into the sheet "
               "plane, b = n x a, origin = registered hole centre at the texture centre", "frames": n_frames,
               "episodes": FIT}, open("plug_twin/out/sheet_texture.json", "w"), indent=2)  # fmt: skip
    print(f"texture {w}x{h} px from {n_frames} frames, coverage median {np.median(coverage):.0f} frames/px")


if __name__ == "__main__":
    main()
