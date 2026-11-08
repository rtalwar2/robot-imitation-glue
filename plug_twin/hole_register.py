"""B2: per-episode hole registration from the first wrist frame (the gripper ~20 cm above the sheet).

The tag estimate (`hole`) projects a few mm off the real hole. Here: find the hole circle near that projection
(Hough on the grey image, radius from the projected 10 mm rim), then intersect the camera ray through the detected
centre with the sheet plane (tag position + normal) -> the corrected hole centre in the base frame.
Uses only inputs available for any recording: robot_pose, the first wrist frame, the tag estimate.
"""

import json
import sys

import cv2
import numpy as np

sys.path.insert(0, "plug_twin")
import camera  # noqa: E402

CACHE = "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels/cache"
OUT = "plug_twin/out/hole_register.json"


def rim_points(centre, normal, radius=0.010, n=40):
    a = np.cross(normal, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    return np.array([centre + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.linspace(0, 2 * np.pi, n)])


def detect(image, guess_uv, radius_px):
    grey = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    circles = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, dp=1, minDist=5, param1=80, param2=12,
                               minRadius=int(radius_px * 0.6), maxRadius=int(radius_px * 1.6))  # fmt: skip
    if circles is None:
        return None
    circles = circles[0]
    d = np.linalg.norm(circles[:, :2] - guess_uv, axis=1)
    best = np.argmin(d + 0.5 * np.abs(circles[:, 2] - radius_px))
    return circles[best] if d[best] < 3 * radius_px else None


def bright_opening(image, guess_uv, radius_px):
    """Centre of the see-through hole: the bright connected region (Otsu threshold in a window around the guess)
    nearest the guess, area within a factor 3 of the expected disk. More precise than circle edges (the collar's
    rings also give circles)."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h = int(3 * radius_px)
    x0, y0 = int(max(guess_uv[0] - h, 0)), int(max(guess_uv[1] - h, 0))
    win = grey[y0 : int(guess_uv[1] + h), x0 : int(guess_uv[0] + h)]
    _, mask = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    expected = np.pi * radius_px**2
    best, best_d = None, np.inf
    for i in range(1, n):
        if not expected / 3 < stats[i, cv2.CC_STAT_AREA] < expected * 3:
            continue
        c = centroids[i] + (x0, y0)
        d = np.linalg.norm(c - guess_uv)
        if d < best_d:
            best, best_d = c, d
    return best if best_d < 2.5 * radius_px else None


def ray_plane(uv, robot_pose, point, normal):
    T = camera.base_T_tcp(robot_pose) @ camera.tcp_T_camera()
    ray_cam = np.linalg.inv(camera.K) @ np.array([uv[0], uv[1], 1.0])
    ray = T[:3, :3] @ ray_cam
    origin = T[:3, 3]
    s = np.dot(point - origin, normal) / np.dot(ray, normal)
    return origin + s * ray


def main():
    result = {}
    for ep in range(12):
        z = np.load(f"{CACHE}/ep{ep}.npz")
        hole, pose, img = z["hole"][0].astype(float), z["pose"][0].astype(float), z["wrist"][0]
        c, n = hole[:3], hole[3:] / np.linalg.norm(hole[3:])
        uv_rim = camera.project(rim_points(c, n), pose)
        guess, radius_px = np.nanmean(uv_rim, axis=0), np.nanmean(
            np.linalg.norm(uv_rim - np.nanmean(uv_rim, 0), axis=1)
        )
        found = detect(img, guess, radius_px)
        opening = bright_opening(img, found[:2] if found is not None else guess, radius_px)
        if opening is None and found is None:
            print(ep, "no hole found")
            continue
        centre_uv = opening if opening is not None else found[:2]
        corrected = ray_plane(centre_uv, pose, c, n)
        result[ep] = {"tag_centre": c.tolist(), "normal": n.tolist(), "corrected_centre": corrected.tolist(),
                      "shift_mm": ((corrected - c) * 1000).round(2).tolist(), "circle_px": [float(centre_uv[0]), float(centre_uv[1]), float(radius_px)],
                      "method": "bright opening" if opening is not None else "hough",
                      "expected_radius_px": round(float(radius_px), 1)}  # fmt: skip
        print(
            ep,
            "shift (mm)",
            result[ep]["shift_mm"],
            "circle r",
            round(float(found[2]), 1),
            "expected",
            round(float(radius_px), 1),
        )
    json.dump(result, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
