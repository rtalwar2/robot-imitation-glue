"""B5: the hole's 3D centre by triangulation (the ArUco height is off by up to ~2 cm; the splat's depth is unreliable).

The sheet is static, so one point explains every observation of the see-through opening: in each FIT episode, track
the bright opening (hole_register.bright_opening, seeded from the previous frame) during the descent until the plug
starts to cover it; every detection gives a camera ray; least-squares intersection of all rays, with the worst 10 %
dropped twice. Reports the per-ray miss distance and the point's uncertainty from a bootstrap over episodes.
"""

import json
import sys

import numpy as np

sys.path.insert(0, "plug_twin")
import camera  # noqa: E402
import hole_register as hr  # noqa: E402

FIT = [0, 2, 4, 6, 8, 10]


def closest_point(origins, dirs):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in zip(origins, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


def miss(point, origins, dirs):
    v = point - origins
    return np.linalg.norm(v - (v * dirs).sum(1)[:, None] * dirs, axis=1)


def main():
    reg = json.load(open("plug_twin/out/hole_register.json"))
    T_tcp_cam = camera.tcp_T_camera()
    origins, dirs, eps = [], [], []
    for ep in FIT:
        z = np.load(f"{hr.CACHE}/ep{ep}.npz")
        u, v, r = reg[str(ep)]["circle_px"]
        guess = np.array([u, v])
        grip = z["grip"] * 1000
        release = int(np.argmax(grip > np.median(grip[:40]) + 3))
        for f in range(0, release):
            found = hr.bright_opening(z["wrist"][f], guess, r)
            if found is None or found[1] > 130:  # lost, or down where the plug starts to cover it
                break
            guess = found
            T = camera.base_T_tcp(z["pose"][f].astype(float)) @ T_tcp_cam
            d = T[:3, :3] @ (np.linalg.inv(camera.K) @ np.array([found[0], found[1], 1.0]))
            origins.append(T[:3, 3])
            dirs.append(d / np.linalg.norm(d))
            eps.append(ep)
    origins, dirs, eps = np.array(origins), np.array(dirs), np.array(eps)
    keep = np.ones(len(origins), bool)
    for _ in range(2):
        p = closest_point(origins[keep], dirs[keep])
        m = miss(p, origins, dirs)
        keep = m <= np.quantile(m[keep], 0.9)
    p = closest_point(origins[keep], dirs[keep])
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(200):
        pick = rng.choice(FIT, len(FIT))
        sel = np.concatenate([np.flatnonzero((eps == e) & keep) for e in pick])
        if len(sel) < 3:
            continue
        boot.append(closest_point(origins[sel], dirs[sel]))
    boot = np.array(boot)
    per_ep = {}
    for e in FIT:
        sel = (eps == e) & keep
        per_ep[int(e)] = {"rays": int(sel.sum()), "centre_mm": (closest_point(origins[sel], dirs[sel]) * 1000).round(1).tolist()
                          if sel.sum() >= 3 else None}  # fmt: skip
    result = {"hole_centre": p.tolist(), "n_rays": int(keep.sum()), "median_miss_mm": float(np.median(miss(p, origins[keep], dirs[keep])) * 1000),
              "bootstrap_std_mm": (boot.std(0) * 1000).round(2).tolist(), "per_episode_mm": per_ep}  # fmt: skip
    json.dump(result, open("plug_twin/out/hole_triangulated.json", "w"), indent=2)
    print(
        "hole centre (mm):",
        np.round(p * 1000, 1),
        "rays",
        keep.sum(),
        "median ray miss",
        round(result["median_miss_mm"], 2),
        "mm",
    )
    print("bootstrap std over episodes (mm):", result["bootstrap_std_mm"])
    print("per-episode triangulation (mm):")
    [print(" ", e, v) for e, v in per_ep.items()]


if __name__ == "__main__":
    main()
