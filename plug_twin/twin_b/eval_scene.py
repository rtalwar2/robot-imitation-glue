"""Score the twin B scene render on held-out episodes: render with the REAL stage / Fz / TCP pose and compare with the
real (hole-aligned) scene frames. Prints mean |twin - real| (per 255), the same for a per-stage median image (the
baseline to beat), and the frame-to-frame change (flicker) of twin vs real.

    uv run --frozen python plug_twin/twin_b/eval_scene.py [episodes...]   (default: held-out 3 5)
"""

import json
import sys

import numpy as np

sys.path.insert(0, "plug_twin/twin_b")
import scene  # noqa: E402


VARIANTS = [{}] if "--sweep" not in sys.argv else [
    {"fade": f, "continue_margin": m, "max_run": r} for f in (0, 3, 6) for m, r in ((0.15, 10), (0.3, 20))
]


def stage_of(ep, grip):
    lab = json.load(open(scene.LABELS))[str(ep)]
    release = int(np.argmax(grip * 1000 > np.median(grip[:40] * 1000) + 3))
    return scene.stages_from_labels(len(grip), release, lab["partially_in_frame"], lab["seated_frame"])


def main():
    eps = [int(a) for a in sys.argv[1:] if a != "--sweep"] or [3, 5]
    frames, ctx, _, _ = scene.library()
    stage_lib = np.rint(ctx[:, 0] / scene.WEIGHTS[0]).astype(int)
    medians = {s: np.median(frames[stage_lib == s][::4], axis=0).astype(np.float32) for s in np.unique(stage_lib)}
    geo, canonical = scene.hole_px()
    for ep in eps:
        z = np.load(f"{scene.CACHE}/ep{ep}.npz")
        grip, real_raw = z["grip"], z["scene"]
        real = np.stack([scene.align(f, geo[ep], canonical) for f in real_raw]).astype(np.float32)
        stage = stage_of(ep, grip)
        med = np.stack([medians[s] for s in stage])
        flick = lambda v: float(np.abs(np.diff(v, axis=0)).mean())  # noqa: E731
        print(f"ep{ep}: |stage median-real| {np.abs(med - real).mean():.2f}  real flicker {flick(real):.2f}")
        for kw in VARIANTS:
            twin = scene.render_scene(stage, z["wrench"][:, 2], z["pose"].astype(float), seed=0, **kw)
            twin = twin.astype(np.float32)
            print(f"  {kw}: |twin-real| {np.abs(twin - real).mean():.2f}  flicker {flick(twin):.2f}", flush=True)


if __name__ == "__main__":
    main()
