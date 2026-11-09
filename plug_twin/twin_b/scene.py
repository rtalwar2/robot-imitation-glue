"""Twin B scene camera (the instrumentation under the sheet, looking up at the hole): retrieved from the REAL scene
frames, like the audio. The scene camera is fixed, so its image depends only on the plug (state, bulging under a
push, tilt / which side is in) and on the gripper above it -- a retrieval over the fit episodes' frames by context:
[plug stage (0 not released, 1 on the hole, 2 partly in, 3 seated), Fz, push offset (TCP xy - hole xy, mm),
TCP tilt], continuing the same real recording while its context stays within CONTINUE_MARGIN of the best match
(no flicker), up to MAX_RUN frames.

    render_scene(stage (T,), fz (T,), robot_pose (T,6), seed=0) -> (T, 180, 320, 3) uint8
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
CACHE = "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels/cache"
LABELS = ROOT.parents[0] / "outputs/plugs/seat_labels/seat_labels.json"
FIT = [0, 2, 4, 6, 8, 10]
HOLE_GEOM = "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels/hole_geom.json"
CONTINUE_MARGIN = 0.3  # held-out sweep (eval_scene.py --sweep): fade 6 + margin 0.3 + run 20 beat the stage median
MAX_RUN = 20
FADE = 6  # frames of cross-fade at a retrieval switch
WEIGHTS = np.array([3.0, 1 / 20.0, 1 / 5.0, 1 / 5.0, 1 / 3.0, 1 / 3.0])  # stage, Fz, dx, dy, tilt x, tilt y


@lru_cache(maxsize=1)
def hole_px():
    """{episode: (cx, cy)} of the hole in the scene image, and the canonical (mean) position the twin renders at."""
    geo = {int(k): (v["cx"], v["cy"]) for k, v in json.load(open(HOLE_GEOM)).items()}
    return geo, tuple(np.mean([geo[e] for e in FIT], axis=0))


def align(frame, cx_cy, target):
    """shift a scene frame so its hole lands on `target` (the camera drifted a few px between episodes)."""
    import cv2

    dx, dy = target[0] - cx_cy[0], target[1] - cx_cy[1]
    return cv2.warpAffine(frame, np.float32([[1, 0, dx], [0, 1, dy]]), (frame.shape[1], frame.shape[0]),
                          borderMode=cv2.BORDER_REPLICATE)  # fmt: skip


def stages_from_labels(n, release, partial, seat):
    s = np.zeros(n, int)
    s[release:] = 1
    if partial is not None:
        s[partial:] = 2
    s[seat:] = 3
    return s


def _context(stage, fz, pose, hole_xy):
    tilt = np.degrees(Rotation.from_euler("xyz", pose[:, 3:6]).as_matrix()[:, :2, 2])
    d = pose[:, :2] * 1000 - hole_xy * 1000
    return np.column_stack([stage, fz, d, tilt]) * WEIGHTS


@lru_cache(maxsize=1)
def library():
    labels = json.load(open(LABELS))
    hole_xy = np.array(json.load(open(ROOT / "out/hole_triangulated.json"))["hole_centre"][:2])
    frames, ctx, nxt = [], [], []
    geo, canonical = hole_px()
    for ep in FIT:
        z = np.load(f"{CACHE}/ep{ep}.npz")
        scene_frames = z["scene"]  # decompress each array ONCE (indexing z[...] per frame re-reads the whole array)
        grip = z["grip"] * 1000
        release = int(np.argmax(grip > np.median(grip[:40]) + 3))
        lab = labels[str(ep)]
        stage = stages_from_labels(len(grip), release, lab["partially_in_frame"], lab["seated_frame"])
        c = _context(stage, z["wrench"][:, 2], z["pose"].astype(float), hole_xy)
        for f in range(len(grip)):
            nxt.append(len(frames) + 1 if f + 1 < len(grip) else -1)
            frames.append(align(scene_frames[f], geo[ep], canonical))
            ctx.append(c[f])
    return np.stack(frames), np.array(ctx), np.array(nxt), hole_xy


def render_scene(stage, fz, robot_pose, seed=0, fade=FADE, continue_margin=None, max_run=None):
    """at a retrieval switch the previous recording keeps playing (its real continuation) and cross-fades into the new
    match over `fade` frames, instead of cutting (cuts were the twin's flicker)."""
    frames, ctx, nxt, hole_xy = library()
    margin = CONTINUE_MARGIN if continue_margin is None else continue_margin
    max_run = MAX_RUN if max_run is None else max_run
    rng = np.random.default_rng(seed)
    c_all = _context(np.asarray(stage), np.asarray(fz, float), np.asarray(robot_pose, float), hole_xy)
    out, current, run, old, age = [], -1, 0, -1, fade
    for t in range(len(c_all)):
        d = np.linalg.norm(ctx - c_all[t], axis=1)
        follow = nxt[current] if current >= 0 else -1
        if follow >= 0 and run < max_run and d[follow] <= d.min() + margin:
            idx, run = follow, run + 1
        else:
            idx, run = rng.choice(np.argsort(d)[:5]), 0
            if follow >= 0:
                old, age = follow, 0  # fade out of the old recording's continuation
        current = idx
        frame = frames[idx]
        if old >= 0 and age < fade:
            w = (age + 1) / (fade + 1)
            frame = (w * frame.astype(np.float32) + (1 - w) * frames[old].astype(np.float32)).astype(np.uint8)
            old, age = (nxt[old], age + 1) if nxt[old] >= 0 else (-1, fade)
        out.append(frame)
    return np.stack(out)
