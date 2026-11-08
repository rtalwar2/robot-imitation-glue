"""Twin B audio: the contact-microphone spectrogram assembled from the REAL recordings (no synthetic sounds).

The stored spectrogram is a rolling window (298 time rows x 128 mel) that advances by ~11 rows per control step.
Library (FIT episodes): for every frame, the block of rows that is new since the previous frame (shift found by
aligning consecutive windows), with its context -- plug state (0 held / not placed, 1 on the hole or partly in, 2
seated; from the scene-camera labels, B), Fz, gripper speed, TCP speed -- and whether it is a real snap frame (the
labelled seat frame +-1: "seat_snap"; the partial-insertion frame +-1: "partial_snap").
Generation: per twin frame, the block of the nearest library frame in context (snap events take a block of the
matching real snaps), appended to a rolling buffer whose last 298 rows are the twin's spectrogram (stored format,
uint8 like the dataset video). Started from the first window of a random fit episode.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels/cache"
LABELS = ROOT.parents[0] / "outputs/plugs/seat_labels/seat_labels.json"
FIT = [0, 2, 4, 6, 8, 10]
ROWS = 298
MAX_SHIFT = 40


def _shift(prev, cur):
    """rows the window advanced from prev to cur (time = axis 0, newest last)."""
    best, best_err = 11, np.inf
    for s in range(1, MAX_SHIFT):
        err = np.mean(np.abs(cur[: ROWS - s].astype(np.float32) - prev[s:].astype(np.float32)))
        if err < best_err:
            best, best_err = s, err
    return best


def _context(state, fz, grip_speed, tcp_speed):
    return np.array([2.0 * state, fz / 20.0, grip_speed * 50.0, tcp_speed * 50.0])


@lru_cache(maxsize=1)
def library():
    labels = json.load(open(LABELS))
    blocks, ctx, kinds, first_windows = [], [], [], []
    for ep in FIT:
        z = np.load(f"{CACHE}/ep{ep}.npz")
        spec, fz, grip, pose = z["spec"], z["wrench"][:, 2], z["grip"], z["pose"]
        release = int(np.argmax(grip * 1000 > np.median(grip[:40] * 1000) + 3))
        seat, partial = labels[str(ep)]["seated_frame"], labels[str(ep)]["partially_in_frame"]
        first_windows.append(spec[0])
        for f in range(1, len(spec)):
            s = _shift(spec[f - 1], spec[f])
            state = 0 if f < release else (2 if f >= seat else 1)
            kind = (
                "seat_snap"
                if abs(f - seat) <= 1
                else ("partial_snap" if partial is not None and abs(f - partial) <= 1 else "")
            )
            blocks.append(spec[f][ROWS - s :])
            ctx.append(
                _context(state, fz[f], abs(grip[f] - grip[f - 1]), np.linalg.norm(pose[f, :3] - pose[f - 1, :3]))
            )
            kinds.append(kind)
    return blocks, np.array(ctx), np.array(kinds), first_windows


def generate(fz, plug_state, events, gripper_state, robot_pose, seed=0):
    """(T, 298, 128) uint8 spectrogram windows for a twin rollout."""
    blocks, ctx, kinds, first_windows = library()
    rng = np.random.default_rng(seed)
    event_at = {t: k for t, k in events if k in ("seat_snap", "partial_snap")}
    buffer = [first_windows[rng.integers(len(first_windows))]]
    out = [buffer[0]]
    grip = np.asarray(gripper_state, float).ravel()
    pose = np.asarray(robot_pose, float)
    normal_idx = np.flatnonzero(kinds == "")
    for t in range(1, len(fz)):
        if t in event_at and (kinds == event_at[t]).any():
            idx = rng.choice(np.flatnonzero(kinds == event_at[t]))
        else:
            c = _context(
                plug_state[t], fz[t], abs(grip[t] - grip[t - 1]), np.linalg.norm(pose[t, :3] - pose[t - 1, :3])
            )
            d = np.linalg.norm(ctx[normal_idx] - c, axis=1)
            near = normal_idx[np.argsort(d)[:10]]
            idx = rng.choice(near)
        window = np.concatenate([out[-1], blocks[idx]])[-ROWS:]
        out.append(window)
    return np.stack(out)
