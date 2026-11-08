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
    blocks, ctx, kinds, first_windows, nxt = [], [], [], [], []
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
            nxt.append(len(blocks) + 1 if f + 1 < len(spec) else -1)  # the block that follows in the recording
            blocks.append(spec[f][ROWS - s :])
            ctx.append(
                _context(state, fz[f], abs(grip[f] - grip[f - 1]), np.linalg.norm(pose[f, :3] - pose[f - 1, :3]))
            )
            kinds.append(kind)
    return blocks, np.array(ctx), np.array(kinds), first_windows, np.array(nxt)


CONTINUE_MARGIN = 0.05  # keep playing the real continuation while its context is this close to the best match
CROSSFADE_ROWS = 4
MAX_RUN = 10  # at most 1 s from one recording before re-matching (sweep on fit eps: margin 0.05 + run 10 -> no seams, loudness corr 0.91)


def generate(fz, plug_state, events, gripper_state, robot_pose, seed=0):
    """(T, 298, 128) uint8 spectrogram windows for a twin rollout (concatenative synthesis from the recordings:
    continue the current real recording while its context fits, otherwise switch to a nearest-context block with a
    short cross-fade; the twin's snap events take real snap blocks)."""
    blocks, ctx, kinds, first_windows, nxt = library()
    rng = np.random.default_rng(seed)
    event_at = {t: k for t, k in events if k in ("seat_snap", "partial_snap")}
    buffer = [first_windows[rng.integers(len(first_windows))]]
    out = [buffer[0]]
    grip = np.asarray(gripper_state, float).ravel()
    pose = np.asarray(robot_pose, float)
    normal_idx = np.flatnonzero(kinds == "")
    current, run = -1, 0
    for t in range(1, len(fz)):
        switched, event = True, False
        if t in event_at and (kinds == event_at[t]).any():
            # one real snap (the labelled frame +-1 of one episode = consecutive library entries): its loudest block,
            # which holds the click; never cross-faded (the click is at the block's start)
            cand = np.flatnonzero(kinds == event_at[t])
            runs = np.split(cand, np.flatnonzero(np.diff(cand) > 1) + 1)
            run_pick = runs[rng.integers(len(runs))]
            idx = run_pick[np.argmax([blocks[i].astype(np.float32).mean() for i in run_pick])]
            event = True
        else:
            c = _context(
                plug_state[t], fz[t], abs(grip[t] - grip[t - 1]), np.linalg.norm(pose[t, :3] - pose[t - 1, :3])
            )
            d = np.linalg.norm(ctx[normal_idx] - c, axis=1)
            follow = nxt[current] if current >= 0 else -1
            if (follow >= 0 and kinds[follow] == "" and run < MAX_RUN
                    and np.linalg.norm(ctx[follow] - c) <= d.min() + CONTINUE_MARGIN):  # fmt: skip
                idx, switched = follow, False
                run += 1
            else:
                idx = rng.choice(normal_idx[np.argsort(d)[:10]])
                run = 0
        current = idx
        block = blocks[idx].astype(np.float32)
        if switched and not event and len(block) > 1:
            last = out[-1][-1].astype(np.float32)
            w = np.linspace(0.0, 1.0, min(CROSSFADE_ROWS, len(block)) + 1)[1:, None]
            block[: len(w)] = w * block[: len(w)] + (1 - w) * last
        window = np.concatenate([out[-1], block.astype(np.uint8)])[-ROWS:]
        out.append(window)
    return np.stack(out)
