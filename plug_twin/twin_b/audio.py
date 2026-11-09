"""Twin B audio: the contact-microphone spectrogram assembled from the REAL recordings (no synthetic sounds).

The stored spectrogram is a rolling window (298 time rows x 128 mel, uint8 = (ln fbank + 20) / 60 * 255) that advances
by ~11 rows per control step. Design and numbers from the audio review (2026-11-09, scratchpad audio_advice/):

- Library (FIT episodes): per frame, the rows that are new since the previous frame, READ AT THE NEXT KEYFRAME. The
  dataset video is AV1 with a keyframe every 2 frames; on the frames in between the newest ~9 rows are a flat codec
  smear, and blocks cut from them lost the "pushing" texture (AST probe 0.71 instead of 0.92).
- Context per frame: plug stage (0 held / before the release, 1 released and not seated, 2 seated -- the twin
  physics' states 0 / 1 after the release both map to 1), Fz above its pre-release baseline, signed dFz, a contact
  release flag (Fz falling through 4 N, which clicks in about half of the real releases), gripper moving, frames since
  the gripper started moving, signed gripper speed, capped TCP speed.
- Generation: concatenative -- keep playing the real continuation while its context is within CONTINUE_MARGIN of the
  best match (at most MAX_RUN frames), else switch to one of the K nearest blocks with a short cross-fade; a block
  used in the last NO_REPEAT frames is penalised (loud high-force blocks are rare and were audibly repeated).
- Snaps: the twin's seat / partial snaps (and pop-backs) add a REAL click (template = the rows around a real snap's
  peak, minus its own background) in the power domain on top of the background block. Partial snaps that were
  inaudible in the real recording (e.g. ep8) stay silent; pops use the partial-snap clicks.

    generate(fz, plug_state, events, gripper_state, robot_pose, seed=0, release=None, exclude=None) -> (T, 298, 128)
        plug_state in the physics convention (0 not inserted, 1 partly in, 2 seated); exclude = an episode left out
        of the library (for scoring on that episode).
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
CACHE = "/tmp/claude-1002/-home-rtalwar-robot-imitation-glue-plugs/372213f6-c6a0-4780-89bd-50d6aada71d8/scratchpad/seat_labels/cache"
LABELS = ROOT.parents[0] / "outputs/plugs/seat_labels/seat_labels.json"
FIT = [0, 2, 4, 6, 8, 10]
ROWS = 298
MAX_SHIFT = 40
CONTINUE_MARGIN = 0.05
MAX_RUN = 10
K = 10
CROSSFADE_ROWS = 4
NO_REPEAT, REPEAT_PENALTY = 50, 0.5
CLICK_PRE, CLICK_POST = 4, 12
WEIGHTS = dict(state=2.0, f=1 / 20, dfz=1 / 10, rel=1.5, gm=3.0, gsg=0.3, since=0.3, tcp=0.1)


def _shift(prev, cur):
    """rows the window advanced from prev to cur (time = axis 0, newest last)."""
    best, best_err = 11, np.inf
    for s in range(1, MAX_SHIFT):
        err = np.mean(np.abs(cur[: ROWS - s].astype(np.float32) - prev[s:].astype(np.float32)))
        if err < best_err:
            best, best_err = s, err
    return best


def release_frame(grip):
    g = np.asarray(grip, float).ravel() * 1000
    return int(np.argmax(g > np.median(g[: min(40, len(g))]) + 3))


def audio_stage(plug_state, release):
    """physics plug state (0 not in, 1 partly, 2 seated) -> library stage (0 held, 1 released, 2 seated)."""
    s = np.where(np.asarray(plug_state) == 2, 2, 1)
    s[:release] = 0
    return s


def context(fz, grip, pose, stage, fz_base):
    """(T, 8) weighted context vectors (see the module docstring)."""
    f = np.asarray(fz, float) - fz_base
    T = len(f)
    dfz = np.r_[0.0, np.diff(f)]
    gsg = np.r_[0.0, np.diff(np.asarray(grip, float).ravel())] * 1000  # signed mm / frame
    tcp = np.r_[0.0, np.linalg.norm(np.diff(np.asarray(pose, float)[:, :3], axis=0), axis=1)] * 1000
    rel = np.zeros(T)
    for o in np.flatnonzero((f[1:] <= 4) & (f[:-1] > 4)) + 1:
        rel[max(0, o - 1) : o + 2] = 1
    gm = np.abs(gsg) > 0.2
    since, k = np.zeros(T), 0
    for t in range(T):
        k = k + 1 if gm[t] else 0
        since[t] = min(k, 6)
    W = WEIGHTS
    return np.stack([np.asarray(stage, float) * W["state"], f * W["f"], dfz * W["dfz"], rel * W["rel"],
                     gm * W["gm"], gsg * W["gsg"], since * W["since"], np.minimum(tcp, 8) * W["tcp"]], axis=1)  # fmt: skip


def _to_db(u):
    return np.asarray(u, np.float32) / 255 * 60 - 20


def _from_db(x):
    return (x + 20) / 60 * 255


def _click_only(t):
    """a click template minus its own background (median of its first / last rows), in uint8-equivalent energy."""
    floor = np.median(np.r_[t[:2], t[-3:]], axis=0)
    ex = np.log(np.clip(np.exp(_to_db(t)) - np.exp(_to_db(floor)), 1e-6, None))
    return _from_db(ex)


@lru_cache(maxsize=1)
def library():
    labels = json.load(open(LABELS))
    blocks, ctx, kinds, eps, nxt, first, clicks = [], [], [], [], [], {}, {"seat_snap": [], "partial_snap": []}
    for ep in FIT:
        z = np.load(f"{CACHE}/ep{ep}.npz")
        spec, fz, grip, pose = z["spec"], z["wrench"][:, 2].astype(float), z["grip"].astype(float), z["pose"]
        T = len(spec)
        sh = np.array([0] + [_shift(spec[f - 1], spec[f]) for f in range(1, T)])
        release = release_frame(grip)
        seat, partial = labels[str(ep)]["seated_frame"], labels[str(ep)]["partially_in_frame"]
        stage = np.ones(T, int)
        stage[:release], stage[seat:] = 0, 2
        c = context(fz, grip, pose, stage, np.median(fz[:release]) if release > 5 else np.median(fz[:20]))
        first[ep] = spec[0]
        for f in range(1, T):
            g = f if f % 2 == 0 or f + 1 >= T else f + 1  # read the rows at the next keyframe (AV1, g=2)
            off = int(sh[f + 1 : g + 1].sum())
            blocks.append(spec[g][ROWS - off - sh[f] : ROWS - off] if off else spec[g][ROWS - sh[f] :])
            ctx.append(c[f])
            near = lambda x: x is not None and abs(f - x) <= 1  # noqa: E731
            kinds.append("seat_snap" if near(seat) else ("partial_snap" if near(partial) else ""))
            eps.append(ep)
            nxt.append(len(blocks) if f + 1 < T else -1)
        # click templates: the rows around the loudest new row near the labelled snap, above the running background
        rows = np.concatenate([spec[0]] + [spec[f][ROWS - sh[f] :] for f in range(1, T)]).astype(np.float32)
        starts = np.r_[0, ROWS + np.cumsum(sh[1:]) - sh[1:]]
        loud = rows.mean(axis=1)
        excess = loud - median_filter(loud, 101)
        for kind, frame, thr in (("seat_snap", seat, 0.0), ("partial_snap", partial, 8.0)):
            if frame is None:
                continue
            a, b = starts[frame - 1], starts[min(frame + 2, T - 1)]
            p = a + int(np.argmax(excess[a:b]))
            if p - CLICK_PRE >= 0:
                audible = excess[p] > thr
                clicks[kind].append((ep, _click_only(rows[p - CLICK_PRE : p + CLICK_POST]) if audible else None))
    return blocks, np.array(ctx), np.array(kinds), np.array(eps), np.array(nxt), first, clicks


class AudioStream:
    """the generator one frame at a time (closed-loop sim): step(q_t, events_t) -> the (298, 128) uint8 window."""

    def __init__(self, seed=0, exclude=None):
        self.lib = library()
        blocks, ctx, kinds, eps, nxt, first, clicks = self.lib
        self.rng = np.random.default_rng(seed)
        self.exclude = exclude
        self.ok = (kinds == "") & (eps != exclude)
        self.cand = np.flatnonzero(self.ok)
        eps_left = [e for e in FIT if e != exclude]
        self.rows = [first[eps_left[self.rng.integers(len(eps_left))]].astype(np.float32)]
        self.window = self.rows[0].astype(np.uint8)
        self.last_used = np.full(len(blocks), -(10**6))
        self.current, self.run, self.pending, self.t = -1, 0, [], 0

    def step(self, q_t, events_t=()):
        """q_t: this frame's context (context(...)[t]); events_t: this frame's twin events (kinds)."""
        blocks, ctx, kinds, eps, nxt, first, clicks = self.lib
        rng, cand, ok = self.rng, self.cand, self.ok
        self.t += 1
        t = self.t
        d = np.linalg.norm(ctx[cand] - q_t, axis=1) + REPEAT_PENALTY * (t - self.last_used[cand] < NO_REPEAT)
        follow = nxt[self.current] if self.current >= 0 else -1
        if (follow >= 0 and ok[follow] and self.run < MAX_RUN
                and np.linalg.norm(ctx[follow] - q_t) <= d.min() + CONTINUE_MARGIN):  # fmt: skip
            idx, switched, self.run = follow, False, self.run + 1
        else:
            idx, switched, self.run = cand[rng.choice(np.argsort(d)[:K])], True, 0
        self.current, self.last_used[idx] = idx, t
        block = blocks[idx].astype(np.float32).copy()
        if switched and len(block) > 1:
            w = np.linspace(0.0, 1.0, min(CROSSFADE_ROWS, len(block)) + 1)[1:, None]
            block[: len(w)] = w * block[: len(w)] + (1 - w) * self.rows[-1][-1]
        for kind in events_t:
            pool = [c for e, c in clicks[kind] if e != self.exclude]
            tmpl = pool[rng.integers(len(pool))] if pool else None
            if tmpl is not None:  # None = a real snap of this kind that made no audible click
                self.pending.append([tmpl, int(rng.integers(0, max(1, len(block) - CLICK_PRE)))])
        still = []
        for tmpl, pos in self.pending:  # click rows mixed in the power domain, continuing into the next blocks
            if pos < len(block):
                n = min(len(tmpl), len(block) - pos)
                block[pos : pos + n] = _from_db(np.logaddexp(_to_db(block[pos : pos + n]), _to_db(tmpl[:n])))
                tmpl, pos = tmpl[n:], 0
            else:
                pos -= len(block)
            if len(tmpl):
                still.append([tmpl, pos])
        self.pending = still
        block = np.clip(block, 0, 255)
        self.rows.append(block)
        self.window = np.concatenate([self.window, block.astype(np.uint8)])[-ROWS:]
        return self.window


def event_kinds(events):
    """{frame: [click kinds]} of the twin's events (a pop-back clicks like a partial snap)."""
    out = {}
    for t, k in events:
        if k in ("seat_snap", "partial_snap", "pop"):
            out.setdefault(t, []).append("partial_snap" if k == "pop" else k)
    return out


def generate(fz, plug_state, events, gripper_state, robot_pose, seed=0, release=None, exclude=None, return_blocks=False):
    """(T, 298, 128) uint8 spectrogram windows for a twin rollout (+ the per-frame new rows if return_blocks)."""
    grip = np.asarray(gripper_state, float).ravel()
    release = release_frame(grip) if release is None else release
    stage = audio_stage(plug_state, release)
    q = context(fz, grip, robot_pose, stage, 0.0)  # the twin's Fz is 0 without contact
    stream = AudioStream(seed, exclude)
    event_at = event_kinds(events)
    out = [stream.window]
    for t in range(1, len(q)):
        out.append(stream.step(q[t], event_at.get(t, [])))
    return (np.stack(out), [r.astype(np.uint8) for r in stream.rows]) if return_blocks else np.stack(out)
