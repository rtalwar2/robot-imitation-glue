"""Fit the imperfect wrist F/T error model on the real UR5 wrist F/T of the bottle evaluation rollouts (PLAN §3).

    python ft_error_model.py --out results/ft_error_model      # -> ft_error_model.json + fit_details.json

Data: every ~/robot-imitation-glue/datasets/bottle_experiment/eval/eval_bottle_* dataset (recorded after the
collector fix, the sensor zeroed per episode); observation F/T = ft - ft_bias, in ur_left's TCP frame (z along the
approach). Not the expert demos: their ft_bias is not a zero reference.

Free air only: the frames before the first contact and after the lift-off. Contact = the force residual of a first
orientation-only fit above CONTACT_RESID_N, with MARGIN frames cut on either side. The bottle has no reference force
in contact, so errors that only appear under load (scale, cross-talk) cannot be fitted: they are left out.

Model, per axis of the force (and of the torque), on free-air frames of episode e at time t:

    obs(t) = R(t)^T w + c + eps_e + d_e * t + n(t)

  R(t)^T w   orientation dependence: a world-frame vector (a payload / gravity compensation error) seen in the tool
             frame; for the torque a 3x3 map of the gravity direction in the tool frame (R(t)^T e_z).
  c          the global offset = -R_zero^T w + mean zeroing residual (the sensor is zeroed at one home pose)
  eps_e      the per-episode residual offset of the zeroing (random, sd fitted)
  d_e        the per-episode linear drift (N/s), from the episodes with free air both before and after contact
  n(t)       the remaining noise: sd and lag-1 autocorrelation (an AR(1) process at 10 Hz)
Lag: not identifiable (no reference force), not modelled.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

EVAL_ROOT = Path.home() / "robot-imitation-glue/datasets/bottle_experiment/eval"
CONTACT_RESID_N = 4.0
MARGIN = 5
MIN_SEGMENT = 5
FPS = 10.0


def load_episodes(root: Path) -> list[dict]:
    eps = []
    for d in sorted(glob.glob(str(root / "eval_bottle_*"))):
        files = sorted(glob.glob(d + "/data/*/*.parquet"))
        if not files:
            continue
        df = pd.concat(pq.read_table(f, columns=["ft", "ft_bias", "robot_pose", "episode_index", "frame_index"]).to_pandas()
                       for f in files)
        for ep, e in df.groupby("episode_index"):
            e = e.sort_values("frame_index")
            obs = np.stack(e.ft) - np.stack(e.ft_bias)
            pose = np.stack(e.robot_pose)
            R = Rotation.from_euler("xyz", pose[:, 3:6]).as_matrix()
            eps.append({"dataset": Path(d).name, "episode": int(ep), "obs": obs, "R": R,
                        "bias": np.stack(e.ft_bias)[0], "t": np.arange(len(e)) / FPS})
    return eps


W_FORCE = None  # the fitted world vector w, set before the torque fit


def design(R: np.ndarray, kind: str) -> np.ndarray:
    """Per-frame regressors of the orientation term: (T, 3, 3) mapping the 3 unknowns to the 3 axes.

    force:  R^T w, unknown w (world frame, N)
    torque: r x (R^T w) with the fitted w, unknown lever arm r (tool frame, m). (A free 3x3 map of the gravity
            direction was ill-conditioned: the tool points down in every rollout, so the gravity direction in the
            tool frame is nearly constant and collinear with the per-episode offsets.)"""
    T = len(R)
    X = np.zeros((T, 3, 3))
    if kind == "force":  # axis a = sum_j R[j, a] w_j
        for a in range(3):
            X[:, a, :] = R[:, :, a]
        return X
    f = np.einsum("tja,j->ta", R, W_FORCE)  # R^T w
    X[:, 0, 1], X[:, 0, 2] = f[:, 2], -f[:, 1]
    X[:, 1, 0], X[:, 1, 2] = -f[:, 2], f[:, 0]
    X[:, 2, 0], X[:, 2, 1] = f[:, 1], -f[:, 0]
    return X


def fit(eps: list[dict], masks: list[np.ndarray], sl: slice, kind: str) -> dict:
    """Least squares: orientation term + global offset c + per-episode offsets; returns parameters and residuals."""
    rows, ys, ep_ids = [], [], []
    for k, (e, m) in enumerate(zip(eps, masks)):
        if not m.any():
            continue
        rows.append(design(e["R"][m], kind))
        ys.append(e["obs"][m][:, sl])
        ep_ids.append(np.full(m.sum(), k))
    X = np.concatenate(rows)  # (N, 3, p)
    y = np.concatenate(ys)  # (N, 3)
    ep_id = np.concatenate(ep_ids)
    used = np.unique(ep_id)
    p = X.shape[2]
    # within-episode estimator: demeaning per episode removes the per-episode offsets (c + eps_e) exactly
    Xd, yd = X.copy(), y.copy()
    for u in used:
        m = ep_id == u
        Xd[m] -= X[m].mean(0)
        yd[m] -= y[m].mean(0)
    sol, *_ = np.linalg.lstsq(Xd.transpose(0, 1, 2).reshape(-1, p), yd.reshape(-1), rcond=None)
    pred = np.einsum("nap,p->na", X, sol)
    offsets = np.array([(y[ep_id == u] - pred[ep_id == u]).mean(0) for u in used])
    resid = y - pred - offsets[np.searchsorted(used, ep_id)]
    sol = np.concatenate([sol, offsets.ravel()])
    return {"theta": sol[:p], "offsets": offsets, "used": used, "resid": resid, "ep_id": ep_id}


def predict_orientation(theta: np.ndarray, R: np.ndarray, kind: str) -> np.ndarray:
    return np.einsum("tap,p->ta", design(R, kind), theta)


def free_air_masks(eps: list[dict], theta: np.ndarray | None) -> tuple[list[np.ndarray], list[dict]]:
    """Pre-contact and post-lift-off frames, from the force residual (orientation term and frame-0 level removed)."""
    masks, info = [], []
    for e in eps:
        F = e["obs"][:, :3]
        r = F - (predict_orientation(theta, e["R"], "force") if theta is not None else 0.0)
        r = r - np.median(r[:MIN_SEGMENT], axis=0)
        big = np.nonzero(np.linalg.norm(r, axis=1) > (CONTACT_RESID_N if theta is not None else 8.0))[0]
        m = np.zeros(len(F), bool)
        if len(big) == 0:  # never in contact (an aborted rollout): all free air
            m[:] = True
            info.append({"pre": len(F), "post": 0})
            masks.append(m)
            continue
        pre_end = max(big[0] - MARGIN, 0)
        post_start = big[-1] + 1 + 2 * MARGIN
        pre = pre_end if pre_end >= MIN_SEGMENT else 0
        post = len(F) - post_start if len(F) - post_start >= MIN_SEGMENT else 0
        m[:pre] = True
        if post:
            m[post_start:] = True
        info.append({"pre": pre, "post": post})
        masks.append(m)
    return masks, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=EVAL_ROOT)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results/ft_error_model")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    eps = load_episodes(args.root)
    masks, _ = free_air_masks(eps, None)
    global W_FORCE
    theta_F = fit(eps, masks, slice(0, 3), "force")["theta"]
    masks, seg = free_air_masks(eps, theta_F)  # refine contact detection with the orientation term removed
    W_FORCE = fit(eps, masks, slice(0, 3), "force")["theta"]
    out = {"source": str(args.root) + "/eval_bottle_*", "episodes": len(eps),
           "datasets": sorted({e["dataset"] for e in eps}), "frame": "UR TCP frame (z along the approach), N and N m",
           "free_air_frames": int(sum(m.sum() for m in masks)),
           "episodes_with_pre": int(sum(s["pre"] > 0 for s in seg)), "episodes_with_post": int(sum(s["post"] > 0 for s in seg))}
    details = {}
    for kind, sl in (("force", slice(0, 3)), ("torque", slice(3, 6))):
        f = fit(eps, masks, sl, kind)
        offsets = f["offsets"]
        c = offsets.mean(0)
        eps_sd = offsets.std(0, ddof=1)
        # drift: per episode with both segments, the change of the residual mean (post - pre) over the time between
        drifts, d_steps = [], []
        resid_by_ep = {}
        for j, u in enumerate(f["used"]):
            resid_by_ep[int(u)] = f["resid"][f["ep_id"] == u]
        for k, (e, m, s) in enumerate(zip(eps, masks, seg)):
            if s["pre"] and s["post"] and k in resid_by_ep:
                r = resid_by_ep[k]
                t = e["t"][m]
                pre_t, post_t = t[:s["pre"]], t[s["pre"]:]
                rp, rq = r[:s["pre"]], r[s["pre"]:]
                dt = post_t.mean() - pre_t.mean()
                drifts.append((rq.mean(0) - rp.mean(0)) / dt)
                d_steps.append(rq.mean(0) - rp.mean(0))
        drifts = np.array(drifts)
        # noise: residual within each episode's segments after removing a per-segment linear trend
        noise, ac1 = [], []
        for k, (e, m, s) in enumerate(zip(eps, masks, seg)):
            if k not in resid_by_ep:
                continue
            r = resid_by_ep[k]
            for a, b in ((0, s["pre"]), (s["pre"], s["pre"] + s["post"])):
                if b - a < 10:
                    continue
                seg_r = r[a:b]
                tt = np.arange(b - a)
                det = seg_r - np.array([np.polyval(np.polyfit(tt, seg_r[:, i], 1), tt) for i in range(3)]).T
                noise.append(det)
                ac1.append([np.corrcoef(det[1:, i], det[:-1, i])[0, 1] for i in range(3)])
        noise = np.concatenate(noise)
        ac1 = np.nanmean(np.array(ac1), axis=0)
        frame0 = np.array([e["obs"][0, sl] for e in eps])
        out[kind] = {
            "orientation_theta": f["theta"].round(4).tolist(),
            "global_offset_c": c.round(3).tolist(),
            "zeroing_residual_sd": eps_sd.round(3).tolist(),
            "drift_per_s_mean": drifts.mean(0).round(4).tolist() if len(drifts) else None,
            "drift_per_s_sd": drifts.std(0, ddof=1).round(4).tolist() if len(drifts) > 1 else None,
            "drift_episodes": int(len(drifts)),
            "noise_sd": noise.std(0).round(3).tolist(),
            "noise_lag1_autocorr": ac1.round(3).tolist(),
            "residual_sd_total": f["resid"].std(0).round(3).tolist(),
            "frame0_obs_mean": frame0.mean(0).round(3).tolist(), "frame0_obs_sd": frame0.std(0).round(3).tolist(),
            "frame0_obs_min": frame0.min(0).round(3).tolist(), "frame0_obs_max": frame0.max(0).round(3).tolist(),
        }
        if kind == "torque":
            out[kind]["lever_arm_m"] = f["theta"].round(4).tolist()
            out[kind]["orientation_theta"] = "lever arm r: torque = r x (R^T w)"
        if kind == "force":
            w = f["theta"]
            out[kind]["w_world_N"] = w.round(3).tolist()
            out[kind]["w_norm_N"] = round(float(np.linalg.norm(w)), 3)
            out[kind]["w_angle_from_vertical_deg"] = round(float(np.degrees(np.arccos(abs(w[2]) / np.linalg.norm(w)))), 1)
            # how much of the free-air variance the orientation term explains
            raw = np.concatenate([e["obs"][m][:, sl] - f["offsets"][list(f["used"]).index(k)] for k, (e, m) in enumerate(zip(eps, masks))
                                  if k in resid_by_ep])
            out[kind]["orientation_r2"] = round(float(1 - f["resid"].var() / raw.var()), 3)
        details[kind] = {"drifts": drifts.round(4).tolist(), "offsets": offsets.round(3).tolist()}
    details["segments"] = [{"dataset": e["dataset"], "episode": int(e["episode"]), **{k: int(v) for k, v in s.items()}} for e, s in zip(eps, seg)]
    (args.out / "ft_error_model.json").write_text(json.dumps(out, indent=2))
    (args.out / "fit_details.json").write_text(json.dumps(details))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
