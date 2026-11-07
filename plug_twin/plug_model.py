"""Quasi-static contact model of pushing the released plug into the hole, driven by a recorded episode (M1 oracle).

The UR tracks its target rigidly in contact (tracking.py), so the recorded TCP pose is the input and all compliance
lives in the plug, the sheet and its mount. Per frame, with the fingers closed on the released plug:

    penetration  delta = H_top_eff - a,   a = TCP height above the sheet plane along the hole normal
    force        F = delta / (C_rs + 1 / K_lip)            (0 if delta <= 0)

- C_rs = 1/k_rubber + 1/k_sheet: the plug body and the sheet / mount in series. From the TCP alone only this sum is
  observable; splitting it needs a view of the sheet / plug (the scene camera).
- K_lip = k_lip * (unsnapped segments / N): the snap lip, N segments around the rim. Segment i carries a share
  w_i of F, larger on the side the push is off-centre (kappa * offset . e_i / hole radius, offset = TCP xy + a
  constant tool offset - hole xy). It snaps when F * w_i >= F_snap / N; its side of the plug then drops DELTA / N
  (H_top_eff decreases), so the force drops. Snaps can cascade within a frame. Snapped segments stay snapped.
- Seated = all N segments snapped (then 1/K_lip = 0: the flange rests on the sheet).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_SEGMENTS = 6
HOLE_RADIUS = 0.010  # m, the Ø20 mm hole
CLOSED_M = 0.015  # gripper width below this: closed (empty) fingers

PARAMS = ("H_top", "C_rs", "k_lip", "F_snap", "DELTA", "kappa", "off_x", "off_y")
# prior ranges (SI: m, m/N, N/m, N, m, -, m, m)
BOUNDS = {
    "H_top": (0.080, 0.100),  # plug top height (TCP z) at first contact, base frame
    "C_rs": (0.02e-3, 0.4e-3),  # 0.02-0.4 mm/N
    "k_lip": (2e3, 2e5),
    "F_snap": (10.0, 150.0),
    "DELTA": (0.0, 0.010),
    "kappa": (0.0, 5.0),
    "off_x": (-0.02, 0.02),
    "off_y": (-0.02, 0.02),
}


@dataclass
class Episode:
    index: int
    tcp: np.ndarray  # (T, 3) measured TCP position, base frame
    gripper: np.ndarray  # (T,) measured gripper width, m
    fz: np.ndarray  # (T,) bias-corrected push force (positive = pushing)
    hole_xy: np.ndarray  # (2,) estimated hole centre (the estimate's z is unreliable, not used)
    normal: np.ndarray  # (3,) sheet normal
    seat_frame: int | None = None  # scene-camera label (oracle / B only)

    @property
    def active(self) -> np.ndarray:
        """Frames with the fingers closed on nothing (the pushing phase): the held plug keeps them at ~24 mm, so
        closed fingers mean the plug is out of the grasp (released, or dropped as in ep7)."""
        return self.gripper < CLOSED_M


def simulate(ep: Episode, p: dict) -> tuple[np.ndarray, int | None, np.ndarray]:
    """(predicted force per frame, predicted seat frame or None, number of snapped segments per frame)."""
    angles = np.arange(N_SEGMENTS) * 2 * np.pi / N_SEGMENTS
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    snapped = np.zeros(N_SEGMENTS, dtype=bool)
    force = np.zeros(len(ep.tcp))
    n_snapped = np.zeros(len(ep.tcp), dtype=int)
    seat = None
    share = 1.0 / N_SEGMENTS
    active = ep.active
    for t in np.flatnonzero(active):
        a = ep.tcp[t, 2]  # sheet normal within ~2 deg of vertical: heights along z
        offset = ep.tcp[t, :2] + np.array([p["off_x"], p["off_y"]]) - ep.hole_xy
        weights = np.clip(1.0 + p["kappa"] * dirs @ offset / HOLE_RADIUS, 0.0, None)
        while True:
            h_top = p["H_top"] - p["DELTA"] * snapped.sum() / N_SEGMENTS
            delta = h_top - a
            unsnapped = ~snapped
            if delta <= 0:
                f = 0.0
            else:
                compliance = p["C_rs"] + (1.0 / (p["k_lip"] * unsnapped.sum() * share) if unsnapped.any() else 0.0)
                f = delta / compliance
            if not unsnapped.any() or f <= 0:
                break
            w = weights * unsnapped
            w = w / w.sum() if w.sum() > 0 else unsnapped / unsnapped.sum()
            new = unsnapped & (f * w >= p["F_snap"] * share)
            if not new.any():
                break
            snapped |= new
        force[t] = f
        n_snapped[t] = snapped.sum()
        if seat is None and snapped.all():
            seat = int(t)
    return force, seat, n_snapped


def load_episodes(root: str, seat_labels: str | None = None) -> list[Episode]:
    import glob
    import json

    import pandas as pd

    frames = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{root}/data/*/*.parquet")).sort_values("index")
    labels = json.load(open(seat_labels)) if seat_labels else {}
    episodes = []
    for index, ep in frames.groupby("episode_index"):
        hole = np.stack(ep.hole)[0]
        label = labels.get(str(index), {}).get("seated_frame")
        episodes.append(Episode(
            index=int(index), tcp=np.stack(ep.robot_pose)[:, :3].astype(float),
            gripper=np.stack(ep.gripper_state).reshape(len(ep), -1)[:, 0].astype(float),
            fz=np.stack(ep.wrench_corrected)[:, 2].astype(float), hole_xy=hole[:2].astype(float),
            normal=hole[3:6].astype(float), seat_frame=label,
        ))  # fmt: skip
    return episodes


def metrics(ep: Episode, p: dict) -> dict:
    force, seat, _ = simulate(ep, p)
    act = ep.active
    real = np.clip(ep.fz[act], 0, None)
    rmse = float(np.sqrt(np.mean((force[act] - real) ** 2)))
    out = {"episode": ep.index, "fz_rmse": rmse, "fz_peak": float(real.max()), "rmse_rel": rmse / max(real.max(), 1)}
    out["seat_pred"], out["seat_true"] = seat, ep.seat_frame
    if ep.seat_frame is not None:
        out["seat_err"] = abs(seat - ep.seat_frame) if seat is not None else float(len(ep.tcp))
    return out
