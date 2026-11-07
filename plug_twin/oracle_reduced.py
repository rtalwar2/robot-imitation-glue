"""M1a: reduced-order ORACLE physics of the plug insertion, driven by the measured TCP pose (pre-registered in README).

force:     Fz = k * max(0, z_c - z_tcp)            (plug + sheet compliance; the UR is rigid in contact)
insertion: N lip segments around the hole; F_i = F/N * max(0, 1 + lam * (d . u_i) / R), d = TCP xy - plug centre;
           a segment snaps through once F_i > f_snap (for good). partially in = first segment, seated = all.
plug centre = gripper xy at the release + a fitted bias.

The ORACLE fits the seat / partial labels (scene camera) as well as the force: it is the upper bound of what this
model family can do, the kill test of M1. Usage: python plug_twin/oracle_reduced.py
"""

import glob
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

ROOT = "datasets/plugs_big_round_black_2026-11-06_sensors_light"
LABELS = "outputs/plugs/seat_labels/seat_labels.json"
OUT = "plug_twin/out/oracle_reduced.json"
FIT, HELD_OUT, STRESS = [0, 2, 4, 6, 8, 10], [1, 3, 5, 9, 11], [7]
N_SEG, R_HOLE = 8, 10.0  # segments, hole radius (mm)
ANGLES = np.arange(N_SEG) * 2 * np.pi / N_SEG
U = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)
# parameter bounds: k (N/mm), z_c (mm), lam, f_snap (N per segment), bias x, bias y (mm)
BOUNDS = [(1.0, 15.0), (85.0, 96.0), (0.0, 5.0), (0.5, 20.0), (-25.0, 25.0), (-25.0, 25.0)]
NAMES = ["k", "z_c", "lam", "f_snap", "bias_x", "bias_y"]


@dataclass
class Episode:
    index: int
    xy: np.ndarray  # (T, 2) TCP xy, mm
    z: np.ndarray  # (T,) TCP z, mm
    fz: np.ndarray  # (T,) measured Fz (wrench_corrected), N
    release: int
    seat: int | None
    partial: int | None


def load_episodes() -> dict[int, Episode]:
    frames = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{ROOT}/data/*/*.parquet")).sort_values("index")
    labels = {int(k): v for k, v in json.load(open(LABELS)).items()}
    episodes = {}
    for e, ep in frames.groupby("episode_index"):
        pose = np.stack(ep.robot_pose).astype(np.float64)
        gripper = np.stack(ep.gripper_state).reshape(len(ep), -1)[:, 0] * 1000
        hold = np.median(gripper[:40])
        release = int(np.argmax(gripper > hold + 3))  # the gripper opens to release the plug
        episodes[int(e)] = Episode(
            int(e), pose[:, :2] * 1000, pose[:, 2] * 1000, np.stack(ep.wrench_corrected)[:, 2].astype(np.float64),
            release, labels[int(e)]["seated_frame"], labels[int(e)]["partially_in_frame"],
        )  # fmt: skip
    return episodes


def simulate(params, ep: Episode):
    """(predicted Fz (T,), partial frame or None, seat frame or None)."""
    k, z_c, lam, f_snap, bx, by = params
    force = k * np.clip(z_c - ep.z, 0.0, None)
    force[: ep.release] = 0.0  # before the release the plug is held: the pushes come after
    centre = ep.xy[ep.release] + (bx, by)
    snapped = np.zeros(N_SEG, dtype=bool)
    partial = seat = None
    for t in range(ep.release, len(ep.z)):
        if force[t] <= 0:
            continue
        d = ep.xy[t] - centre
        share = force[t] / N_SEG * np.clip(1.0 + lam * (U @ d) / R_HOLE, 0.0, None)
        snapped |= share > f_snap
        if partial is None and snapped.any():
            partial = t
        if snapped.all():
            seat = t
            break
    return force, partial, seat


def errors(params, ep: Episode) -> dict:
    force, partial, seat = simulate(params, ep)
    after = slice(ep.release, None)
    rmse = float(np.sqrt(np.mean((force[after] - ep.fz[after]) ** 2)))
    peak = float(ep.fz[after].max())
    seat_err = None if (seat is None or ep.seat is None) else seat - ep.seat
    return {"episode": ep.index, "fz_rmse": rmse, "fz_peak": peak, "rmse_frac": rmse / peak, "seat_pred": seat,
            "seat_true": ep.seat, "seat_err": seat_err, "partial_pred": partial, "partial_true": ep.partial}  # fmt: skip


MISS = 60.0  # frames: penalty of a missed / spurious seat


def loss(params, episodes) -> float:
    total = 0.0
    for ep in episodes:
        e = errors(params, ep)
        total += e["rmse_frac"] ** 2 * 100  # force: relative RMSE
        seat = MISS if e["seat_err"] is None else min(abs(e["seat_err"]), MISS)
        total += (seat / 10.0) ** 2
        if ep.partial is not None and e["partial_pred"] is not None:
            total += (min(abs(e["partial_pred"] - ep.partial), MISS) / 20.0) ** 2
    return total / len(episodes)


def main():
    episodes = load_episodes()
    fit = [episodes[e] for e in FIT]
    result = differential_evolution(loss, BOUNDS, args=(fit,), seed=0, maxiter=300, popsize=30, tol=1e-8, polish=False)
    params = result.x
    report = {"params": dict(zip(NAMES, map(float, params))), "loss": float(result.fun)}
    for name, group in (("fit", FIT), ("held_out", HELD_OUT), ("stress", STRESS)):
        report[name] = [errors(params, episodes[e]) for e in group]
    held = report["held_out"]
    ok_seat = sum(e["seat_err"] is not None and abs(e["seat_err"]) <= 10 for e in held)
    rmse_ok = all(e["rmse_frac"] <= 0.30 for e in held)
    report["kill_test"] = {"seat_within_10_frames": f"{ok_seat}/5", "all_rmse_le_30pct": rmse_ok,
                           "PASS": bool(ok_seat >= 4 and rmse_ok)}  # fmt: skip
    json.dump(report, open(OUT, "w"), indent=2)
    print(json.dumps(report["params"], indent=1))
    for name in ("fit", "held_out", "stress"):
        print(f"\n{name}:")
        print(pd.DataFrame(report[name]).round(2).to_string(index=False))
    print("\nkill test:", report["kill_test"])


if __name__ == "__main__":
    main()
