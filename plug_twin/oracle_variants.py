"""M1a: oracle STRUCTURE variants compared by leave-one-out CV on the fit episodes ONLY (README protocol).

Each variant extends oracle_reduced's model; the score is the LOO seat-frame error and force RMSE on the left-out fit
episode. The held-out episodes are not touched here.
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

sys.path.insert(0, "plug_twin")
import oracle_reduced as base  # noqa: E402

OUT = "plug_twin/out/oracle_variants.json"


def make_simulate(recentre=False, tilt=False, fatigue=False):
    names = list(base.NAMES)
    bounds = list(base.BOUNDS)
    if recentre:
        names += ["seat_bias_x", "seat_bias_y"]  # after the first snap the plug centres on the hole: a 2nd centre
        bounds += [(-25.0, 25.0), (-25.0, 25.0)]
    if tilt:
        names += ["tilt_lever"]  # mm of lateral lever per degree of TCP tilt from vertical
        bounds += [(-5.0, 5.0)]
    if fatigue:
        names += ["fatigue_Ns"]  # thresholds fall as exp(-cumulative push impulse / W0)
        bounds += [(50.0, 5000.0)]

    def simulate(params, ep):
        p = dict(zip(names, params))
        force = p["k"] * np.clip(p["z_c"] - ep.z, 0.0, None)
        force[: ep.release] = 0.0
        centre = ep.xy[ep.release] + (p["bias_x"], p["bias_y"])
        snapped = np.zeros(base.N_SEG, dtype=bool)
        partial = seat = None
        impulse = 0.0
        for t in range(ep.release, len(ep.z)):
            if force[t] <= 0:
                continue
            impulse += force[t] * 0.1
            c = centre
            if recentre and snapped.any():
                c = ep.xy[ep.release] + (p["seat_bias_x"], p["seat_bias_y"])
            d = ep.xy[t] - c
            if tilt:
                d = d + p["tilt_lever"] * ep.tilt[t]
            threshold = p["f_snap"] * (np.exp(-impulse / p["fatigue_Ns"]) if fatigue else 1.0)
            share = force[t] / base.N_SEG * np.clip(1.0 + p["lam"] * (base.U @ d) / base.R_HOLE, 0.0, None)
            snapped |= share > threshold
            if partial is None and snapped.any():
                partial = t
            if snapped.all():
                seat = t
                break
        return force, partial, seat

    return names, bounds, simulate


def add_tilt(episodes):
    """TCP tilt from vertical (deg) as an xy vector: the projected tool z axis, for the tilt-lever variant."""
    import glob

    frames = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{base.ROOT}/data/*/*.parquet")).sort_values("index")
    from scipy.spatial.transform import Rotation

    for e, ep in frames.groupby("episode_index"):
        pose = np.stack(ep.robot_pose).astype(np.float64)
        z_axis = Rotation.from_euler("xyz", pose[:, 3:6]).as_matrix()[:, :, 2]  # gripper points down: z ~ (0,0,-1)
        episodes[int(e)].tilt = np.degrees(z_axis[:, :2])


def fit(simulate, bounds, episodes, seed=0):
    def loss(params):
        total = 0.0
        for ep in episodes:
            force, partial, seat = simulate(params, ep)
            after = slice(ep.release, None)
            rmse = np.sqrt(np.mean((force[after] - ep.fz[after]) ** 2)) / ep.fz[after].max()
            s = base.MISS if (seat is None or ep.seat is None) else min(abs(seat - ep.seat), base.MISS)
            total += rmse**2 * 100 + (s / 10.0) ** 2
            if ep.partial is not None and partial is not None:
                total += (min(abs(partial - ep.partial), base.MISS) / 20.0) ** 2
        return total / len(episodes)

    return differential_evolution(loss, bounds, seed=seed, maxiter=120, popsize=20, tol=1e-8, polish=False).x


def main():
    episodes = base.load_episodes()
    add_tilt(episodes)
    variants = {
        "v1_base": {}, "v2_recentre": {"recentre": True}, "v3_tilt": {"tilt": True}, "v4_fatigue": {"fatigue": True},
        "v5_recentre_fatigue": {"recentre": True, "fatigue": True},
        "v6_all": {"recentre": True, "tilt": True, "fatigue": True},
    }  # fmt: skip
    report = {}
    for name, flags in variants.items():
        names, bounds, simulate = make_simulate(**flags)
        rows = []
        for left_out in base.FIT:
            train = [episodes[e] for e in base.FIT if e != left_out]
            params = fit(simulate, bounds, train)
            ep = episodes[left_out]
            force, partial, seat = simulate(params, ep)
            after = slice(ep.release, None)
            rows.append({"left_out": left_out, "seat_err": None if seat is None else int(seat - ep.seat),
                         "rmse_frac": float(np.sqrt(np.mean((force[after] - ep.fz[after]) ** 2)) / ep.fz[after].max())})  # fmt: skip
        within = sum(r["seat_err"] is not None and abs(r["seat_err"]) <= 10 for r in rows)
        report[name] = {"rows": rows, "seat_within_10": within, "n": len(rows),
                        "median_rmse_frac": float(np.median([r["rmse_frac"] for r in rows]))}  # fmt: skip
        print(f"{name}: LOO seat within 10 frames {within}/{len(rows)}, rmse {report[name]['median_rmse_frac']:.2f}, "
              f"errors {[r['seat_err'] for r in rows]}", flush=True)  # fmt: skip
        json.dump(report, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
