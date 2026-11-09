"""Fit the MuJoCo twin physics (twin_b/mj_physics.py) on the FIT episodes, with the same loss and the same registered
checks as the reduced reversible oracle (oracle_reversible.loss / criteria), so the two are comparable:

    python plug_twin/fit_mj_physics.py force  # stage 1: k_dome + contact onset on force RMSE -> out/mj_force.json
    python plug_twin/fit_mj_physics.py full   # stage 2: lip / snap params on the event loss -> out/mj_physics.json
    python plug_twin/fit_mj_physics.py loo    # stage 2 leave-one-out over the fit episodes -> out/mj_physics_loo.json

Two stages because the push force is a series spring (the plug's rubber body, k_dome) that hardly depends on whether
the lip has snapped, while a joint search over both got stuck (one DE run, 30 generations without improvement).

The held-out episodes are NOT evaluated here (that set has been used three times already; README).
Runs in ~/tools/splat_env (mujoco). Differential evolution, candidates in parallel over the CPU cores.
"""

import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

sys.path.insert(0, "plug_twin")
sys.path.insert(0, "plug_twin/twin_b")
import mj_physics as mj  # noqa: E402
import oracle_reduced as base  # noqa: E402

NAMES = ["k_lip", "mu_in", "sigma_in", "f_out", "d_pop", "bias_x", "bias_y", "rest_h"]
BOUNDS = [(0.5, 10.0), (0.0, 3.0), (0.0, 0.5), (0.5, 15.0), (0.1, 3.0), (-5.0, 5.0), (-5.0, 5.0), (2.5, 7.0)]
FORCE_NAMES = ["k_dome", "d_tip"]
FORCE_FILE = "plug_twin/out/mj_force.json"


def force_params():
    return json.load(open(FORCE_FILE))["params"] if os.path.exists(FORCE_FILE) else {}


def param_dict(x):
    """stage-2 vector -> full params: the stage-1 force params, with d_tip moved along with rest_h so the contact
    onset (fingertips on the resting dome) stays where stage 1 put it."""
    p = dict(zip(NAMES, map(float, x)))
    f = force_params()
    if f:
        p["k_dome"] = f["k_dome"]
        p["d_tip"] = f["d_tip"] + (p["rest_h"] - f["rest_h"])
    return p
FIT_SEEDS, CHECK_SEEDS = 3, 10
# pull of the seat frame towards the real one (oracle_reversible.loss uses 0.5; at 0.5 the MuJoCo fit seated the plug
# 1-3 frames after the first partial snap, sigma_in -> 0, while the real demos needed 70-215 more frames of pushing)
SEAT_PULL = float(os.environ.get("SEAT_PULL", 3.0))
import functools
print = functools.partial(print, flush=True)  # noqa: A001 (the log is a file)


def _load():
    frames = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{base.ROOT}/data/*/*.parquet")).sort_values("index")
    eps = base.load_episodes()
    for e, ep in frames.groupby("episode_index"):
        eps[int(e)].pose = np.stack(ep.robot_pose).astype(float)
        eps[int(e)].grip = np.stack(ep.gripper_state).reshape(len(ep), -1)[:, 0]
    return eps


EPISODES = _load()


def outcome(params, ep, seed):
    r = mj.simulate(ep.pose, ep.grip, seed=seed, params=param_dict(params))
    s = r["plug_state"]
    partial = next((t for t, k in r["events"] if k == "partial_snap"), None)
    seat = None
    if s[-1] == 2:
        seat = int(len(s) - np.argmax(s[::-1] != 2))  # the start of the final seated stretch
    pops = sum(k == "pop" for _, k in r["events"])
    return r["fz"], partial, seat, pops


def episode_rows(params, ep, seeds):
    rows, rmse = [], []
    after = slice(ep.release, None)
    for s in range(seeds):
        fz, partial, seat, pops = outcome(params, ep, 1000 + s)
        rows.append((partial, seat, pops))
        rmse.append(np.sqrt(np.mean((fz[after] - ep.fz[after]) ** 2)) / ep.fz[after].max())
    return rows, float(np.mean(rmse))


def loss_one(params, ep):
    """oracle_reversible.loss for one episode."""
    rows, rmse_frac = episode_rows(params, ep, FIT_SEEDS)
    real_first = ep.partial if ep.partial is not None else ep.seat - 50
    end, total = len(ep.z), 0.0
    for partial, seat, _ in rows:
        if seat is None:
            total += 4.0
        elif seat < real_first:
            total += 2.0 + (real_first - seat) / 100.0
        else:
            total += SEAT_PULL * abs(seat - ep.seat) / max(end - real_first, 1)
        if ep.partial is not None and seat is not None and (partial is None or partial > seat):
            total += 1.0
        if partial is not None and partial < real_first - 20:  # B knows the partial label: no early partial snaps
            total += 1.0 + (real_first - 20 - partial) / 100.0
    return total / len(rows) + 10 * rmse_frac**2


TRAIN = []


def loss(params):
    return float(np.mean([loss_one(params, EPISODES[e]) for e in TRAIN]))


def criteria(params, e):
    ep = EPISODES[e]
    rows, rmse_frac = episode_rows(params, ep, CHECK_SEEDS)
    real_first = ep.partial if ep.partial is not None else ep.seat - 50
    seated = [seat is not None for _, seat, _ in rows]
    too_easy = [seat is not None and seat < real_first for _, seat, _ in rows]
    order_ok = [seat is None or ep.partial is None or (partial is not None and partial <= seat)
                for partial, seat, _ in rows]  # fmt: skip
    seats = [seat for _, seat, _ in rows if seat is not None]
    return {
        "episode": e, "rmse_frac": rmse_frac, "p_seated": float(np.mean(seated)),
        "p_too_easy": float(np.mean(too_easy)), "p_order_ok": float(np.mean(order_ok)),
        "median_seat": float(np.median(seats)) if seats else None, "seat_true": ep.seat,
        "partial_true": ep.partial, "median_partial": float(np.median([r[0] for r in rows if r[0] is not None]))
        if any(r[0] is not None for r in rows) else None,
        "mean_pops": float(np.mean([r[2] for r in rows])),
        "pass_force": rmse_frac <= 0.30, "pass_seated": bool(np.mean(seated) > 0.5),
        "pass_not_too_easy": bool(np.mean(too_easy) <= 0.5), "pass_order": bool(np.mean(order_ok) > 0.5),
    }  # fmt: skip


def fit(train, maxiter, pool, x0=None):
    global TRAIN
    TRAIN = list(train)
    res = differential_evolution(loss, BOUNDS, seed=0, maxiter=maxiter, popsize=8, tol=1e-6, polish=False,
                                 workers=pool.map, updating="deferred", disp=True, x0=x0)  # fmt: skip
    return res.x, float(res.fun)


def _force_rmse(args):
    x, e = args
    ep = EPISODES[e]
    p = dict(mj.DEFAULT_PARAMS, **dict(zip(FORCE_NAMES, map(float, x))))
    r = mj.simulate(ep.pose, ep.grip, seed=1000, params=p)
    a = slice(ep.release, None)
    return float(np.sqrt(np.mean((r["fz"][a] - ep.fz[a]) ** 2)) / ep.fz[a].max())


def fit_force(pool):
    from scipy.optimize import minimize

    def obj(x):
        return float(np.mean(pool.map(_force_rmse, [(x, e) for e in base.FIT])))

    res = minimize(obj, [6.0, 24.5], method="Nelder-Mead", options={"xatol": 0.05, "fatol": 1e-4, "maxiter": 80})
    per_ep = pool.map(_force_rmse, [(res.x, e) for e in base.FIT])
    params = dict(zip(FORCE_NAMES, map(float, res.x)), rest_h=mj.DEFAULT_PARAMS["rest_h"])
    report = {"params": params, "mean_rmse_frac": float(res.fun), "per_episode": dict(zip(base.FIT, per_ep))}
    print(json.dumps(report))
    json.dump(report, open(FORCE_FILE, "w"), indent=2)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    maxiter = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    if mode == "force":
        with Pool(6) as pool:
            fit_force(pool)
    elif mode == "full":
        x0 = None
        if "warm" in sys.argv and os.path.exists("plug_twin/out/mj_physics.json"):  # continue from the last full fit
            x0 = [json.load(open("plug_twin/out/mj_physics.json"))["params"][n] for n in NAMES]
        with Pool(30, initializer=_set_train, initargs=(base.FIT,)) as pool:
            x, f = fit(base.FIT, maxiter, pool, x0)
            rows = pool.starmap(criteria, [(x, e) for e in base.FIT])
        report = {"params": param_dict(x), "loss": f, "fit": rows}
        print(pd.DataFrame(rows).round(2).to_string(index=False))
        json.dump(report, open("plug_twin/out/mj_physics.json", "w"), indent=2, default=str)
    else:
        rows = []
        for left_out in base.FIT:
            train = [e for e in base.FIT if e != left_out]
            with Pool(30, initializer=_set_train, initargs=(train,)) as pool:
                x, f = fit(train, maxiter, pool)
                row = criteria(x, left_out)
            row["params"] = param_dict(x)
            rows.append(row)
            print(json.dumps(row, default=str), flush=True)
        summary = {c: f"{sum(r[c] for r in rows)}/6" for c in ("pass_force", "pass_seated", "pass_not_too_easy",
                                                             "pass_order")}  # fmt: skip
        print("LOO", summary)
        json.dump({"loo": rows, "summary": summary}, open("plug_twin/out/mj_physics_loo.json", "w"), indent=2,
                  default=str)  # fmt: skip


def _set_train(train):
    global TRAIN
    TRAIN = list(train)


if __name__ == "__main__":
    main()
