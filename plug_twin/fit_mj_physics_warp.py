"""Leave-one-out of the stage-2 MuJoCo fit (fit_mj_physics.py) on the GPU (twin_b/mj_warp_batch.py, MuJoCo Warp).

The 6 folds (each leaves one FIT episode out) run in lockstep: one differential-evolution generation of every fold
(population x 5 training episodes x FIT_SEEDS seeds, ~5800 rollouts) is ONE batch of GPU worlds. Same parameters,
bounds and loss as the CPU fit (fit_mj_physics.loss_one, SEAT_PULL from the environment); DE = best1bin with
dither (0.5, 1), crossover 0.7, Latin-hypercube init (scipy's defaults), deferred updating. Checkpoint every
generation (out/mj_loo_warp_state.npz; rerun to resume). At the end each fold's best parameters are scored on its
left-out episode with the CPU reference (fit_mj_physics.criteria, 10 seeds) -> out/mj_physics_loo.json.

    python plug_twin/fit_mj_physics_warp.py [generations=60]      (~/tools/splat_env, GPU)
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "plug_twin")
sys.path.insert(0, "plug_twin/twin_b")
import fit_mj_physics as F  # noqa: E402
import mj_warp_batch as B  # noqa: E402

STATE = "plug_twin/out/mj_loo_warp_state.npz"
OUT = "plug_twin/out/mj_physics_loo.json"
POPSIZE = 8  # x number of parameters, as the CPU fit
LO, HI = np.array(F.BOUNDS).T


def episode_loss(ep, rows, rmse_frac):
    """fit_mj_physics.loss_one from precomputed outcomes."""
    real_first = ep.partial if ep.partial is not None else ep.seat - 50
    end, total = len(ep.z), 0.0
    for partial, seat in rows:
        if seat is None:
            total += 4.0
        elif seat < real_first:
            total += 2.0 + (real_first - seat) / 100.0
        else:
            total += F.SEAT_PULL * abs(seat - ep.seat) / max(end - real_first, 1)
        if ep.partial is not None and seat is not None and (partial is None or partial > seat):
            total += 1.0
        if partial is not None and partial < real_first - 20:
            total += 1.0 + (real_first - 20 - partial) / 100.0
    return total / len(rows) + 10 * rmse_frac**2


def evaluate(pops, trains):
    """pops: per fold (N, D) in [0, 1]; returns per fold (N,) losses -- one GPU batch for everything."""
    worlds, index = [], []
    for f, (X, train) in enumerate(zip(pops, trains)):
        for c, u in enumerate(X):
            p = F.param_dict(LO + u * (HI - LO))
            for e in train:
                ep = F.EPISODES[e]
                for s in range(F.FIT_SEEDS):
                    worlds.append(dict(pose=ep.pose, grip=ep.grip, params=p, seed=1000 + s))
                    index.append((f, c, e))
    r = B.run_batch(worlds)
    nefc = int(B.mjw.OverflowType.NEFC)
    if (r["overflow"] & nefc).any():  # constraints dropped in some world: its physics is wrong, never trust it
        print(f"WARNING: constraint overflow in {int(((r['overflow'] & nefc) > 0).sum())} worlds", flush=True)
    bad = (r["overflow"] & nefc) > 0
    groups = {}
    for w, (f, c, e) in enumerate(index):
        ep = F.EPISODES[e]
        n = len(ep.z)
        after = slice(ep.release, n)
        rmse = np.sqrt(np.mean((r["fz"][w, after] - ep.fz[after]) ** 2)) / ep.fz[after].max()
        if bad[w]:
            rmse = 10.0  # a world with dropped constraints counts as a failed rollout
        partial = int(r["partial"][w]) if r["partial"][w] >= 0 else None
        seat = int(r["seat_start"][w]) if r["seated_end"][w] else None
        g = groups.setdefault((f, c, e), ([], []))
        g[0].append((partial, seat))
        g[1].append(rmse)
    losses = [np.zeros(len(X)) for X in pops]
    for (f, c, e), (rows, rmses) in groups.items():
        losses[f][c] += episode_loss(F.EPISODES[e], rows, float(np.mean(rmses))) / len(trains[f])
    return losses


def lhs(n, d, rng):
    u = (rng.permuted(np.tile(np.arange(n), (d, 1)), axis=1).T + rng.random((n, d))) / n
    return u


def main():
    gens = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    folds = list(F.base.FIT)
    trains = [[e for e in F.base.FIT if e != lo] for lo in folds]
    D = len(F.NAMES)
    N = POPSIZE * D
    rng = np.random.default_rng(0)
    if os.path.exists(STATE):
        z = np.load(STATE)
        pops, energies, start = list(z["pops"]), list(z["energies"]), int(z["gen"])
        rng = np.random.default_rng(1000 + start)
        print(f"resumed at generation {start}", flush=True)
    else:
        pops = [lhs(N, D, rng) for _ in folds]
        t = time.time()
        energies = evaluate(pops, trains)
        print(f"init: {time.time() - t:.0f}s, best per fold {[round(float(e.min()), 3) for e in energies]}", flush=True)
        start = 0
    for gen in range(start, gens):
        t = time.time()
        trials = []
        for X, E in zip(pops, energies):
            best = X[np.argmin(E)]
            Fm = rng.uniform(0.5, 1.0)
            T = np.empty_like(X)
            for i in range(N):
                r1, r2 = rng.choice([j for j in range(N) if j != i], 2, replace=False)
                mutant = np.clip(best + Fm * (X[r1] - X[r2]), 0.0, 1.0)
                cross = rng.random(D) < 0.7
                cross[rng.integers(D)] = True
                T[i] = np.where(cross, mutant, X[i])
            trials.append(T)
        new = evaluate(trials, trains)
        for f in range(len(folds)):
            better = new[f] < energies[f]
            pops[f][better] = trials[f][better]
            energies[f][better] = new[f][better]
        np.savez(STATE, pops=np.stack(pops), energies=np.stack(energies), gen=gen + 1)
        print(f"gen {gen + 1}: {time.time() - t:.0f}s, best per fold {[round(float(e.min()), 3) for e in energies]}",
              flush=True)  # fmt: skip
    rows = []
    for f, lo in enumerate(folds):
        x = LO + pops[f][np.argmin(energies[f])] * (HI - LO)
        row = F.criteria(x, lo)
        row["params"] = F.param_dict(x)
        row["train_loss"] = float(energies[f].min())
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
    summary = {c: f"{sum(bool(r[c]) for r in rows)}/6" for c in ("pass_force", "pass_seated", "pass_not_too_easy",
                                                                 "pass_order")}  # fmt: skip
    print("LOO", summary, flush=True)
    json.dump({"loo": rows, "summary": summary, "seat_pull": F.SEAT_PULL, "generations": gens}, open(OUT, "w"),
              indent=2, default=str)  # fmt: skip


if __name__ == "__main__":
    main()
