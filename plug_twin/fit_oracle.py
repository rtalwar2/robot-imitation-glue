"""M1 oracle kill test: fit the quasi-static plug model (plug_model.py) with EVERYTHING (incl. scene-camera seat
labels) on the fit demos and test on held-out ones.

Pre-registered (2026-11-07, before running):
  fit demos 0 2 4 6 8 10; held-out 1 3 5 9 11; ep7 (dropped plug, recovered) = stress case, reported separately.
  KILL if on the held-out demos: Fz RMSE > 30% of that demo's peak push force on more than 1/5, or the seat frame
  is off by more than 10 frames on more than 1/5.
"""

import json
import sys

from plug_model import BOUNDS, PARAMS, load_episodes, metrics
from scipy.optimize import differential_evolution

ROOT = "datasets/plugs_big_round_black_2026-11-06_sensors_light"
LABELS = "outputs/plugs/seat_labels/seat_labels.json"
FIT, HELD, STRESS = [0, 2, 4, 6, 8, 10], [1, 3, 5, 9, 11], [7]
SEAT_WEIGHT = 0.02  # loss per frame of seat error (10 frames ~ 0.2 relative RMSE)
SEAT_CAP = 50


def params(x):
    return dict(zip(PARAMS, x))


def loss(x, episodes):
    p = params(x)
    total = 0.0
    for ep in episodes:
        m = metrics(ep, p)
        total += m["rmse_rel"] + SEAT_WEIGHT * min(m.get("seat_err", 0), SEAT_CAP)
    return total / len(episodes)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    eps = {e.index: e for e in load_episodes(ROOT, LABELS)}
    fit = [eps[i] for i in FIT]
    result = differential_evolution(loss, [BOUNDS[k] for k in PARAMS], args=(fit,), seed=seed, maxiter=200,
                                    popsize=20, tol=1e-6, polish=True, workers=-1, updating="deferred")  # fmt: skip
    p = params(result.x)
    report = {"seed": seed, "loss": float(result.fun), "params": p, "fit": [], "held": [], "stress": []}
    for name, ids in (("fit", FIT), ("held", HELD), ("stress", STRESS)):
        for i in ids:
            report[name].append(metrics(eps[i], p))
    held = report["held"]
    bad_force = sum(m["rmse_rel"] > 0.30 for m in held)
    bad_seat = sum(m.get("seat_err", 99) > 10 for m in held)
    report["verdict"] = {"held_bad_force": bad_force, "held_bad_seat": bad_seat,
                         "KILL": bool(bad_force > 1 or bad_seat > 1)}  # fmt: skip
    json.dump(report, open(f"plug_twin/out/oracle_seed{seed}.json", "w"), indent=2, default=float)
    print(json.dumps({k: report[k] for k in ("loss", "params", "verdict")}, indent=1, default=float))
    for name in ("fit", "held", "stress"):
        for m in report[name]:
            print(
                f"{name:6s} ep{m['episode']:2d} rmse {m['fz_rmse']:5.1f} N ({m['rmse_rel']:.2f} of peak "
                f"{m['fz_peak']:5.1f}) seat pred {m['seat_pred']} true {m['seat_true']}"
            )


if __name__ == "__main__":
    main()
