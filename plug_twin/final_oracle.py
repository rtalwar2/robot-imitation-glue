"""M1 verdict: the single final oracle (best LOO structure on the fit episodes, v3_tilt) fitted on all 6 fit episodes
and evaluated ONCE on the held-out episodes (README protocol)."""

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

sys.path.insert(0, "plug_twin")
import oracle_reduced as base  # noqa: E402
import oracle_variants as var  # noqa: E402


def main():
    episodes = base.load_episodes()
    var.add_tilt(episodes)
    names, bounds, simulate = var.make_simulate(tilt=True)
    fit_eps = [episodes[e] for e in base.FIT]

    def loss(params):
        total = 0.0
        for ep in fit_eps:
            force, partial, seat = simulate(params, ep)
            after = slice(ep.release, None)
            rmse = np.sqrt(np.mean((force[after] - ep.fz[after]) ** 2)) / ep.fz[after].max()
            s = base.MISS if (seat is None or ep.seat is None) else min(abs(seat - ep.seat), base.MISS)
            total += rmse**2 * 100 + (s / 10.0) ** 2
            if ep.partial is not None and partial is not None:
                total += (min(abs(partial - ep.partial), base.MISS) / 20.0) ** 2
        return total / len(fit_eps)

    params = differential_evolution(loss, bounds, seed=0, maxiter=300, popsize=30, tol=1e-8, polish=False).x
    report = {"structure": "v3_tilt", "params": dict(zip(names, map(float, params)))}
    for group, eps in (("fit", base.FIT), ("held_out", base.HELD_OUT), ("stress", base.STRESS)):
        rows = []
        for e in eps:
            ep = episodes[e]
            force, partial, seat = simulate(params, ep)
            after = slice(ep.release, None)
            rows.append({"episode": e, "rmse_frac": float(np.sqrt(np.mean((force[after] - ep.fz[after]) ** 2)) / ep.fz[after].max()),
                         "seat_pred": seat, "seat_true": ep.seat, "seat_err": None if seat is None else int(seat - ep.seat),
                         "partial_pred": partial, "partial_true": ep.partial})  # fmt: skip
        report[group] = rows
        print(f"\n{group}:\n" + pd.DataFrame(rows).round(2).to_string(index=False))
    held = report["held_out"]
    within = sum(r["seat_err"] is not None and abs(r["seat_err"]) <= 10 for r in held)
    rmse_ok = all(r["rmse_frac"] <= 0.30 for r in held)
    report["verdict"] = {
        "seat_within_10": f"{within}/5",
        "rmse_all_le_30pct": rmse_ok,
        "PASS": within >= 4 and rmse_ok,
    }
    print("\nM1 verdict:", report["verdict"], "\nparams:", {k: round(v, 3) for k, v in report["params"].items()})
    json.dump(report, open("plug_twin/out/final_oracle.json", "w"), indent=2)


if __name__ == "__main__":
    main()
