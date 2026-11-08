"""M1 (re-registered) final structure, chosen by LOO on the fit episodes (oracle_reversible_loo.py): the reversible
oracle with the plug centre = registered hole xy (B2) + a fitted correction in +-5 mm. Fitted on the 6 fit episodes
with the full budget, evaluated ONCE on the held-out episodes."""

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

sys.path.insert(0, "plug_twin")
import oracle_reduced as base  # noqa: E402
import oracle_reversible as rv  # noqa: E402
import oracle_variants as var  # noqa: E402


def main():
    episodes = base.load_episodes()
    var.add_tilt(episodes)
    reg = json.load(open("plug_twin/out/hole_register.json"))
    for e, ep in episodes.items():
        ep.hole_offset = np.array(reg[str(e)]["corrected_centre"][:2]) * 1000 - ep.xy[ep.release]
    bounds = list(rv.BOUNDS)
    bounds[3], bounds[4] = (-5.0, 5.0), (-5.0, 5.0)

    def shift(params, ep):
        p = np.array(params, float)
        p[3] += ep.hole_offset[0]
        p[4] += ep.hole_offset[1]
        return p

    fit_eps = [episodes[e] for e in base.FIT]
    params = differential_evolution(lambda q: np.mean([rv.loss(shift(q, ep), [ep]) for ep in fit_eps]), bounds,
                                    seed=0, maxiter=150, popsize=20, tol=1e-8, polish=False).x  # fmt: skip
    report = {
        "structure": "reversible, plug centre = registered hole",
        "params": dict(zip(rv.NAMES, map(float, params))),
    }
    for group, eps in (("fit", base.FIT), ("held_out", base.HELD_OUT), ("stress", base.STRESS)):
        report[group] = [rv.criteria(shift(params, episodes[e]), episodes[e]) for e in eps]
        print(f"\n{group}:\n" + pd.DataFrame(report[group]).round(2).to_string(index=False))
    held = report["held_out"]
    counts = {
        c: int(sum(r[c] for r in held)) for c in ("pass_force", "pass_seated", "pass_not_too_easy", "pass_order")
    }
    passed = counts["pass_force"] == 5 and all(
        counts[c] >= 4 for c in ("pass_seated", "pass_not_too_easy", "pass_order")
    )
    report["verdict"] = {**{c: f"{n}/5" for c, n in counts.items()}, "PASS": bool(passed)}
    print("\nM1 (re-registered) FINAL verdict:", report["verdict"])
    json.dump(report, open("plug_twin/out/final_reversible.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
