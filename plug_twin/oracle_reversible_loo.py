"""LOO on the FIT episodes only: does the plug centre from the registered hole (B2) beat release-point + offset?

centre "release": release xy + (bias_x, bias_y) in +-25 mm (the reversible oracle as fitted)
centre "hole":    registered hole xy (hole_register.json, from the first wrist frame) + (bias_x, bias_y) in +-5 mm
Score per left-out episode: the registered checks (seated at the end, not too easy, order) on 20 seeds + force.
The held-out episodes are not touched.
"""

import json
import sys

import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, "plug_twin")
import oracle_reduced as base  # noqa: E402
import oracle_reversible as rv  # noqa: E402
import oracle_variants as var  # noqa: E402

OUT = "plug_twin/out/oracle_reversible_loo.json"


def main():
    episodes = base.load_episodes()
    var.add_tilt(episodes)
    reg = json.load(open("plug_twin/out/hole_register.json"))
    report = {}
    for mode in ("release", "hole"):
        bounds = list(rv.BOUNDS)
        if mode == "hole":
            for e, ep in episodes.items():  # plug centre = registered hole xy: express it as a release-point offset
                ep.hole_offset = np.array(reg[str(e)]["corrected_centre"][:2]) * 1000 - ep.xy[ep.release]
            bounds[3], bounds[4] = (-5.0, 5.0), (-5.0, 5.0)
        rows = []
        for left_out in base.FIT:
            train = [episodes[e] for e in base.FIT if e != left_out]

            def shift(params, ep):
                p = np.array(params, float)
                if mode == "hole":
                    p[3] += ep.hole_offset[0]
                    p[4] += ep.hole_offset[1]
                return p

            def loss(params):
                return np.mean([rv.loss(shift(params, ep), [ep]) for ep in train])

            fit = differential_evolution(loss, bounds, seed=0, maxiter=60, popsize=12, tol=1e-8, polish=False).x
            ep = episodes[left_out]
            c = rv.criteria(shift(fit, ep), ep)
            rows.append({k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in c.items()})
            print(
                mode,
                "left out",
                left_out,
                {k: c[k] for k in ("p_seated", "p_too_easy", "rmse_frac", "median_seat", "seat_true")},
                flush=True,
            )
        report[mode] = {
            "rows": rows,
            "seated": sum(r["pass_seated"] for r in rows),
            "not_too_easy": sum(r["pass_not_too_easy"] for r in rows),
        }
        print(
            mode,
            "LOO: ends seated",
            report[mode]["seated"],
            "/6, not too easy",
            report[mode]["not_too_easy"],
            "/6",
            flush=True,
        )
        json.dump(report, open(OUT, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
