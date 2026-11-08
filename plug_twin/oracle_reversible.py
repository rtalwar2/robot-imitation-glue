"""M1 (re-registered 2026-11-08): the REVERSIBLE stochastic oracle of the plug insertion, driven by the measured TCP.

force:   Fz = k * max(0, z_c - z_tcp)                    (plug + sheet compliance; the UR is rigid in contact)
lever:   segment i of N lip segments carries F_i = F/N * (1 + lam * (d . u_i) / R), d = TCP xy (+ tilt lever) - plug
         centre (gripper xy at the release + a bias)
snap in: an OUT segment goes through when F_i > its threshold; thresholds are drawn per episode and segment from a
         lognormal (mu, sigma): some pushes do nothing
pop out: an IN segment comes back out (a) when its side is lifted (1 + lam * ... < 0) while F > f_rock (the plug
         rocks over), or (b) at each unloading (F back to 0) with probability p_pop * (1 - fraction in) while not
         fully seated. Seated (all in) is stable.

The criterion (README, written before this fit) is evaluated on the MAJORITY outcome over SEEDS draws. The fit uses
common random numbers (the same seeds for every parameter vector), so the objective is deterministic.
usage: python plug_twin/oracle_reversible.py
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

sys.path.insert(0, "plug_twin")
import oracle_reduced as base  # noqa: E402
import oracle_variants as var  # noqa: E402

OUT = "plug_twin/out/oracle_reversible.json"
SEEDS = 20
NAMES = ["k", "z_c", "lam", "bias_x", "bias_y", "tilt_lever", "mu_in", "sigma_in", "f_rock", "p_pop"]
BOUNDS = [(1.0, 15.0), (85.0, 96.0), (0.0, 5.0), (-25.0, 25.0), (-25.0, 25.0), (-5.0, 5.0),
          (np.log(1.0), np.log(25.0)), (0.0, 1.0), (1.0, 100.0), (0.0, 1.0)]  # fmt: skip


def simulate(params, ep, rng: np.random.Generator):
    """(force (T,), partial frame or None, seat frame or None, n_popbacks)."""
    p = dict(zip(NAMES, params))
    force = p["k"] * np.clip(p["z_c"] - ep.z, 0.0, None)
    force[: ep.release] = 0.0
    centre = ep.xy[ep.release] + (p["bias_x"], p["bias_y"])
    thresholds = np.exp(rng.normal(p["mu_in"], p["sigma_in"], base.N_SEG))
    unload_draws = rng.random(4096)  # one per unloading event, consumed in order (common random numbers)
    inside = np.zeros(base.N_SEG, dtype=bool)
    partial = seat = None
    popbacks, n_unload, loaded = 0, 0, False
    for t in range(ep.release, len(ep.z)):
        f = force[t]
        if f <= 0:
            if loaded and inside.any():
                if unload_draws[n_unload % len(unload_draws)] < p["p_pop"] * (1.0 - inside.mean()):
                    popbacks += int(inside.sum())
                    inside[:] = False
                n_unload += 1
            loaded = False
            continue
        loaded = True
        d = ep.xy[t] - centre + p["tilt_lever"] * ep.tilt[t]
        lever = 1.0 + p["lam"] * (base.U @ d) / base.R_HOLE
        share = f / base.N_SEG * np.clip(lever, 0.0, None)
        rocked = inside & (lever < 0) & (f > p["f_rock"])
        popbacks += int(rocked.sum())
        inside &= ~rocked
        inside |= share > thresholds
        if partial is None and inside.any():
            partial = t
        if inside.all():
            seat = t
            break
    return force, partial, seat, popbacks


def episode_outcomes(params, ep, seeds=SEEDS):
    rows = []
    for s in range(seeds):
        force, partial, seat, popbacks = simulate(params, ep, np.random.default_rng(1000 + s))
        rows.append((partial, seat, popbacks))
    after = slice(ep.release, None)
    force = simulate(params, ep, np.random.default_rng(1000))[0]  # deterministic part
    rmse_frac = float(np.sqrt(np.mean((force[after] - ep.fz[after]) ** 2)) / ep.fz[after].max())
    return rows, rmse_frac


def criteria(params, ep, seeds=SEEDS) -> dict:
    """The four registered checks on the majority outcome over the seeds."""
    rows, rmse_frac = episode_outcomes(params, ep, seeds)
    real_first = ep.partial if ep.partial is not None else ep.seat - 50
    seated = [seat is not None for _, seat, _ in rows]
    too_easy = [seat is not None and seat < real_first for _, seat, _ in rows]
    order_ok = [seat is None or ep.partial is None or (partial is not None and partial < seat) or partial == seat
                for partial, seat, _ in rows]  # fmt: skip
    seats = [seat for _, seat, _ in rows if seat is not None]
    return {
        "episode": ep.index, "rmse_frac": rmse_frac, "p_seated": float(np.mean(seated)),
        "p_too_easy": float(np.mean(too_easy)), "p_order_ok": float(np.mean(order_ok)),
        "median_seat": float(np.median(seats)) if seats else None, "seat_true": ep.seat,
        "mean_popbacks": float(np.mean([r[2] for r in rows])),
        "pass_force": rmse_frac <= 0.30, "pass_seated": np.mean(seated) > 0.5,
        "pass_not_too_easy": np.mean(too_easy) <= 0.5, "pass_order": np.mean(order_ok) > 0.5,
    }  # fmt: skip


def loss(params, episodes) -> float:
    """Smooth version of the criteria on the fit episodes (common random numbers): seated by the end, not before the
    real first partial insertion, partial before seated, and the force profile."""
    total = 0.0
    for ep in episodes:
        rows, rmse_frac = episode_outcomes(params, ep, seeds=8)
        real_first = ep.partial if ep.partial is not None else ep.seat - 50
        end = len(ep.z)
        episode_loss = 0.0
        for partial, seat, _ in rows:
            if seat is None:
                episode_loss += 4.0  # not seated by the end of a demo that did seat
            elif seat < real_first:
                episode_loss += 2.0 + (real_first - seat) / 100.0  # too easy
            else:
                episode_loss += 0.5 * abs(seat - ep.seat) / max(end - real_first, 1)  # mild pull to the real window
            if ep.partial is not None and seat is not None and (partial is None or partial > seat):
                episode_loss += 1.0
        total += episode_loss / len(rows) + 10 * rmse_frac**2
    return total / len(episodes)


def main():
    episodes = base.load_episodes()
    var.add_tilt(episodes)
    fit_eps = [episodes[e] for e in base.FIT]
    result = differential_evolution(loss, BOUNDS, args=(fit_eps,), seed=0, maxiter=150, popsize=20, tol=1e-8,
                                    polish=False, workers=1)  # fmt: skip
    params = result.x
    report = {"structure": "reversible stochastic v2", "params": dict(zip(NAMES, map(float, params))),
              "loss": float(result.fun), "seeds": SEEDS}  # fmt: skip
    for group, eps in (("fit", base.FIT), ("held_out", base.HELD_OUT), ("stress", base.STRESS)):
        report[group] = [criteria(params, episodes[e]) for e in eps]
        print(f"\n{group}:\n" + pd.DataFrame(report[group]).round(2).to_string(index=False))
    held = report["held_out"]
    counts = {
        c: int(sum(r[c] for r in held)) for c in ("pass_force", "pass_seated", "pass_not_too_easy", "pass_order")
    }
    verdict = all(counts[c] == 5 for c in ("pass_force",)) and all(
        counts[c] >= 4 for c in ("pass_seated", "pass_not_too_easy", "pass_order")
    )
    report["verdict"] = {**{c: f"{n}/5" for c, n in counts.items()}, "PASS": bool(verdict)}
    print("\nM1 (re-registered) verdict:", report["verdict"])
    print("params:", {k: round(v, 3) for k, v in report["params"].items()})
    json.dump(report, open(OUT, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
