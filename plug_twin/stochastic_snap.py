"""M1-S (pre-registered in README, 2026-11-10): the stochastic snap-fit model, judged on distributional calibration.

The reversible lip of oracle_reversible (8 segments around the hole, off-centre lever lam + tilt lever, rock-over pop
f_rock, pop at unloading p_pop), driven by the measured TCP, with
- the plug centre = the registered hole (B2, from the first wrist frame) + a fitted correction in +-5 mm;
- the segment thresholds REDRAWN at every push (lognormal mu_in, sigma_in >= SIGMA_MIN): the same push can seat or not;
- a fit by maximum likelihood of the push-level outcomes (state at the end of each push, from the seat labels), via a
  particle filter over the pushes (K particles, resampled to the real state after each push).
A push = a run of real Fz > PUSH_N after the release; its outcome = the real state just before the next push starts
(so pop-backs during the unloading count). The force part (k, z_c) is fitted first, by RMSE, and then kept.

Baseline: a constant per-push hazard (transition frequencies 0->1, 0->2, 1->2, 1->0 over the fit pushes).

    uv run --frozen python plug_twin/stochastic_snap.py loo [lip|h1|h2]     # fit episodes only (LOO), no held-out
    uv run --frozen python plug_twin/stochastic_snap.py final <structure>  # fit on all 6, ONE held-out evaluation
outputs: out/stochastic_snap_loo_<structure>.json, out/stochastic_snap_final.json
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

sys.path.insert(0, "plug_twin")
import oracle_reduced as base  # noqa: E402
import oracle_variants as var  # noqa: E402

K = 256
PUSH_N = 5.0
SIGMA_MIN = 0.05
NAMES = ["lam", "bias_x", "bias_y", "tilt_lever", "mu_in", "sigma_in", "f_rock", "p_pop"]
BOUNDS = [(0.0, 5.0), (-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0), (np.log(1.0), np.log(25.0)), (SIGMA_MIN, 1.5),
          (1.0, 100.0), (0.0, 1.0)]  # fmt: skip
FORCE_BOUNDS = [(1.0, 15.0), (85.0, 96.0)]


def load():
    episodes = base.load_episodes()
    var.add_tilt(episodes)
    reg = json.load(open("plug_twin/out/hole_register.json"))
    for e, ep in episodes.items():
        ep.hole = np.array(reg[str(e)]["corrected_centre"][:2]) * 1000
        ep.state = np.zeros(len(ep.z), int)
        if ep.partial is not None:
            ep.state[ep.partial :] = 1
        if ep.seat is not None:
            ep.state[ep.seat :] = 2
        on = np.r_[False, ep.fz[ep.release :] > PUSH_N, False].astype(int)
        starts = np.flatnonzero(np.diff(on) == 1) + ep.release
        ends = np.flatnonzero(np.diff(on) == -1) + ep.release
        keep = [(s, e) for s, e in zip(starts, ends) if e - s >= 2]  # a push lasts >= 0.2 s
        merged = []
        for s, e in keep:  # gaps < 3 frames are one push
            if merged and s - merged[-1][1] < 3:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
        ep.pushes = merged
        # each push's window runs until the next push starts (the unloading belongs to it)
        bounds = [s for s, _ in merged] + [len(ep.z)]
        ep.windows = [(bounds[i], bounds[i + 1]) for i in range(len(merged))]
        ep.outcomes = [int(ep.state[b - 1]) for _, b in ep.windows]
    return episodes


def fit_force(episodes):
    def loss(q):
        k, z_c = q
        return np.mean([np.mean((k * np.clip(z_c - ep.z[ep.release :], 0, None) - ep.fz[ep.release :]) ** 2)
                        for ep in episodes])  # fmt: skip

    return differential_evolution(loss, FORCE_BOUNDS, seed=0, tol=1e-10).x


class Lip:
    """K particles of the lip in one episode; step through a window of frames."""

    def __init__(self, params, force_params, ep, rng):
        self.p = dict(zip(NAMES, params))
        k, z_c = force_params
        self.force = k * np.clip(z_c - ep.z, 0.0, None)
        self.force[: ep.release] = 0.0
        self.ep, self.rng = ep, rng
        self.centre = ep.hole + (self.p["bias_x"], self.p["bias_y"])
        self.inside = np.zeros((K, base.N_SEG), bool)
        self.loaded = False
        self.thr = None
        self.events = [[] for _ in range(K)]

    def state(self):
        return np.where(self.inside.all(1), 2, np.where(self.inside.any(1), 1, 0))

    def run(self, t0, t1):
        p, ep = self.p, self.ep
        for t in range(t0, t1):
            f = self.force[t]
            if f <= 0:
                if self.loaded:
                    seated = self.inside.all(1)
                    frac = self.inside.mean(1)
                    pop = (self.rng.random(K) < p["p_pop"] * (1 - frac)) & ~seated & self.inside.any(1)
                    self.inside[pop] = False
                self.loaded = False
                continue
            if not self.loaded:  # a new loading: fresh thresholds for every particle and segment
                self.thr = np.exp(self.rng.normal(p["mu_in"], p["sigma_in"], (K, base.N_SEG)))
            self.loaded = True
            d = ep.xy[t] - self.centre + p["tilt_lever"] * ep.tilt[t]
            lever = 1.0 + p["lam"] * (base.U @ d) / base.R_HOLE
            share = f / base.N_SEG * np.clip(lever, 0.0, None)
            seated = self.inside.all(1, keepdims=True)
            rocked = self.inside & (lever < 0) & (f > p["f_rock"]) & ~seated
            self.inside &= ~rocked
            self.inside |= share > self.thr

    def resample_to(self, real_state):
        """keep the particles in the real state (resampled to K); returns the fraction that were."""
        match = self.state() == real_state
        frac = match.mean()
        if match.any():
            idx = self.rng.choice(np.flatnonzero(match), K)
            self.inside = self.inside[idx]
            self.thr = None if self.thr is None else self.thr[idx]
        else:  # nobody: force the real state (half the lip for "partly in", on the side the TCP is on)
            self.inside[:] = real_state == 2
            if real_state == 1:
                self.inside[:, : base.N_SEG // 2] = True
        return frac


def loglik(params, force_params, ep, seed=0):
    """log P(the real push outcomes) under the model (particle filter), and the per-push factors."""
    lip = Lip(params, force_params, ep, np.random.default_rng(seed))
    lip.run(ep.release, ep.windows[0][0] if ep.windows else len(ep.z))
    factors = []
    for (a, b), y in zip(ep.windows, ep.outcomes):
        lip.run(a, b)
        factors.append(max(lip.resample_to(y), 0.5 / K))
    return float(np.sum(np.log(factors))), factors


def predict(params, force_params, ep, seed=0):
    """unconditioned forward samples: (K, n_pushes) state at the end of each push, (K,) partial / seat frames."""
    lip = Lip(params, force_params, ep, np.random.default_rng(seed))
    states = []
    partial = np.full(K, -1)
    seat = np.full(K, -1)
    t0 = ep.release
    for a, b in ep.windows:
        for t in range(t0, b):  # frame by frame to record the first partial / seat
            lip.run(t, t + 1)
            s = lip.state()
            partial[(partial < 0) & (s >= 1)] = t
            seat[(seat < 0) & (s == 2)] = t
        t0 = b
        states.append(lip.state())
    return np.stack(states, 1) if states else np.zeros((K, 0), int), partial, seat


class Baseline:
    """constant per-push transition probabilities from the fit pushes."""

    def __init__(self, episodes):
        c = np.ones((3, 3))  # Laplace
        for ep in episodes:
            prev = 0
            for y in ep.outcomes:
                c[prev, y] += 1
                prev = y
        c[2] = [0, 0, 1]
        self.P = c / c.sum(1, keepdims=True)

    def loglik(self, ep):
        prev, ll = 0, 0.0
        for y in ep.outcomes:
            ll += np.log(self.P[prev, y])
            prev = y
        return float(ll)

    def p_seated(self, ep):
        """P(seated by the end of push j), unconditioned."""
        dist, out = np.array([1.0, 0, 0]), []
        for _ in ep.outcomes:
            dist = dist @ self.P
            out.append(dist[2])
        return np.array(out)


class _NegLogLik:  # picklable for differential_evolution's worker processes
    def __init__(self, episodes, force_params):
        self.episodes, self.force_params = episodes, force_params

    def __call__(self, q):
        return -np.mean([loglik(q, self.force_params, ep)[0] for ep in self.episodes])


def fit(episodes, force_params, maxiter=40, popsize=12):
    r = differential_evolution(_NegLogLik(episodes, force_params), BOUNDS, seed=0, maxiter=maxiter, popsize=popsize, tol=1e-8, polish=False,
                               workers=-1, updating="deferred")  # fmt: skip
    return r.x, float(r.fun)


# ---- per-push hazard structures (selected by LOO on the fit episodes, README M1-S) ----
# state 0: advance with p = sigmoid(a0 + b0 * (peak - 60) / 10), to seated directly with sigmoid(q) (else partly in);
# state 1: seat with p = sigmoid(a1 + b1 * (peak - 60) / 10 + c1 * (offset - 12) / 5); h1: c1 = 0.
# peak = the model force's peak in the push, offset = |TCP xy at the peak - registered hole| (mm). Gaussian prior
# (sd PRIOR_SD) on all parameters. The transition happens at the push's peak frame.
H_NAMES = ["a0", "b0", "q", "a1", "b1", "c1"]
PRIOR_SD = 3.0


def push_features(force_params, ep):
    k, z_c = force_params
    force = k * np.clip(z_c - ep.z, 0.0, None)
    feats = []
    for s, e in ep.pushes:
        t = s + int(np.argmax(force[s:e]))
        feats.append((float(force[t]), float(np.hypot(*(ep.xy[t] - ep.hole))), t))
    return feats


def _sig(x):
    return 1 / (1 + np.exp(-x))


def hazard_probs(h, peak, off):
    """P(next state | state) rows for state 0 and 1, one push."""
    a0, b0, q, a1, b1, c1 = h
    p_adv = _sig(a0 + b0 * (peak - 60) / 10)
    p_seat1 = _sig(a1 + b1 * (peak - 60) / 10 + c1 * (off - 12) / 5)
    return np.array([[1 - p_adv, p_adv * (1 - _sig(q)), p_adv * _sig(q)], [0.0, 1 - p_seat1, p_seat1]])


def hazard_loglik(h, force_params, ep):
    prev, ll, factors = 0, 0.0, []
    for (peak, off, _), y in zip(push_features(force_params, ep), ep.outcomes):
        if prev == 2:
            f = 1.0 if y == 2 else 1e-3
        else:
            f = max(hazard_probs(h, peak, off)[prev, y], 1e-3)
        ll += np.log(f)
        factors.append(f)
        prev = y
    return float(ll), factors


def hazard_predict(h, force_params, ep, seed=0):
    rng = np.random.default_rng(seed)
    state = np.zeros(K, int)
    partial, seat, states = np.full(K, -1), np.full(K, -1), []
    for peak, off, t in push_features(force_params, ep):
        P = hazard_probs(h, peak, off)
        u = rng.random(K)
        new = state.copy()
        for s0 in (0, 1):
            m = state == s0
            cum = np.cumsum(P[s0])
            new[m] = np.searchsorted(cum, u[m] * cum[-1], side="right")
        state = np.maximum(state, np.minimum(new, 2))  # no pop-back in these structures
        partial[(partial < 0) & (state >= 1)] = t
        seat[(seat < 0) & (state == 2)] = t
        states.append(state.copy())
    return np.stack(states, 1) if states else np.zeros((K, 0), int), partial, seat


def hazard_fit(episodes, force_params, with_offset):
    from scipy.optimize import minimize

    def nlp(h):
        h = np.r_[h, 0.0] if not with_offset else h
        return -sum(hazard_loglik(h, force_params, ep)[0] for ep in episodes) + np.sum(h**2) / (2 * PRIOR_SD**2)

    x0 = np.zeros(6 if with_offset else 5)
    h = minimize(nlp, x0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-8}).x
    return (h if with_offset else np.r_[h, 0.0]), float(nlp(h))


STRUCTURES = {
    "lip": dict(fit=lambda eps, fp, **kw: fit(eps, fp, **kw), loglik=lambda q, fp, ep: loglik(q, fp, ep),
                predict=lambda q, fp, ep: predict(q, fp, ep), names=NAMES),
    "h1": dict(fit=lambda eps, fp, **kw: hazard_fit(eps, fp, False), loglik=hazard_loglik, predict=hazard_predict,
               names=H_NAMES),
    "h2": dict(fit=lambda eps, fp, **kw: hazard_fit(eps, fp, True), loglik=hazard_loglik, predict=hazard_predict,
               names=H_NAMES),
}


def evaluate(params, force_params, ep, baseline, structure="lip"):
    """the registered metrics for one episode."""
    st = STRUCTURES[structure]
    ll, _ = st["loglik"](params, force_params, ep)
    states, partial, seat = st["predict"](params, force_params, ep)
    y_seated = np.array([o == 2 for o in ep.outcomes], float)
    p_model = (states == 2).mean(0)
    p_base = baseline.p_seated(ep)
    # seat-push index: first push whose end state is seated; n_pushes = "later" (not by the end)
    n = len(ep.outcomes)
    seat_push = np.where((states == 2).any(1), np.argmax(states == 2, 1), n)
    real_push = int(np.argmax(y_seated)) if y_seated.any() else n
    lo, hi = np.quantile(seat_push, [0.1, 0.9])
    real_first = ep.partial if ep.partial is not None else ep.seat - 50
    seated_end = seat >= 0
    too_easy = seated_end & (seat < real_first)
    order = (partial >= 0) & (partial < seat) | ~seated_end  # partial strictly before the seat
    force = force_params[0] * np.clip(force_params[1] - ep.z, 0, None)
    force[: ep.release] = 0
    after = slice(ep.release, None)
    rmse_frac = float(np.sqrt(np.mean((force[after] - ep.fz[after]) ** 2)) / ep.fz[after].max())
    return {
        "episode": ep.index, "n_pushes": n, "real_seat_push": real_push,
        "seat_push_q10": float(lo), "seat_push_median": float(np.median(seat_push)), "seat_push_q90": float(hi),
        "in_80": bool(lo <= real_push <= hi),
        "p_seated_end": float(seated_end.mean()), "p_too_easy": float(too_easy.mean()),
        "p_order": float(order[seated_end].mean()) if (ep.partial is not None and seated_end.any()) else None,
        "rmse_frac": rmse_frac,
        "brier_model": float(np.mean((p_model - y_seated) ** 2)), "brier_base": float(np.mean((p_base - y_seated) ** 2)),
        "ll_model": ll, "ll_base": baseline.loglik(ep),
        "p_model": p_model.round(3).tolist(), "p_base": p_base.round(3).tolist(), "y": y_seated.tolist(),
    }  # fmt: skip


def summary(rows):
    n_push = sum(r["n_pushes"] for r in rows)
    sq = lambda k: sum(r[k] * r["n_pushes"] for r in rows) / n_push  # noqa: E731  pooled per push
    order_rows = [r for r in rows if r["p_order"] is not None]
    return {
        "brier_model": sq("brier_model"), "brier_base": sq("brier_base"),
        "ll_per_push_model": sum(r["ll_model"] for r in rows) / n_push,
        "ll_per_push_base": sum(r["ll_base"] for r in rows) / n_push,
        "in_80": f"{sum(r['in_80'] for r in rows)}/{len(rows)}",
        "ends_seated": f"{sum(r['p_seated_end'] >= 0.5 for r in rows)}/{len(rows)}",
        "not_too_easy": f"{sum(r['p_too_easy'] <= 0.5 for r in rows)}/{len(rows)}",
        "order": f"{sum(r['p_order'] > 0.5 for r in order_rows)}/{len(order_rows)}",
        "force": f"{sum(r['rmse_frac'] <= 0.30 for r in rows)}/{len(rows)}",
    }  # fmt: skip


def verdict(s, n):
    ok = lambda k: int(s[k].split("/")[0]) >= (4 if n == 5 else int(0.8 * n))  # noqa: E731
    order_n = int(s["order"].split("/")[1])
    return bool(s["brier_model"] < s["brier_base"] and s["ll_per_push_model"] > s["ll_per_push_base"]
                and s["force"] == f"{n}/{n}" and ok("in_80") and ok("ends_seated") and ok("not_too_easy")
                and (order_n == 0 or int(s["order"].split("/")[0]) >= order_n - 1))  # fmt: skip


def show(rows, title):
    cols = ["episode", "n_pushes", "real_seat_push", "seat_push_q10", "seat_push_median", "seat_push_q90", "in_80",
            "p_seated_end", "p_too_easy", "p_order", "rmse_frac", "brier_model", "brier_base", "ll_model", "ll_base"]
    print(f"\n{title}:\n" + pd.DataFrame(rows)[cols].round(3).to_string(index=False), flush=True)


def main(mode, structure="lip"):
    st = STRUCTURES[structure]
    episodes = load()
    for e in base.FIT:  # held-out push outcomes are not looked at before the final evaluation
        ep = episodes[e]
        print(e, "pushes", len(ep.pushes), "outcomes", ep.outcomes, flush=True)
    if mode == "loo":
        rows = []
        for e in base.FIT:
            train = [episodes[f] for f in base.FIT if f != e]
            fp = fit_force(train)
            params, nll = st["fit"](train, fp)
            rows.append({**evaluate(params, fp, episodes[e], Baseline(train), structure),
                         "params": dict(zip(st["names"], map(float, params))), "force_params": fp.tolist()})  # fmt: skip
            print("fold", e, {k: round(v, 3) for k, v in rows[-1]["params"].items()}, flush=True)
        show(rows, f"LOO (fit episodes), structure {structure}")
        s = summary(rows)
        print(s)
        json.dump({"structure": structure, "rows": rows, "summary": s},
                  open(f"plug_twin/out/stochastic_snap_loo_{structure}.json", "w"), indent=1)  # fmt: skip
        return
    train = [episodes[f] for f in base.FIT]
    fp = fit_force(train)
    params, nll = st["fit"](train, fp, maxiter=60, popsize=15)
    bl = Baseline(train)
    report = {"structure": structure, "params": dict(zip(st["names"], map(float, params))),
              "force_params": fp.tolist(), "nll_fit": nll, "baseline_P": bl.P.tolist()}  # fmt: skip
    for group, eps in (("fit", base.FIT), ("held_out", base.HELD_OUT), ("stress", base.STRESS)):
        report[group] = [evaluate(params, fp, episodes[e], bl, structure) for e in eps]
        show(report[group], group)
        report[group + "_summary"] = summary(report[group])
        print(report[group + "_summary"])
    report["PASS"] = verdict(report["held_out_summary"], 5)
    print("\nM1-S held-out verdict: PASS" if report["PASS"] else "\nM1-S held-out verdict: FAIL", report["params"])
    json.dump(report, open("plug_twin/out/stochastic_snap_final.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "loo", sys.argv[2] if len(sys.argv) > 2 else "lip")
