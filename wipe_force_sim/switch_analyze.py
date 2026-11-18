"""Analysis of the closed-loop command switch (REPORT §10a; rules fixed before the switch rollouts ran).

    python switch_analyze.py            -> results/switch/summary.json

Per model x direction (3->11, 11->3), per scene, the switch rollout and the paired no-switch controls at the old and
the new setpoint:
  window      from first contact + SWITCH_STEPS + 30 (switch + 3 s) to the rollout's own last step with load >= 0.5 N
  fraction    (W_switch - W_old) / (W_new - W_old), W = mean load in the window
  t50         seconds from the switch until the 1 s trailing mean of the load has covered 50% of (W_new - W_old)
              (censored at the contact end)
  dheight     tool height above the plate, window mean minus the 1 s before the switch; switch rollout minus the old
              control (mm, + = higher / less deep)
  te_switch   tracking error vs the time-varying setpoint (old before the switch index, new from it), contact span
A scene is dropped if any of its 3 rollouts has no contact or < MIN_WINDOW window steps, or (primary) glitched.
95% CI: bootstrap over scenes (10,000 resamples, seed 0, as analyze.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from metrics import CONTACT_N
from switch_eval import SWITCH_STEPS

HERE = Path(__file__).resolve().parent
RUNS = ["wf_100", "wf_c_100", "wf_imp_100", "wf_imp_c_100"]
WINDOW_DELAY = 30  # steps after the switch (3 s)
MIN_WINDOW = 10
DIRECTIONS = {"3->11": (3.0, 11.0), "11->3": (11.0, 3.0)}


def boot_ci(x, n: int = 10_000) -> list[float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan")] * 2
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), (n, len(x)))
    s = x[idx].mean(1)
    return [round(float(v), 4) for v in np.percentile(s, [2.5, 97.5])]


def boot_ratio_ci(num, den, n: int = 10_000) -> list[float]:
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(num), (n, len(num)))
    return [round(float(v), 4) for v in np.percentile(num[idx].sum(1) / den[idx].sum(1), [2.5, 97.5])]


def load_rows(run: str) -> dict:
    rows = {}
    for line in (HERE / f"results/switch/{run}.jsonl").open():
        r = json.loads(line)
        rows[(r["split"], r["rollout"], r["start"], r["switch_to"])] = r
    return rows


def contact_end(r) -> int | None:
    idx = np.nonzero(np.asarray(r["loads"]) >= CONTACT_N)[0]
    return int(idx[-1]) if len(idx) else None


def window(r) -> tuple[int, int] | None:
    """[a, b] inclusive load indices of the analysis window, or None."""
    if r["contact_idx"] is None:
        return None
    a, b = r["contact_idx"] + SWITCH_STEPS + WINDOW_DELAY, contact_end(r)
    return (a, b) if b is not None and b - a + 1 >= MIN_WINDOW else None


def wmean(x, w) -> float:
    return float(np.mean(np.asarray(x[w[0]:w[1] + 1], float)))


def scene_stats(sw, old, new, old_sp, new_sp) -> dict:
    ws, wo, wn = window(sw), window(old), window(new)
    S, O, N = wmean(sw["loads"], ws), wmean(old["loads"], wo), wmean(new["loads"], wn)
    L = np.asarray(sw["loads"], float)
    s, end = sw["switch_idx"], contact_end(sw)
    ma = np.convolve(L, np.ones(10) / 10, mode="full")[:len(L)]  # trailing 1 s mean
    prog = (ma[s:end + 1] - O) / (N - O) if N != O else np.zeros(0)
    hit = np.nonzero(prog >= 0.5)[0]
    t50 = float(hit[0]) / 10 if len(hit) else None

    def dh(r, w):
        h = np.asarray(r["height_mm"], float)
        return wmean(h, w) - float(h[r["switch_idx"] - 10:r["switch_idx"]].mean())

    c = sw["contact_idx"]
    sp = np.where(np.arange(c, end + 1) < s, old_sp, new_sp)
    te = float(np.abs(L[c:end + 1] - sp).mean())
    return {"scene": f"{sw['split']}#{sw['rollout']}", "W_switch": S, "W_old": O, "W_new": N, "num": S - O,
            "den": N - O, "fraction": (S - O) / (N - O), "t50_s": t50, "dheight_mm": dh(sw, ws) - dh(old, wo),
            "dheight_switch_mm": dh(sw, ws), "height_new_minus_old_mm": wmean(new["height_mm"], wn)
            - wmean(old["height_mm"], wo), "te_switch": te,
            "glitch": bool(sw["glitch"] or old["glitch"] or new["glitch"])}


def summarise(per_scene: list[dict]) -> dict:
    f = np.array([x["fraction"] for x in per_scene])
    num, den = np.array([x["num"] for x in per_scene]), np.array([x["den"] for x in per_scene])
    t50 = [x["t50_s"] for x in per_scene]
    t = np.array([v for v in t50 if v is not None])
    dh = np.array([x["dheight_mm"] for x in per_scene])
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {
        "n_scenes": len(per_scene),
        "fraction_mean": r(f.mean()), "fraction_ci": boot_ci(f), "fraction_median": r(np.median(f)),
        "ratio_of_means": r(num.sum() / den.sum()), "ratio_of_means_ci": boot_ratio_ci(num, den),
        "W_switch_mean": r(np.mean([x["W_switch"] for x in per_scene])),
        "W_old_mean": r(np.mean([x["W_old"] for x in per_scene])),
        "W_new_mean": r(np.mean([x["W_new"] for x in per_scene])),
        "n_small_den_lt_1N": int((np.abs(den) < 1).sum()),
        "t50_median_s": r(np.median(t)) if len(t) else None,
        "t50_iqr_s": [r(v) for v in np.percentile(t, [25, 75])] if len(t) else None,
        "t50_censored": int(sum(v is None for v in t50)),
        "t50_zero": int((t == 0).sum()),  # already past 50% of the step at the switch
        "dheight_mm_mean": r(dh.mean()), "dheight_mm_ci": boot_ci(dh),
        "dheight_switch_mm_mean": r(np.mean([x["dheight_switch_mm"] for x in per_scene])),
        "height_new_minus_old_mm_mean": r(np.mean([x["height_new_minus_old_mm"] for x in per_scene])),
        "te_switch_mean": r(np.mean([x["te_switch"] for x in per_scene])),
    }


def verdict(s: dict) -> str:
    m, (lo, hi) = s["fraction_mean"], s["fraction_ci"]
    if m >= 0.7 and lo > 0.3:
        return "used during contact"
    if m <= 0.3 and hi < 0.7:
        return "set at approach and held"
    return "partial" if lo > 0.3 or hi < 0.7 else "inconclusive"


def analyse(run: str, include_glitches: bool) -> dict:
    rows = load_rows(run)
    scenes = sorted({(k[0], k[1]) for k in rows})
    out = {"n_rollouts": len(rows), "n_glitch_rollouts": sum(r["glitch"] for r in rows.values()),
           "glitch_scenes": sorted({f"{r['split']}#{r['rollout']}" for r in rows.values() if r["glitch"]})}
    for d, (a, b) in DIRECTIONS.items():
        per, dropped = [], {"no_window": [], "glitch": [], "missing": []}
        for sc in scenes:
            k = [(*sc, a, b), (*sc, a, None), (*sc, b, None)]
            if not all(x in rows for x in k):
                dropped["missing"].append(f"{sc[0]}#{sc[1]}")
                continue
            sw, old, new = (rows[x] for x in k)
            if any(window(x) is None for x in (sw, old, new)) or sw["switch_idx"] is None:
                dropped["no_window"].append(f"{sc[0]}#{sc[1]}")
                continue
            if not include_glitches and (sw["glitch"] or old["glitch"] or new["glitch"]):
                dropped["glitch"].append(f"{sc[0]}#{sc[1]}")
                continue
            per.append(scene_stats(sw, old, new, a, b))
        s = summarise(per)
        s["verdict"] = verdict(s)
        s["dropped"] = dropped
        s["per_scene"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()} for x in per]
        out[d] = s
    # the controls' own tracking error (constant setpoint) over the same scenes, for comparison with te_switch
    for sp in (3.0, 11.0):
        te = []
        for sc in scenes:
            r = rows.get((*sc, sp, None))
            if r is None or r["tracking_error"] is None or (r["glitch"] and not include_glitches):
                continue
            te.append(r["tracking_error"])
        out[f"te_control_{sp:g}N_mean"] = round(float(np.mean(te)), 4)
    return out


def main():
    summary = {"switch_steps": SWITCH_STEPS, "window_delay_steps": WINDOW_DELAY, "min_window_steps": MIN_WINDOW,
               "primary": {}, "with_glitches": {}}
    for run in RUNS:
        if not (HERE / f"results/switch/{run}.jsonl").exists():
            continue
        summary["primary"][run] = analyse(run, include_glitches=False)
        summary["with_glitches"][run] = analyse(run, include_glitches=True)
        for d in DIRECTIONS:
            s, g = summary["primary"][run][d], summary["with_glitches"][run][d]
            print(f"{run:13s} {d:6s} n={s['n_scenes']:2d} frac {s['fraction_mean']:.2f} {s['fraction_ci']} "
                  f"ratio {s['ratio_of_means']:.2f} {s['ratio_of_means_ci']} t50 {s['t50_median_s']} s "
                  f"(cens {s['t50_censored']}) dh {s['dheight_mm_mean']:+.1f} mm -> {s['verdict']} | "
                  f"with glitches n={g['n_scenes']} frac {g['fraction_mean']:.2f}")
    (HERE / "results/switch/summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
