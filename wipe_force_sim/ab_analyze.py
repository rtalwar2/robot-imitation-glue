"""Analysis of test A (F/T offset, REPORT §11) and test B (plate-height step, REPORT §12); rules fixed before the runs.

    python ab_analyze.py      -> results/ft_offset/summary.json, results/height_step/summary.json

A, per model x setpoint, per scene: bias(offset) = mean load over the contact span - setpoint (metrics.mean_load) at
the 5 offsets; slope = least-squares slope of bias vs offset. Mean and 95% bootstrap CI over scenes; the arm difference
(wf_c_100 - wf_100) paired by scene. A scene is out if any of its 5 rollouts has no contact or (primary) glitched.
B, per model x setpoint x step, per scene: the step rollout vs the paired no-step reference (A's 0 N-offset rollout;
the expert's own no-step run), aligned at the step (reference: its own first contact + SWITCH_STEPS).
  d(t)       load(step rollout, switch + t) - load(reference, its switch + t), t in control steps
  pre        mean d over the 3 s before the step (divergence of the pair without any step: the noise floor)
  err3       mean d over the 3 s after the step (signed; + = more load)
  jump       the extreme of d (3-step trailing mean) in the step's direction within 1 s of the step
  recovery   s from the jump until the smoothed d is back to <= 50% of it (censored at the contact end); only when
             the jump is in the step's direction
  residual   mean load from step + 3 s to the contact end, minus the same window of the reference
A scene is out if either rollout has no step moment / no 3 s after it, or (primary) glitched. 95% CI: bootstrap over
scenes (10,000 resamples, seed 0).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrics import CONTACT_N
from switch_eval import SWITCH_STEPS

HERE = Path(__file__).resolve().parent
MODELS = ["wf_100", "wf_c_100"]
SETPOINTS = [3.0, 7.0, 11.0]
OFFSETS = [-2.0, -1.0, 0.0, 1.0, 2.0]
STEPS_MM = [1.5, -1.5]
r4 = lambda v: None if v is None else round(float(v), 4)  # noqa: E731


def boot_ci(x, n: int = 10_000) -> list:
    x = np.asarray(x, float)
    if len(x) < 2:
        return [None, None]
    idx = np.random.default_rng(0).integers(0, len(x), (n, len(x)))
    return [r4(v) for v in np.percentile(x[idx].mean(1), [2.5, 97.5])]


def stat(x) -> dict:
    x = np.asarray(x, float)
    return {"n": int(len(x)), "mean": r4(x.mean()) if len(x) else None, "ci": boot_ci(x)}


def read(pattern: str) -> list[dict]:
    rows = []
    for p in sorted(HERE.glob(pattern)):
        rows += [json.loads(line) for line in p.open()]
    return rows


def scene(r) -> str:
    return f"{r['split']}#{r['rollout']}"


# --- A --------------------------------------------------------------------------------------------------------
def analyse_a(include_glitches: bool) -> dict:
    out = {"per_model": {}, "arm_difference": {}}
    slopes = {}
    for m in MODELS:
        rows = read(f"results/ft_offset/{m}*.jsonl")
        by = defaultdict(dict)
        for r in rows:
            by[(r["setpoint"], scene(r))][r["offset"]] = r
        res = {"n_rollouts": len(rows), "n_glitch_rollouts": sum(r["glitch"] for r in rows),
               "glitch_scenes": sorted({scene(r) for r in rows if r["glitch"]})}
        for sp in SETPOINTS:
            per, dropped = {}, {"incomplete_or_no_contact": [], "glitch": []}
            for (s, sc), d in sorted(by.items()):
                if s != sp:
                    continue
                if not all(o in d and d[o]["mean_load"] is not None for o in OFFSETS):
                    dropped["incomplete_or_no_contact"].append(sc)
                    continue
                if not include_glitches and any(d[o]["glitch"] for o in OFFSETS):
                    dropped["glitch"].append(sc)
                    continue
                bias = [d[o]["mean_load"] - sp for o in OFFSETS]
                per[sc] = {"bias": bias, "slope": float(np.polyfit(OFFSETS, bias, 1)[0]),
                           "rows": [d[o] for o in OFFSETS]}
            slopes[(m, sp)] = {sc: v["slope"] for sc, v in per.items()}
            sec = {}
            for j, o in enumerate(OFFSETS):
                rr = [v["rows"][j] for v in per.values()]
                allr = [d[o] for (s, _), d in by.items() if s == sp and o in d]
                sec[f"{o:g}"] = {"bias": stat([v["bias"][j] for v in per.values()]),
                                 "tracking_error_mean": r4(np.mean([x["tracking_error"] for x in rr])),
                                 "coverage_mean": r4(np.mean([x["coverage"] for x in rr])),
                                 "liftoff_steps_mean": r4(np.mean([x["liftoff_steps"] for x in rr])),
                                 "aborts_all_rollouts": int(sum(x["aborted"] for x in allr)),
                                 "n_all_rollouts": len(allr)}
            res[f"{sp:g}N"] = {"slope": stat(list(slopes[(m, sp)].values())), "per_offset": sec, "dropped": dropped,
                               "per_scene_slope": {k: r4(v) for k, v in slopes[(m, sp)].items()}}
        pooled = defaultdict(list)  # per scene, the mean slope over the setpoints where it is valid at all 3
        for sc in set.intersection(*(set(slopes[(m, sp)]) for sp in SETPOINTS)):
            pooled["slope"].append(np.mean([slopes[(m, sp)][sc] for sp in SETPOINTS]))
        res["pooled_over_setpoints"] = {"slope": stat(pooled["slope"])}
        out["per_model"][m] = res
    for sp in SETPOINTS:
        a, b = slopes[("wf_100", sp)], slopes[("wf_c_100", sp)]
        common = sorted(set(a) & set(b))
        out["arm_difference"][f"{sp:g}N"] = {"instr_minus_ctrl_slope": stat([b[s] - a[s] for s in common])}
    common = set.intersection(*(set(slopes[(m, sp)]) for m in MODELS for sp in SETPOINTS))
    out["arm_difference"]["pooled"] = {"instr_minus_ctrl_slope": stat(
        [np.mean([slopes[("wf_c_100", sp)][s] - slopes[("wf_100", sp)][s] for sp in SETPOINTS]) for s in common])}
    return out


# --- B --------------------------------------------------------------------------------------------------------
def first_contact(loads) -> int | None:
    idx = np.nonzero(np.asarray(loads) >= CONTACT_N)[0]
    return int(idx[0]) if len(idx) else None


def contact_end(loads) -> int | None:
    idx = np.nonzero(np.asarray(loads) >= CONTACT_N)[0]
    return int(idx[-1]) if len(idx) else None


def pair_metrics(st: dict, ref: dict, sign: float) -> dict | None:
    Ls, Lr = np.asarray(st["loads"], float), np.asarray(ref["loads"], float)
    s = st["switch_idx"]
    c = first_contact(Lr)
    if s is None or c is None:
        return None
    sr = c + SWITCH_STEPS
    es, er = contact_end(Ls), contact_end(Lr)
    n = min(es - s, er - sr) + 1  # common length after the step, inside both contact spans
    if n < 30 or s < 30 or sr < 30:
        return None
    d = Ls[s:s + n] - Lr[sr:sr + n]
    ds = np.convolve(d, np.ones(3) / 3, mode="full")[:n]
    k = int(np.argmax(sign * ds[:10]))
    jump = float(ds[k])
    rec = None
    if sign * jump > 0:
        back = np.nonzero(sign * ds[k:] <= 0.5 * sign * jump)[0]
        rec = float(back[0]) / 10 if len(back) else None
    return {"scene": scene(st), "pre": float(np.mean(Ls[s - 30:s] - Lr[sr - 30:sr])), "err3": float(d[:30].mean()),
            "jump": jump, "jump_in_direction": bool(sign * jump > 0), "recovery_s": rec,
            "residual": float(Ls[s + 30:es + 1].mean() - Lr[sr + 30:er + 1].mean()) if es - s >= 31 and er - sr >= 31
            else None, "d": [round(float(x), 3) for x in np.r_[Ls[s - 30:s] - Lr[sr - 30:sr], d[:100]]],
            "glitch": bool(st["glitch"] or ref["glitch"])}


def summarise_b(per: list[dict]) -> dict:
    rec = [p["recovery_s"] for p in per if p["jump_in_direction"]]
    return {"n_scenes": len(per), "pre": stat([p["pre"] for p in per]), "err3": stat([p["err3"] for p in per]),
            "jump": stat([p["jump"] for p in per]), "n_jump_in_direction": int(sum(p["jump_in_direction"] for p in per)),
            "recovery_s_median": r4(np.median([x for x in rec if x is not None])) if any(x is not None for x in rec)
            else None, "recovery_censored": int(sum(x is None for x in rec)),
            "residual": stat([p["residual"] for p in per if p["residual"] is not None])}


def analyse_b(include_glitches: bool) -> dict:
    out = {"per_model": {}, "arm_difference": {}}
    pairs = {}
    refs = {m: {(r["setpoint"], scene(r)): r for r in read(f"results/ft_offset/{m}*.jsonl") if r["offset"] == 0.0}
            for m in MODELS}
    exp = read("results/height_step/expert*.jsonl")
    refs["expert"] = {(r["setpoint"], scene(r)): r for r in exp if r["step_mm"] is None}
    for m in MODELS + ["expert"]:
        rows = [r for r in (exp if m == "expert" else read(f"results/height_step/{m}*.jsonl")) if r["step_mm"] is not None]
        res = {"n_rollouts": len(rows), "n_glitch_rollouts": sum(r["glitch"] for r in rows)}
        for sp in SETPOINTS:
            for mm in STEPS_MM:
                per, dropped = [], {"no_reference": [], "too_short": [], "glitch": []}
                for r in rows:
                    if r["setpoint"] != sp or r["step_mm"] != mm:
                        continue
                    ref = refs[m].get((sp, scene(r)))
                    if ref is None:
                        dropped["no_reference"].append(scene(r))
                        continue
                    p = pair_metrics(r, ref, np.sign(mm))
                    if p is None:
                        dropped["too_short"].append(scene(r))
                        continue
                    if p["glitch"] and not include_glitches:
                        dropped["glitch"].append(scene(r))
                        continue
                    per.append(p)
                pairs[(m, sp, mm)] = {p["scene"]: p for p in per}
                res[f"{sp:g}N_{mm:+g}mm"] = {**summarise_b(per), "dropped": dropped,
                                              "per_scene": [{k: (r4(v) if isinstance(v, float) else v)
                                                             for k, v in p.items()} for p in per]}
        out["per_model"][m] = res
    for sp in SETPOINTS:
        for mm in STEPS_MM:
            a, b = pairs[("wf_100", sp, mm)], pairs[("wf_c_100", sp, mm)]
            common = sorted(set(a) & set(b))
            both_rec = [s for s in common if a[s]["recovery_s"] is not None and b[s]["recovery_s"] is not None]
            out["arm_difference"][f"{sp:g}N_{mm:+g}mm"] = {
                "err3": stat([b[s]["err3"] - a[s]["err3"] for s in common]),
                "residual": stat([b[s]["residual"] - a[s]["residual"] for s in common
                                  if a[s]["residual"] is not None and b[s]["residual"] is not None]),
                "recovery_s": stat([b[s]["recovery_s"] - a[s]["recovery_s"] for s in both_rec])}
    return out


def main():
    a = {"offsets": OFFSETS, "primary": analyse_a(False), "with_glitches": analyse_a(True)}
    (HERE / "results/ft_offset/summary.json").write_text(json.dumps(a, indent=1))
    for m in MODELS:
        for sp in SETPOINTS:
            s = a["primary"]["per_model"][m][f"{sp:g}N"]["slope"]
            print(f"A {m:9s} {sp:4g} N slope {s['mean']} {s['ci']} n={s['n']}")
    for k, v in a["primary"]["arm_difference"].items():
        print(f"A diff {k}: {v['instr_minus_ctrl_slope']}")
    if (HERE / "results/height_step").exists():
        b = {"switch_steps": SWITCH_STEPS, "primary": analyse_b(False), "with_glitches": analyse_b(True)}
        (HERE / "results/height_step/summary.json").write_text(json.dumps(b, indent=1))
        for m in MODELS + ["expert"]:
            for sp in SETPOINTS:
                for mm in STEPS_MM:
                    s = b["primary"]["per_model"][m][f"{sp:g}N_{mm:+g}mm"]
                    print(f"B {m:9s} {sp:4g} N {mm:+g} mm n={s['n_scenes']} pre {s['pre']['mean']} err3 "
                          f"{s['err3']['mean']} {s['err3']['ci']} jump {s['jump']['mean']} rec {s['recovery_s_median']} s"
                          f" (cens {s['recovery_censored']}) resid {s['residual']['mean']} {s['residual']['ci']}")
        for k, v in b["primary"]["arm_difference"].items():
            print(f"B diff {k}: err3 {v['err3']} resid {v['residual']} rec {v['recovery_s']}")


if __name__ == "__main__":
    main()
