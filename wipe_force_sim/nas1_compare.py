"""REPORT §13: n_action_steps 1 vs 8, per model, paired by scene (rules fixed before the nas1 rollouts ran).

    python nas1_compare.py     -> results/analysis_nas1/nas1_vs_nas8.json

Input: results/eval/<run>.jsonl (nas8, §5) and results/eval/<run>_nas1.jsonl, read with analyze.load (no-contact
rollout: tracking error = setpoint; glitched rollout: out of the force numbers, the pair dropped).
Per model x setpoint: nas1 - nas8 tracking error per scene (mean, 95% bootstrap CI over scenes, seed 0); success
counts and an exact McNemar test (nas1 vs nas8, paired by scene); lift-off steps per rollout (mean, and rollouts with
any), first-contact peak ratio (median peak load / setpoint), aborts, glitches, no-contact. Pooled over setpoints too.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from analyze import MODELS, SETPOINTS, boot_ci, load, paired

HERE = Path(__file__).resolve().parent


def mcnemar(a: list[dict], b: list[dict]) -> dict:
    sa = {(r["split"], r["rollout"], r["setpoint"]): r["success"] for r in a}
    sb = {(r["split"], r["rollout"], r["setpoint"]): r["success"] for r in b}
    ks = sorted(set(sa) & set(sb))
    only8, only1 = sum(sa[k] and not sb[k] for k in ks), sum(sb[k] and not sa[k] for k in ks)
    p = binomtest(only8, only8 + only1).pvalue if only8 + only1 else 1.0
    return {"pairs": len(ks), "success_nas8": int(sum(sa[k] for k in ks)), "success_nas1": int(sum(sb[k] for k in ks)),
            "nas8_only": int(only8), "nas1_only": int(only1), "p": round(float(p), 4)}


def side(rows: list[dict]) -> dict:
    return {"n": len(rows), "success": int(sum(r["success"] for r in rows)),
            "liftoff_steps_mean": round(float(np.mean([r["liftoff_steps"] for r in rows])), 2),
            "liftoff_rollouts": int(sum(r["liftoff_steps"] > 0 for r in rows)),
            "peak_ratio_median": round(float(np.median([r["peak_ratio"] for r in rows])), 3),
            "aborts": int(sum(r["aborted"] for r in rows)), "glitches": int(sum(r["glitch"] for r in rows)),
            "no_contact": int(sum(r["no_contact"] for r in rows)),
            "coverage_mean": round(float(np.mean([r["coverage"] for r in rows])), 3)}


def main():
    n8, n1 = load(HERE / "results/eval"), load(HERE / "results/eval", suffix="_nas1")
    out = {}
    for m in MODELS:
        if m not in n1:
            continue
        res = {}
        for sp in [*SETPOINTS, None]:
            a = [r for r in n8[m] if sp is None or r["setpoint"] == sp]
            b = [r for r in n1[m] if sp is None or r["setpoint"] == sp]
            if sp is None:  # pooled: pair by (scene, setpoint)
                da = {(r["split"], r["rollout"], r["setpoint"]): r["tracking_error"] for r in a}
                db = {(r["split"], r["rollout"], r["setpoint"]): r["tracking_error"] for r in b}
                ks = [k for k in sorted(set(da) & set(db)) if np.isfinite(da[k]) and np.isfinite(db[k])]
                x, y = np.array([da[k] for k in ks]), np.array([db[k] for k in ks])
            else:
                x, y = paired(a, b, "tracking_error")
            d = y - x
            if not len(d):
                continue
            res["all" if sp is None else f"{sp:g}"] = {
                "n_pairs": len(d), "te_nas8_mean": round(float(x.mean()), 3), "te_nas1_mean": round(float(y.mean()), 3),
                "diff_mean": round(float(d.mean()), 3), "diff_ci": boot_ci(d),
                "rel_change": round(float(d.mean() / x.mean()), 3), "mcnemar": mcnemar(a, b),
                "nas8": side(a), "nas1": side(b)}
        out[m] = res
        print(m, {k: (v["te_nas8_mean"], v["te_nas1_mean"], v["diff_mean"], v["diff_ci"]) for k, v in res.items()})
    p = HERE / "results/analysis_nas1/nas1_vs_nas8.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
