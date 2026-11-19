"""Analysis of the 4 models' evaluations (PLAN §4; REPORT §5, §6).

    python analyze.py [--eval-dir results/eval] [--swap-dir results/swap] [--out results/analysis]
    python analyze.py --suffix _nas1 --out results/analysis_nas1     (REPORT §13: results/eval/<run>_nas1.jsonl)

Input: results/eval/<run>.jsonl (eval.py), results/swap/<run>.json (force_sensitivity.py).
Rules (fixed before the evaluation was looked at):
  - A rollout without any contact step has no tracking error from metrics.py; it counts as |0 - setpoint| = setpoint
    (the load stayed at 0 against the command) and is listed (`no_contact`).
  - A rollout flagged as a physics glitch (wipe_env glitch rule) is a failure for success, but its force numbers are
    simulator artefacts (e.g. a one-step 15,636 N load), so it is left out of the tracking error, mean load, ordering
    and paired differences (a pair is dropped if either side glitched). Added after the evaluation (REPORT §8);
    `--include-glitches` reproduces the numbers with them (results/analysis_with_glitches/).
  - Arm differences are paired per scene (split, rollout index): instrumented - control within each F/T version.
    95% CI: bootstrap over scenes (10,000 resamples, seed 0). Success: exact McNemar (binomial on the discordant pairs).
  - Ordering: per model, the mean achieved contact load per setpoint (over all 40 rollouts); Spearman rho over the 6
    setpoints, and the least-squares slope of the per-rollout mean load vs the commanded force (all 6 setpoints).
  - Q3: per setpoint and F/T version, the sd of the tracking error per arm, the paired difference mean +- sd, its
    effect size d = mean / sd, and the paired rollouts for 80% power at alpha 0.05 (normal approximation,
    n = ((1.96 + 0.84) / d)^2).
Writes summary.json, per_split.json, and the figures in report_figures/. With --suffix the eval files are
<run><suffix>.jsonl, summary.json keeps the base run names (same format), the figures get the suffix
(<figure><suffix>.png), the tracking-error figure uses the same y range as the base one (union with the new data), an
overlay version (<figure>_vs_base<suffix>.png: base faded, new solid) is added, and the swap figure is skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest, spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "report_figures"
SETPOINTS = [3.0, 5.0, 7.0, 9.0, 11.0, 16.0]
ROLE = {3.0: "train", 5.0: "interp.", 7.0: "train", 9.0: "interp.", 11.0: "train", 16.0: "extrap."}
MODELS = {"wf_100": "ctrl, perfect", "wf_c_100": "instr, perfect", "wf_imp_100": "ctrl, imperfect",
          "wf_imp_c_100": "instr, imperfect"}
PAIRS = {"perfect": ("wf_100", "wf_c_100"), "imperfect": ("wf_imp_100", "wf_imp_c_100")}
COL = {"wf_100": "tab:blue", "wf_c_100": "tab:orange", "wf_imp_100": "tab:cyan", "wf_imp_c_100": "tab:red"}


def load(eval_dir: Path, include_glitches: bool = False, suffix: str = "") -> dict[str, list[dict]]:
    out = {}
    for m in MODELS:
        p = eval_dir / f"{m}{suffix}.jsonl"
        if p.exists():
            rows = [json.loads(x) for x in p.open()]
            for r in rows:
                r["no_contact"] = r["tracking_error"] is None
                if r["no_contact"]:
                    r["tracking_error"] = r["setpoint"]
                if r["glitch"] and not include_glitches:
                    r["tracking_error"], r["mean_load"] = float("nan"), None
            out[m] = rows
    return out


def key(r):
    return (r["split"], r["rollout"])


def boot_ci(x: np.ndarray, n: int = 10_000) -> list[float]:
    rng = np.random.default_rng(0)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def paired(a: list[dict], b: list[dict], field: str) -> tuple[np.ndarray, np.ndarray]:
    da, db = {key(r): r[field] for r in a}, {key(r): r[field] for r in b}
    ks = [k for k in sorted(set(da) & set(db)) if np.isfinite(da[k]) and np.isfinite(db[k])]
    return np.array([da[k] for k in ks], float), np.array([db[k] for k in ks], float)


def per_setpoint(rows: list[dict], sp: float) -> dict:
    r = [x for x in rows if x["setpoint"] == sp]
    e = np.array([x["tracking_error"] for x in r])
    e = e[np.isfinite(e)]
    ml = [x["mean_load"] for x in r if x["mean_load"] is not None]
    return {"n": len(r), "n_force": len(e), "tracking_error_mean": round(float(e.mean()), 3), "tracking_error_sd": round(float(e.std(ddof=1)), 3),
            "tracking_error_ci": boot_ci(e), "tracking_error_median": round(float(np.median(e)), 3),
            "success": int(sum(x["success"] for x in r)), "coverage_mean": round(float(np.mean([x["coverage"] for x in r])), 3),
            "coverage_ge_90": int(sum(x["coverage"] >= 0.9 for x in r)),
            "aborts": int(sum(x["aborted"] for x in r)), "glitches": int(sum(x["glitch"] for x in r)),
            "no_contact": int(sum(x["no_contact"] for x in r)),
            "timeouts": int(sum(x["outcome"] == "timeout" for x in r)),
            "mean_load": round(float(np.mean(ml)), 3) if ml else None,
            "liftoff_rollouts": int(sum(x["liftoff_steps"] > 0 for x in r)),
            "peak_ratio_median": round(float(np.median([x["peak_ratio"] for x in r])), 3),
            **({"aux_load_mae": round(float(np.mean([x["aux_load_mae"] for x in r if "aux_load_mae" in x
                                                            and (np.isfinite(x["tracking_error"]))])), 3)}
               if any("aux_load_mae" in x for x in r) else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=HERE / "results/eval")
    ap.add_argument("--swap-dir", type=Path, default=HERE / "results/swap")
    ap.add_argument("--out", type=Path, default=HERE / "results/analysis")
    ap.add_argument("--include-glitches", action="store_true", help="keep glitch rollouts in the force statistics")
    ap.add_argument("--suffix", default="", help="eval files <run><suffix>.jsonl (e.g. _nas1, REPORT §13)")
    ap.add_argument("--base-summary", type=Path, default=HERE / "results/analysis/summary.json",
                    help="with --suffix: the summary whose tracking-error figure sets the y range and is overlaid")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.eval_dir, args.include_glitches, args.suffix)
    S = {"models": {}, "pairs": {}, "ordering": {}, "q3": {}}
    per_split = {}
    for m, rows in data.items():
        S["models"][m] = {f"{sp:g}": per_setpoint(rows, sp) for sp in SETPOINTS}
        per_split[m] = {s: {f"{sp:g}": per_setpoint([x for x in rows if x["split"] == s], sp) for sp in SETPOINTS}
                        for s in ("train", "test")}
        per_split[m]["per_material"] = {}
        for mat in sorted({x["material"] for x in rows}):
            rm = [x for x in rows if x["material"] == mat]
            per_split[m]["per_material"][mat] = {
                f"{sp:g}": {"n": sum(x["setpoint"] == sp for x in rm),
                            "tracking_error_mean": round(float(np.nanmean([x["tracking_error"] for x in rm if x["setpoint"] == sp])), 3),
                            "success": int(sum(x["success"] for x in rm if x["setpoint"] == sp))} for sp in SETPOINTS}
        means = [S["models"][m][f"{sp:g}"]["mean_load"] for sp in SETPOINTS]
        x = np.array([r["setpoint"] for r in rows if r["mean_load"] is not None])
        y = np.array([r["mean_load"] for r in rows if r["mean_load"] is not None])
        slope, icpt = np.polyfit(x, y, 1)
        rho = spearmanr(SETPOINTS, [v if v is not None else 0.0 for v in means])
        train_x = np.isin(x, [3.0, 7.0, 11.0])
        S["ordering"][m] = {"mean_load_per_setpoint": dict(zip([f"{s:g}" for s in SETPOINTS], means)),
                            "spearman_rho": round(float(rho.statistic), 3), "spearman_p": round(float(rho.pvalue), 4),
                            "slope": round(float(slope), 3), "intercept": round(float(icpt), 3),
                            "slope_train_setpoints": round(float(np.polyfit(x[train_x], y[train_x], 1)[0]), 3)}
    for ft, (c, i) in PAIRS.items():
        if c not in data or i not in data:
            continue
        S["pairs"][ft], S["q3"][ft] = {}, {}
        for sp in SETPOINTS:
            a, b = paired([r for r in data[c] if r["setpoint"] == sp], [r for r in data[i] if r["setpoint"] == sp], "tracking_error")
            d = b - a
            S["pairs"][ft][f"{sp:g}"] = {"n": len(d), "diff_mean": round(float(d.mean()), 3), "diff_ci": boot_ci(d)}
            dd = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float("nan")
            S["q3"][ft][f"{sp:g}"] = {"sd_ctrl": round(float(a.std(ddof=1)), 3), "sd_instr": round(float(b.std(ddof=1)), 3),
                                      "diff_mean": round(float(d.mean()), 3), "diff_sd": round(float(d.std(ddof=1)), 3),
                                      "effect_size": round(float(dd), 3),
                                      "n_80_power": int(np.ceil(((1.96 + 0.84) / abs(dd)) ** 2)) if dd and np.isfinite(dd) else None}
        sa = {(r["split"], r["rollout"], r["setpoint"]): r["success"] for r in data[c]}
        sb = {(r["split"], r["rollout"], r["setpoint"]): r["success"] for r in data[i]}
        ks = sorted(set(sa) & set(sb))
        ctrl_only = sum(sa[k] and not sb[k] for k in ks)
        instr_only = sum(sb[k] and not sa[k] for k in ks)
        p = binomtest(ctrl_only, ctrl_only + instr_only).pvalue if ctrl_only + instr_only else 1.0
        S["pairs"][ft]["mcnemar"] = {"pairs": len(ks), "ctrl_only_success": ctrl_only, "instr_only_success": instr_only,
                                     "p": round(float(p), 4)}
    swaps = {} if args.suffix else {m: json.loads((args.swap_dir / f"{m}.json").read_text()) for m in MODELS
                                    if (args.swap_dir / f"{m}.json").exists()}
    S["swap"] = {m: {"x_run_to_run": s["swap_x_run_to_run"], "mm": s["swap_mm"], "run_to_run_mm": s["run_to_run_mm"],
                     "force_response_mm_per_N": s["force_response_mm_per_N"]} for m, s in swaps.items()}
    (args.out / "summary.json").write_text(json.dumps(S, indent=1))
    (args.out / "per_split.json").write_text(json.dumps(per_split, indent=1))
    if not args.include_glitches:
        base = json.loads(args.base_summary.read_text()) if args.suffix else None
        figures(data, S, swaps, args.suffix, base)
    for m in data:
        print(m, {sp: (v["tracking_error_mean"], v["success"], v["mean_load"]) for sp, v in S["models"][m].items()},
              S["ordering"][m]["spearman_rho"], S["ordering"][m]["slope"])
    print(json.dumps(S["pairs"], indent=0)[:3000])


def tracking_points(ax, S, models, ref, alpha=1.0, label_suffix=""):
    for j, m in enumerate(models):
        mu = [S["models"][m][f"{sp:g}"]["tracking_error_mean"] for sp in SETPOINTS]
        ci = np.array([S["models"][m][f"{sp:g}"]["tracking_error_ci"] for sp in SETPOINTS])
        xs = np.arange(6) + (j - 1.5) * 0.15
        ax.errorbar(xs, mu, [np.array(mu) - ci[:, 0], ci[:, 1] - np.array(mu)], fmt="o", color=COL[m], capsize=3,
                    label=MODELS[m] + label_suffix, alpha=alpha)


def figures(data, S, swaps, suffix="", base=None):
    if data:
        fig, ax = plt.subplots(figsize=(7, 6))
        for j, m in enumerate(data):
            for sp in SETPOINTS:
                v = [r["mean_load"] for r in data[m] if r["setpoint"] == sp and r["mean_load"] is not None]
                off = (j - 1.5) * 0.18
                ax.scatter(np.full(len(v), sp + off), v, s=5, alpha=0.3, color=COL[m])
            ax.plot(SETPOINTS, [S["models"][m][f"{sp:g}"]["mean_load"] for sp in SETPOINTS], "o-", color=COL[m],
                    label=f"{MODELS[m]} (rho {S['ordering'][m]['spearman_rho']:.2f}, slope {S['ordering'][m]['slope']:.2f})")
        ax.plot([0, 18], [0, 18], "k:", lw=1, label="perfect tracking")
        for sp in (5.0, 9.0):
            ax.axvspan(sp - 0.6, sp + 0.6, color="0.92", zorder=0)
        ax.axvspan(15.4, 16.6, color="#fde0dd", zorder=0)
        ax.set(xlabel="commanded force (N)  [grey: interpolation, red: extrapolation]", ylabel="mean contact load (N)",
               title="achieved vs commanded force (dots: rollouts; lines: means)", xticks=SETPOINTS)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / f"achieved_vs_commanded{suffix}.png", dpi=130)

        ref = {}
        for rows in data.values():
            for r in rows:
                ref[r["setpoint"]] = r["expert_p90"]
        tag = f" ({suffix.strip('_')})" if suffix else ""
        variants = [("", False)] + ([("_vs_base", True)] if base else [])
        ylim = None
        if base:  # the base figure's y range (drawn off screen), widened only if the new data need it
            f0, a0 = plt.subplots(figsize=(10, 5))
            tracking_points(a0, base, [m for m in MODELS if m in base["models"]], ref)
            a0.scatter(np.arange(6), [ref.get(sp, np.nan) for sp in SETPOINTS], marker="_", s=600, color="k")
            a0.set_yscale("log")
            f1, a1 = plt.subplots(figsize=(10, 5))
            tracking_points(a1, S, list(data), ref)
            a1.set_yscale("log")
            ylim = (min(a0.get_ylim()[0], a1.get_ylim()[0]), max(a0.get_ylim()[1], a1.get_ylim()[1]))
            plt.close(f0)
            plt.close(f1)
        for name, overlay in variants:
            fig, ax = plt.subplots(figsize=(10, 5))
            if overlay:
                tracking_points(ax, base, [m for m in MODELS if m in base["models"]], ref, alpha=0.3, label_suffix=" (base)")
            tracking_points(ax, S, list(data), ref, label_suffix=tag)
            ax.scatter(np.arange(6), [ref.get(sp, np.nan) for sp in SETPOINTS], marker="_", s=600, color="k", label="expert p90 (success reference)")
            ax.set_xticks(range(6), [f"{sp:g} N\n{ROLE[sp]}" for sp in SETPOINTS])
            ax.set(ylabel="tracking error (N), mean [95% CI]",
                   title=f"tracking error per setpoint{tag}, 40 rollouts each (train + test materials)"
                   + ("; faded: base (n_action_steps 8)" if overlay else ""))
            ax.set_yscale("log")
            if ylim:
                ax.set_ylim(ylim)
            ax.legend(fontsize=8, ncol=2 if overlay else 1)
            fig.tight_layout()
            fig.savefig(FIG / f"tracking_error_per_setpoint{name}{suffix}.png", dpi=130)

        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        rng = np.random.default_rng(0)
        for j, m in enumerate(data):
            for k, sp in enumerate(SETPOINTS):
                v = [r["tracking_error"] for r in data[m] if r["setpoint"] == sp]
                ax[0].scatter(k + (j - 1.5) * 0.18 + rng.uniform(-0.05, 0.05, len(v)), v, s=6, color=COL[m],
                              label=MODELS[m] if k == 0 else None)
        ax[0].set_xticks(range(6), [f"{sp:g} N" for sp in SETPOINTS])
        ax[0].set(ylabel="tracking error (N)", yscale="log", title="per-rollout tracking error")
        ax[0].legend(fontsize=8)
        for j, ft in enumerate(S["pairs"]):
            c, i = PAIRS[ft]
            for k, sp in enumerate(SETPOINTS):
                a, b = paired([r for r in data[c] if r["setpoint"] == sp], [r for r in data[i] if r["setpoint"] == sp], "tracking_error")
                x0 = k + (j - 0.5) * 0.3
                ax[1].scatter(x0 + rng.uniform(-0.06, 0.06, len(a)), b - a, s=6, color=["tab:orange", "tab:red"][j],
                              alpha=0.5, label=f"{ft} F/T" if k == 0 else None)
                pr = S["pairs"][ft][f"{sp:g}"]
                ax[1].errorbar(x0 + 0.1, pr["diff_mean"], [[pr["diff_mean"] - pr["diff_ci"][0]], [pr["diff_ci"][1] - pr["diff_mean"]]],
                               fmt="ks", ms=4, capsize=3)
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].set_xticks(range(6), [f"{sp:g} N" for sp in SETPOINTS])
        ax[1].set_yscale("symlog", linthresh=1.0)
        ax[1].set(ylabel="instr - ctrl tracking error (N), per scene (symlog beyond +-1)",
                  title="paired differences (black: mean, 95% bootstrap CI); 1 seed")
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"tracking_error_spread_and_paired_diff{suffix}.png", dpi=130)
    if swaps:
        parts = list(next(iter(swaps.values()))["swap_x_run_to_run"])
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for j, (m, s) in enumerate(swaps.items()):
            ax.bar(np.arange(len(parts)) + (j - 1.5) * 0.2, [s["swap_x_run_to_run"][p] for p in parts], 0.2,
                   color=COL[m], label=MODELS[m])
        ax.axhline(1, color="k", ls=":", lw=1)
        ax.set_xticks(range(len(parts)), parts)
        ax.set(ylabel="chunk displacement / run-to-run spread", yscale="log",
               title="swap test on contact frames of the 100 demos (each model on its own F/T version)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "ft_swap_4models.png", dpi=130)


if __name__ == "__main__":
    main()
