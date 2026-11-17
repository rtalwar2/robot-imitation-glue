"""Gate A figures from results/gate_a/expert_runs.jsonl (and results/gate_a_old_gains/ if present).

    python report_figures/scripts/gate_a_plots.py     (from wipe_force_sim/)

expert_tracking_per_setpoint.png  tracking error per rollout (dots, coloured by material), mean +- sd, p90 (the
                                  policies' success reference) marked; old gains in grey for reference
expert_force_vs_setpoint.png      left: achieved mean load vs setpoint per rollout; right: load traces of one scene
                                  (wood, seed 3000) at every setpoint
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
RES = HERE / "results"
FIG = HERE / "report_figures"
SETPOINTS = [3.0, 5.0, 7.0, 9.0, 11.0, 16.0]
ROLE = {3.0: "train", 5.0: "interp.", 7.0: "train", 9.0: "interp.", 11.0: "train", 16.0: "extrap."}
MATS = ["foam", "rubber", "cork", "wood", "felt", "glass"]
COL = dict(zip(MATS, plt.cm.tab10(np.arange(6))))


def load(path):
    return [json.loads(line) for line in open(path)] if path.exists() else []


def main():
    rows = load(RES / "gate_a/expert_runs.jsonl")
    old = load(RES / "gate_a_old_gains/expert_runs.jsonl")
    fig, ax = plt.subplots(figsize=(9, 5))
    rng = np.random.default_rng(0)
    for i, sp in enumerate(SETPOINTS):
        r = [x for x in rows if x["setpoint"] == sp]
        err = np.array([x["tracking_error"] for x in r])
        for x in r:
            ax.scatter(i + rng.uniform(-0.12, 0.12), x["tracking_error"], s=14, color=COL[x["material"]], zorder=3)
        ax.errorbar(i + 0.25, err.mean(), err.std(ddof=1), fmt="ks", ms=5, capsize=3, zorder=4)
        p90 = np.percentile(err, 90)
        ax.hlines(p90, i - 0.3, i + 0.3, color="red", lw=2, zorder=5)
        ax.text(i + 0.32, p90, f"p90 {p90:.2f}", color="red", fontsize=8, va="center")
        if old:
            o = np.array([x["tracking_error"] for x in old if x["setpoint"] == sp])
            ax.scatter(i - 0.35 + rng.uniform(-0.05, 0.05, len(o)), o, s=8, color="0.6", marker="x", zorder=2)
    for m in MATS:
        ax.scatter([], [], color=COL[m], s=14, label=m)
    ax.scatter([], [], color="0.6", marker="x", s=8, label="old gains (reference)")
    ax.plot([], [], color="red", lw=2, label="p90 = success reference")
    ax.set_xticks(range(6), [f"{sp:g} N\n{ROLE[sp]}" for sp in SETPOINTS])
    ax.set(ylabel="tracking error |load - setpoint| (N)", title="Gate A: scripted expert, 6 materials x 3 scenes per setpoint")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "expert_tracking_per_setpoint.png", dpi=130)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 2]})
    for x in rows:
        ax[0].scatter(x["setpoint"] + rng.uniform(-0.25, 0.25), x["mean_load"], s=12, color=COL[x["material"]])
    ax[0].plot([0, 17], [0, 17], "k:", lw=1)
    ax[0].set(xlabel="setpoint (N)", ylabel="mean load over contact (N)", title="achieved vs commanded (expert)")
    for sp, c in zip(SETPOINTS, plt.cm.viridis(np.linspace(0, 0.9, 6))):
        x = next(r for r in rows if r["setpoint"] == sp and r["seed"] == 3000)
        t = np.arange(len(x["loads"])) / 10
        ax[1].plot(t, x["loads"], color=c, lw=1, label=f"{sp:g} N")
        ax[1].axhline(sp, color=c, ls=":", lw=0.8)
    ax[1].set(xlabel="time (s)", ylabel="load cell (N)", title="load traces, one scene (wood, seed 3000), every setpoint")
    ax[1].legend(fontsize=8, ncol=6)
    fig.tight_layout()
    fig.savefig(FIG / "expert_force_vs_setpoint.png", dpi=130)
    print("wrote", FIG / "expert_tracking_per_setpoint.png", FIG / "expert_force_vs_setpoint.png")


if __name__ == "__main__":
    main()
