"""command_switch.png: closed-loop command switch (REPORT §10, switch_eval.py / switch_analyze.py).

    python report_figures/scripts/command_switch_plot.py     (from wipe_force_sim/)

Rows: 3 -> 11 N and 11 -> 3 N; columns: the 4 models. Load aligned to the switch (each control aligned to its own
switch moment, first contact + 10 s), mean over the scenes used in results/switch/summary.json (primary: glitch scenes
out) with a pointwise 95% CI (mean +- 1.96 SE; each trace counted only up to its own contact end). Grey: the analysis
window starts at +3 s. Dotted: the old and new setpoints. Bottom rows: tool height above the plate
around the switch (the lift at the end, to ~30 mm, is clipped).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from switch_analyze import DIRECTIONS, RUNS, contact_end, load_rows  # noqa: E402

NAME = {"wf_100": "ctrl, perfect F/T", "wf_c_100": "instr, perfect F/T", "wf_imp_100": "ctrl, imperfect F/T",
        "wf_imp_c_100": "instr, imperfect F/T"}
PRE, POST = 100, 150  # steps shown before / after the switch


def aligned(r, key):
    x = np.full(PRE + POST, np.nan)
    s, end = r["switch_idx"], contact_end(r)
    v = np.asarray(r[key], float)
    for j, k in enumerate(range(s - PRE, s + POST)):
        if r["contact_idx"] <= k <= end:
            x[j] = v[k]
    return x


def band(ax, X, color, label):
    X = np.array(X)
    n = np.sum(~np.isnan(X), 0)
    m = np.nanmean(X, 0)
    se = np.nanstd(X, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
    m[n < 5] = np.nan
    t = np.arange(-PRE, POST) / 10
    ax.plot(t, m, color=color, lw=1.4, label=label)
    ax.fill_between(t, m - 1.96 * se, m + 1.96 * se, color=color, alpha=0.2, lw=0)


def main():
    summ = json.loads((HERE / "results/switch/summary.json").read_text())["primary"]
    fig, ax = plt.subplots(4, len(RUNS), figsize=(4.2 * len(RUNS), 12), sharex=True, sharey="row")
    for j, run in enumerate(RUNS):
        rows = load_rows(run)
        for i, (d, (a, b)) in enumerate(DIRECTIONS.items()):
            s = summ[run][d]
            used = [tuple(x["scene"].split("#")) for x in s["per_scene"]]
            used = [(sp, int(k)) for sp, k in used]
            for key, axr in (("loads", ax[i, j]), ("height_mm", ax[2 + i, j])):
                band(axr, [aligned(rows[(*u, a, b)], key) for u in used], "k", f"switch {d}")
                band(axr, [aligned(rows[(*u, a, None)], key) for u in used], "tab:blue", f"control {a:g} N (old)")
                band(axr, [aligned(rows[(*u, b, None)], key) for u in used], "tab:red", f"control {b:g} N (new)")
                axr.axvline(0, color="k", lw=0.8)
                axr.axvspan(3, POST / 10, color="0.9", zorder=-1)
            for sp in (a, b):
                ax[i, j].axhline(sp, color="k", ls=":", lw=0.8)
            ax[i, j].set_title(f"{NAME[run]}, {d} N\nfraction {s['fraction_mean']:.2f} "
                               f"[{s['fraction_ci'][0]:.2f}, {s['fraction_ci'][1]:.2f}], n={s['n_scenes']}", fontsize=9)
            ax[2 + i, j].set_title(f"{NAME[run]}, {d} N: tool height", fontsize=9)
    ax[0, 0].set_ylabel("load (N)")
    ax[1, 0].set_ylabel("load (N)")
    ax[2, 0].set_ylim(-8, 8)  # the lift at the end (to ~30 mm) is off scale
    ax[2, 0].set_ylabel("tool height above plate (mm)")
    ax[3, 0].set_ylabel("tool height above plate (mm)")
    for a in ax[-1]:
        a.set_xlabel("time from switch (s)")
    for a in ax[:, 0]:
        a.legend(fontsize=7, loc="upper left")
    fig.suptitle("Closed-loop command switch at first contact + 10 s (mean, 95% CI over scenes; grey: analysis window)")
    fig.tight_layout()
    out = HERE / "report_figures/command_switch.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
