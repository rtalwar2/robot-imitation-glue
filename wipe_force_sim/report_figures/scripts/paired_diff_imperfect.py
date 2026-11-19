"""Paired tracking-error difference, instrumented - control, imperfect F/T only, per setpoint.

    python3 paired_diff_imperfect.py <summary.json> <out.png> [imperfect|perfect]

(Copied from ~/atlas_scratch/paired_diff_imperfect.py, 2026-11-18; the optional third argument, default imperfect,
plots the perfect-F/T pair instead.)

Input: otter:~/robot-imitation-glue-plugs/wipe_force_sim/results/analysis/summary.json @ 4a1843b
(pairs.imperfect: diff_mean and 95% bootstrap CI over scenes; glitched pairs dropped, as in analyze.py).
Negative = the instrumented arm tracks better.
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SETPOINTS = ["3", "5", "7", "9", "11", "16"]
ROLE = {"3": "train", "5": "interp.", "7": "train", "9": "interp.", "11": "train", "16": "extrap."}


def main(src, out, ft="imperfect"):
    pairs = json.load(open(src))["pairs"][ft]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axhline(0, color="0.4", lw=1, ls="--", zorder=1)
    for i, sp in enumerate(SETPOINTS):
        p = pairs[sp]
        m, (lo, hi) = p["diff_mean"], p["diff_ci"]
        excl = lo > 0 or hi < 0
        c = "tab:red" if excl else "0.25"
        ax.errorbar(i, m, [[m - lo], [hi - m]], fmt="o", color=c, ms=7, capsize=4, lw=1.5, zorder=3)
        ax.text(i + 0.12, m, f"{m:+.2f}\n[{lo:+.2f}, {hi:+.2f}]\nn={p['n']}", fontsize=7.5, va="center", color=c)
        print(f"{sp} N: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] n={p['n']}")
    ax.set_xticks(range(len(SETPOINTS)), [f"{sp} N\n{ROLE[sp]}" for sp in SETPOINTS])
    ax.set_xlim(-0.5, len(SETPOINTS) - 0.1)
    ax.set_ylabel("tracking error, instr − ctrl (N)\nmean, 95% CI over scenes")
    ax.set_title(f"{ft.capitalize()} F/T: paired difference per scene (instrumented − control)")
    ax.text(0.01, 0.02, "below 0 = instrumented tracks better;  red = CI excludes 0 (uncorrected)",
            transform=ax.transAxes, fontsize=7.5, color="0.3")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
