"""height_step.png: test B (REPORT §12): load of the step rollout minus its paired no-step reference, aligned to the
plate-height step (rows: setpoints; columns: +1.5 / -1.5 mm), the 2 perfect-F/T models and the scripted expert
(mean, pointwise 95% CI = mean +- 1.96 SE over scenes; results/height_step/summary.json, primary scenes).

    python report_figures/scripts/height_step_plot.py     (from wipe_force_sim/)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
COL = {"wf_100": "tab:blue", "wf_c_100": "tab:orange", "expert": "k"}
NAME = {"wf_100": "control", "wf_c_100": "instrumented", "expert": "expert"}


def main():
    s = json.loads((HERE / "results/height_step/summary.json").read_text())["primary"]["per_model"]
    sps, mms = ["3", "7", "11"], ["+1.5", "-1.5"]
    fig, ax = plt.subplots(len(sps), len(mms), figsize=(12, 9), sharex=True, sharey=True)
    t = (np.arange(130) - 30) / 10
    for i, sp in enumerate(sps):
        for j, mm in enumerate(mms):
            a = ax[i, j]
            for m in COL:
                r = s[m][f"{sp}N_{mm}mm"]
                D = np.full((len(r["per_scene"]), 130), np.nan)
                for k, p in enumerate(r["per_scene"]):
                    D[k, :len(p["d"])] = p["d"]
                n = np.sum(~np.isnan(D), 0)
                mean = np.nanmean(D, 0)
                se = np.nanstd(D, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
                mean[n < 3] = np.nan
                a.plot(t, mean, color=COL[m], lw=1.3, label=f"{NAME[m]} (n={r['n_scenes']}, err3 {r['err3']['mean']:+.2f} N)")
                a.fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=COL[m], alpha=0.15, lw=0)
            a.axvline(0, color="k", lw=0.8)
            a.axhline(0, color="k", lw=0.5)
            a.set_title(f"{sp} N, plate {mm} mm", fontsize=10)
            a.legend(fontsize=7)
    for a in ax[:, 0]:
        a.set_ylabel("load - paired no-step load (N)")
    for a in ax[-1]:
        a.set_xlabel("time from the plate-height step (s)")
    fig.suptitle("Test B: mid-wipe plate-height step (+ = towards the tool)")
    fig.tight_layout()
    out = HERE / "report_figures/height_step.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
