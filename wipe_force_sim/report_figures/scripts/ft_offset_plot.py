"""ft_offset_dose_response.png: test A (REPORT §11): load bias (mean load - setpoint) vs the F/T fz offset in the policy
observation, per setpoint, both perfect-F/T models (mean, 95% bootstrap CI over scenes; results/ft_offset/summary.json).
Dashed: slope -1 through the 0 N-offset point (the policy fully regulates the MEASURED force); dotted: slope 0.

    python report_figures/scripts/ft_offset_plot.py     (from wipe_force_sim/)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
COL = {"wf_100": "tab:blue", "wf_c_100": "tab:orange"}
NAME = {"wf_100": "control", "wf_c_100": "instrumented"}


def main():
    s = json.loads((HERE / "results/ft_offset/summary.json").read_text())
    offs = np.array(s["offsets"])
    P = s["primary"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for a, sp in zip(ax, ["3", "7", "11"]):
        for k, m in enumerate(COL):
            r = P["per_model"][m][f"{sp}N"]
            mean = np.array([r["per_offset"][f"{o:g}"]["bias"]["mean"] for o in offs])
            ci = np.array([r["per_offset"][f"{o:g}"]["bias"]["ci"] for o in offs])
            x = offs + (k - 0.5) * 0.08
            a.errorbar(x, mean, yerr=[mean - ci[:, 0], ci[:, 1] - mean], color=COL[m], marker="o", capsize=3,
                       label=f"{NAME[m]}: slope {r['slope']['mean']:.2f} [{r['slope']['ci'][0]:.2f}, "
                             f"{r['slope']['ci'][1]:.2f}], n={r['slope']['n']}")
            b0 = mean[list(offs).index(0.0)]
            a.plot(offs, b0 - offs, color=COL[m], ls="--", lw=0.7)
            a.plot(offs, b0 + 0 * offs, color=COL[m], ls=":", lw=0.7)
        d = P["arm_difference"][f"{sp}N"]["instr_minus_ctrl_slope"]
        a.set_title(f"{sp} N  (instr - ctrl slope {d['mean']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}])", fontsize=10)
        a.set_xlabel("fz offset in the policy observation (N)")
        a.axhline(0, color="k", lw=0.5)
        a.legend(fontsize=7, loc="lower left")
    ax[0].set_ylabel("mean load - setpoint (N)")
    fig.suptitle("Test A: F/T offset dose-response (+ offset = sensor reads more press; dashed: slope -1, dotted: slope 0)")
    fig.tight_layout()
    out = HERE / "report_figures/ft_offset_dose_response.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
