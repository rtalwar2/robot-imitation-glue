"""rollout_load_traces.png: load over time of the rollout-video runs (results/video_traces.json, rollout_videos.py):
the 4 models on the same scene at each video setpoint, and each model's worst-tracking rollout.

    python report_figures/scripts/rollout_traces_plot.py     (from wipe_force_sim/)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
COL = {"wf_100": "tab:blue", "wf_c_100": "tab:orange", "wf_imp_100": "tab:cyan", "wf_imp_c_100": "tab:red"}
NAME = {"wf_100": "ctrl, perfect", "wf_c_100": "instr, perfect", "wf_imp_100": "ctrl, imperfect", "wf_imp_c_100": "instr, imperfect"}


def main():
    t = json.loads((HERE / "results/video_traces.json").read_text())
    sps = sorted({float(k.split("@")[1]) for k in t["runs"] if "@" in k})
    fig, ax = plt.subplots(len(sps) + 1, 1, figsize=(11, 3 * (len(sps) + 1)), sharex=True)
    for a, sp in zip(ax, sps):
        for m in COL:
            r = t["runs"][f"{m}@{sp:g}"]
            a.plot(np.arange(len(r["loads"])) / 10, r["loads"], color=COL[m], lw=1,
                   label=f"{NAME[m]} (err {r['tracking_error'] if r['tracking_error'] is None else round(r['tracking_error'], 2)} N)")
        a.axhline(sp, color="k", ls=":", lw=1)
        a.set(ylabel="load (N)", title=f"{sp:g} N, same scene ({t['split']} #{t['rollout']}, {r['material']})")
        a.legend(fontsize=7, ncol=2)
    for m in COL:
        r = t["runs"][f"worst_{m}"]
        ax[-1].plot(np.arange(len(r["loads"])) / 10, r["loads"], color=COL[m], lw=1,
                    label=f"{NAME[m]}: {r['setpoint']:g} N, seed {r['seed']}")
        ax[-1].axhline(r["setpoint"], color=COL[m], ls=":", lw=0.8)
    ax[-1].set(xlabel="time (s)", ylabel="load (N)", title="each model's worst-tracking rollout (dotted: its setpoint)")
    ax[-1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / "report_figures/rollout_load_traces.png", dpi=120)
    print("wrote rollout_load_traces.png")


if __name__ == "__main__":
    main()
