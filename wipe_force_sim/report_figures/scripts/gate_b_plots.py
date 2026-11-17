"""Gate B figures.

    python report_figures/scripts/gate_b_plots.py --dataset ../datasets/wipe_force_sim/wipe_force_100   (from wipe_force_sim/)

demo_keyframes_per_setpoint.png  the expert at 3, 7 and 11 N on one scene (results/demo_keyframes.npz from demo_videos.py):
                            4 keyframes (approach, first contact, mid-wipe, end of contact) of scene + wrist view per setpoint, and the three load traces
dataset_load_per_setpoint.png  the 100 demos (collect_log.json + the dataset's instrumentation column): per training
                            setpoint, the load on contact frames (histogram) and each demo's tracking error
dataset_ft_vs_load.png      wrist fx, fy, fz in observation.state vs the load cell on contact frames, perfect and
                            imperfect F/T
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
FIG = HERE / "report_figures"
SP_COL = {3.0: "tab:blue", 7.0: "tab:orange", 11.0: "tab:green"}


def keyframes():
    d = np.load(HERE / "results/demo_keyframes.npz")
    sps, idx = d["setpoints"], d["idx"]
    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(len(sps) + 1, idx.shape[1], height_ratios=[1] * len(sps) + [0.9])
    names = ["approach", "first contact", "mid-wipe", "end of contact"]
    for i, sp in enumerate(sps):
        for j, t in enumerate(idx[i]):
            img = d["scene"][i, j].copy()
            w = d["wrist"][i, j]
            img[:w.shape[0], -w.shape[1]:] = w  # wrist view inset, top right
            a = fig.add_subplot(gs[i, j])
            a.imshow(img)
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(f"{names[j]}: t = {t / 10:.1f} s, load {d['loads'][i, t]:.1f} N", fontsize=9)
            if j == 0:
                a.set_ylabel(f"setpoint {sp:g} N", fontsize=11, color=SP_COL[float(sp)])
    a = fig.add_subplot(gs[-1, :])
    for i, sp in enumerate(sps):
        a.plot(np.arange(d["loads"].shape[1]) / 10, d["loads"][i], color=SP_COL[float(sp)], lw=1, label=f"{sp:g} N")
        a.axhline(sp, color=SP_COL[float(sp)], ls=":", lw=0.8)
    a.set(xlabel="time (s)", ylabel="load cell (N)",
          title=f"expert on one scene ({d['material']}, seed {int(d['seed'])}) at the 3 training setpoints")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "demo_keyframes_per_setpoint.png", dpi=110)


def frames(root: Path) -> dict:
    ts = [pq.read_table(f) for f in sorted((root / "data").glob("*/*.parquet"))]
    col = lambda n: np.concatenate([np.stack(t[n].to_numpy(zero_copy_only=False)) for t in ts])  # noqa: E731
    return {"state": col("observation.state"), "inst": col("instrumentation"), "ft_imp": col("ft_imperfect")}


def dataset_plots(root: Path):
    log = json.loads((root / "collect_log.json").read_text())
    d = frames(root)
    load, cmd = d["inst"][:, 0], d["state"][:, 27]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for sp, c in SP_COL.items():
        m = (cmd == sp) & (load > 0.5)
        ax[0].hist(load[m], bins=np.arange(0, 18, 0.25), color=c, alpha=0.6, label=f"{sp:g} N ({m.sum()} contact frames)")
        ax[0].axvline(sp, color=c, ls=":")
        err = [r["tracking_error"] for r in log["kept"] if r["setpoint"] == sp]
        ax[1].scatter(np.full(len(err), sp) + np.random.default_rng(0).uniform(-0.4, 0.4, len(err)), err, s=10, color=c)
    ax[0].set(xlabel="load cell on contact frames (N)", ylabel="frames", title="demo load per training setpoint")
    ax[0].legend(fontsize=8)
    ax[1].set(xlabel="setpoint (N)", ylabel="tracking error (N)", title="tracking error per demo", xticks=list(SP_COL))
    fig.tight_layout()
    fig.savefig(FIG / "dataset_load_per_setpoint.png", dpi=120)

    contact = load > 0.5
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for k, name in enumerate(["fx", "fy", "fz"]):
        p, q = d["state"][contact, 9 + k], d["ft_imp"][contact, k]
        ax[k].scatter(load[contact][::10], p[::10], s=2, alpha=0.4, label="perfect F/T")
        ax[k].scatter(load[contact][::10], q[::10], s=2, alpha=0.4, label="imperfect F/T")
        ax[k].set(xlabel="load cell (N)", ylabel=f"{name} in observation.state (N)", title=f"{name} vs load, contact frames (every 10th)")
    ax[0].legend(fontsize=8, markerscale=4)
    fig.tight_layout()
    fig.savefig(FIG / "dataset_ft_vs_load.png", dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    args = ap.parse_args()
    keyframes()
    dataset_plots(args.dataset)
    print("wrote demo_keyframes_per_setpoint.png, dataset_load_per_setpoint.png, dataset_ft_vs_load.png")


if __name__ == "__main__":
    main()
