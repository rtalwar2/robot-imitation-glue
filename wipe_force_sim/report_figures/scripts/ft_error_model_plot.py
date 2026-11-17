"""Figure: the fitted F/T error model, real (bottle eval free air) vs simulated.

    python report_figures/scripts/ft_error_model_plot.py     (from wipe_force_sim/)

(a) Free-air force error traces (|F| of ft - ft_bias, the observation in free air = the whole error) of real bottle
    rollouts before their first contact, and the model's simulated error along the SAME orientation trajectories
    (fitted w and global offset c, fresh draws of the zeroing residual, drift and AR(1) noise).
(b) Per-episode error level: real free-air offsets per axis vs the model's draws.
(c) The model applied in the wiping sim: one Gate A expert episode at 3 N, wrist F_z perfect vs imperfect, with the
    load cell.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import ft_error_model as fem  # noqa: E402
from ft_noise import FTErrorModel  # noqa: E402

OUT = HERE / "report_figures/ft_error_model_real_vs_sim.png"


def main():
    eps = fem.load_episodes(fem.EVAL_ROOT)
    masks, _ = fem.free_air_masks(eps, None)
    fem.W_FORCE = fem.fit(eps, masks, slice(0, 3), "force")["theta"]
    masks, seg = fem.free_air_masks(eps, fem.W_FORCE)
    fit = fem.fit(eps, masks, slice(0, 3), "force")
    model = FTErrorModel()
    p = model.params["force"]
    c = np.array(p["global_offset_c"])
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    picks = [k for k, s in enumerate(seg) if s["pre"] >= 60][:200]
    picks = list(rng.choice(picks, 5, replace=False))
    colors = plt.cm.tab10(np.arange(5))
    for col, k in zip(colors, picks):
        e = eps[k]
        n = seg[k]["pre"]
        real = np.linalg.norm(e["obs"][:n, :3], axis=1)
        orient = np.einsum("tja,j->ta", e["R"][:n], fem.W_FORCE)
        eps_e = rng.normal(0, p["zeroing_residual_sd"])
        drift = rng.normal(p["drift_per_s_mean"], p["drift_per_s_sd"])
        noise = np.zeros(3)
        sim = []
        for t in range(n):
            sim.append(orient[t] + c + eps_e + drift * t / 10 + noise)
            noise = np.array(p["noise_lag1_autocorr"]) * noise + np.sqrt(1 - np.array(p["noise_lag1_autocorr"]) ** 2) * rng.normal(0, p["noise_sd"])
        t = np.arange(n) / 10
        ax[0].plot(t, real, color=col, lw=1.4)
        ax[0].plot(t, np.linalg.norm(np.array(sim), axis=1), color=col, lw=1.0, ls="--")
    ax[0].plot([], [], "k-", label="real (bottle eval, free air)")
    ax[0].plot([], [], "k--", label="model, same orientations")
    ax[0].set(xlabel="time from episode start (s)", ylabel="|F| error in free air (N)",
              title="(a) free-air force error: 5 real rollouts vs model")
    ax[0].legend(fontsize=8)

    offs = fit["offsets"]
    draws = c + rng.normal(0, p["zeroing_residual_sd"], size=(len(offs), 3))
    pos = np.arange(3)
    vp = ax[1].violinplot([offs[:, i] for i in range(3)], positions=pos - 0.18, widths=0.32, showmedians=True)
    vs = ax[1].violinplot([draws[:, i] for i in range(3)], positions=pos + 0.18, widths=0.32, showmedians=True)
    for b in vs["bodies"]:
        b.set_facecolor("tab:orange")
    ax[1].set_xticks(pos, ["Fx", "Fy", "Fz"])
    ax[1].set(ylabel="per-episode free-air offset (N, TCP frame)", title=f"(b) episode offsets: real (blue, n={len(offs)}) vs model (orange)")

    # (c) the model in the wiping sim
    from wipe_env import WipeEnv, sample_episode
    from wipe_expert import WipeExpert
    env = WipeEnv(render=False)
    spec = sample_episode(5000, [5])
    env.reset(spec)
    model.reset(5000, spec.start_R)
    ex = WipeExpert(env, np.random.default_rng(5000), 3.0)
    load, fz, fz_i = [], [], []
    for _ in range(600):
        _, a, done = ex.act()
        env.step(a)
        _, R = env.tcp()
        w = env.wrench.copy()
        load.append(env.load)
        fz.append(w[2])
        fz_i.append(model.apply(w, R)[2])
        if done:
            break
    t = np.arange(len(load)) / 10
    ax[2].plot(t, load, "k", lw=1.2, label="load cell (exact)")
    ax[2].plot(t, fz, color="tab:blue", lw=1.0, label="wrist Fz, perfect")
    ax[2].plot(t, fz_i, color="tab:red", lw=1.0, label="wrist Fz, imperfect")
    ax[2].axhline(3.0, color="0.5", ls=":", lw=1)
    ax[2].set(xlabel="time (s)", ylabel="N", title="(c) wiping sim, expert at 3 N (glass, seed 5000)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
