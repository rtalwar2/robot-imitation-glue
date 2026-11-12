"""M1-L (pre-registered in README, 2026-11-12): push LOCATION in the per-push snap hazard.

h1 (stochastic_snap.py): out -> {out, partly in, seated} by sigma(a0 + b0 (peak - 60) / 10), split by sigma(q);
partly in -> seated by sigma(a1 + b1 (peak - 60) / 10).
h3 adds c1 * (dist - 15) / 5 to the partly-in -> seated logit, dist = xy distance (mm) between this push's TCP (at its
model-force peak) and the TCP of the push that made the plug partly in: pushing elsewhere (the operator's opposite-side
push) vs pushing the same spot again (what the policies do).

Data: the 6 fit demos (state after every push, from the seat labels) and the labelled real policy rollouts (final
label only: n / p / s). One forward pass handles both: the state is out, partly in (made by push k), or seated; demos
condition on the observed state after each push, rollouts only on the final one.

    uv run --frozen python plug_twin/push_location.py
outputs: out/push_location.json
"""

import glob
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, "plug_twin")
import oracle_reduced as base  # noqa: E402
import stochastic_snap as ss  # noqa: E402

EVAL_SETS = ["datasets/eval_plugs/lerobot_seat_wrist_scene", "datasets/eval_plugs/lerobot_rel_wrist_scene",
             "datasets/eval_plugs/dit_dino_rel_wrist_scene", "datasets/eval_plugs_big_round_black_2026-11-10"]  # fmt: skip
LABEL_STATE = {"n": 0, "p": 1, "s": 2}
N_FOLDS = 5


def segment_pushes(fz, release):
    on = np.r_[False, fz[release:] > ss.PUSH_N, False].astype(int)
    starts = np.flatnonzero(np.diff(on) == 1) + release
    ends = np.flatnonzero(np.diff(on) == -1) + release
    merged = []
    for s, e in ((s, e) for s, e in zip(starts, ends) if e - s >= 2):
        if merged and s - merged[-1][1] < 3:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def push_table(fp, xy, z, pushes):
    """(peak model force, xy at the peak) per push."""
    k, z_c = fp
    force = k * np.clip(z_c - z, 0.0, None)
    out = []
    for s, e in pushes:
        t = s + int(np.argmax(force[s:e]))
        out.append((float(force[t]), xy[t].copy()))
    return out


def load_rollouts():
    rows = []
    for d in EVAL_SETS:
        labels = {}
        for line in open(f"{d}/rollout_labels.jsonl"):
            r = json.loads(line)
            if r.get("label") in LABEL_STATE:
                labels[int(r["episode"])] = r
        f = pd.concat(pd.read_parquet(p, columns=["episode_index", "frame_index", "robot_pose", "wrench_corrected",
                                                  "gripper_state"]) for p in glob.glob(f"{d}/data/*/*.parquet"))  # fmt: skip
        for e, g in f.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
            if int(e) not in labels:
                continue
            pose = np.stack(g.robot_pose).astype(float)
            grip = np.stack(g.gripper_state).ravel() * 1000
            fz = np.stack(g.wrench_corrected)[:, 2].astype(float)
            opened = np.flatnonzero(grip > np.median(grip[:40]) + 3)
            release = int(opened[0]) if len(opened) else len(grip)
            lab = labels[int(e)]
            rows.append({"set": d.split("/")[-1], "episode": int(e), "y": LABEL_STATE[lab["label"]],
                         "policy": lab["checkpoint"].split("/train/plugs/")[-1].split("/")[0],
                         "xy": pose[:, :2] * 1000, "z": pose[:, 2] * 1000,
                         "pushes": segment_pushes(fz, release) if release < len(grip) else []})  # fmt: skip
    return rows


def forward(h, table, observed=None, final=None):
    """log-likelihood. observed: state after each push (demos); final: the state at the end (rollouts)."""
    a0, b0, q, a1, b1, c1 = h
    sig = ss._sig
    p0, p1, p2 = 1.0, np.zeros(len(table)), 0.0  # out, partly in made by push k, seated
    ll = 0.0
    for j, (peak, xy) in enumerate(table):
        f = (peak - 60) / 10
        if j:
            dist = np.array([np.hypot(*(xy - table[k][1])) for k in range(j)])
            ps = sig(a1 + b1 * f + c1 * (dist - 15) / 5)
            p2 += float(p1[:j] @ ps)
            p1[:j] *= 1 - ps
        adv = sig(a0 + b0 * f) * p0
        p1[j] += adv * (1 - sig(q))
        p2 += adv * sig(q)
        p0 -= adv
        if observed is not None:
            y = observed[j]
            keep = [p0, p1.sum(), p2][y]
            ll += np.log(max(keep, 1e-12))
            p0, p2 = (p0 if y == 0 else 0.0), (p2 if y == 2 else 0.0)
            if y != 1:
                p1[:] = 0
            tot = p0 + p1.sum() + p2
            p0, p1, p2 = p0 / tot, p1 / tot, p2 / tot
    if final is not None:
        ll += np.log(max([p0, p1.sum(), p2][final], 1e-12))
    return float(ll)


def demo_items(fp):
    eps = ss.load()
    return [(push_table(fp, eps[e].xy, eps[e].z, eps[e].pushes), eps[e].outcomes) for e in base.FIT]


def total_nll(h, demos, rollouts):
    return -(sum(forward(h, t, observed=o) for t, o in demos) + sum(forward(h, t, final=y) for t, y in rollouts))


def fit(demos, rollouts, with_c1):
    def obj(x):
        h = x if with_c1 else np.r_[x, 0.0]
        return total_nll(h, demos, rollouts) + np.sum(x**2) / (2 * ss.PRIOR_SD**2)

    x = minimize(obj, np.zeros(6 if with_c1 else 5), method="Nelder-Mead",
                 options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-8}).x  # fmt: skip
    return x if with_c1 else np.r_[x, 0.0]


def main():
    eps = ss.load()
    fp = ss.fit_force([eps[e] for e in base.FIT])
    demos = demo_items(fp)
    rows = load_rollouts()
    roll = [(push_table(fp, r["xy"], r["z"], r["pushes"]), r["y"]) for r in rows]
    print(len(rows), "rollouts:", {k: sum(r["y"] == v for r in rows) for k, v in LABEL_STATE.items()},
          "pushes/rollout", round(np.mean([len(t) for t, _ in roll]), 1))  # fmt: skip
    folds = np.arange(len(rows)) % N_FOLDS
    cv = {"h1": [], "h3": []}
    c1s = []
    for f in range(N_FOLDS):
        train = [roll[i] for i in range(len(rows)) if folds[i] != f]
        test = [roll[i] for i in range(len(rows)) if folds[i] == f]
        for name, with_c1 in (("h1", False), ("h3", True)):
            h = fit(demos, train, with_c1)
            cv[name] += [forward(h, t, final=y) for t, y in test]
            if with_c1:
                c1s.append(float(h[5]))
        print("fold", f, "c1", round(c1s[-1], 3), flush=True)
    h_demo = fit(demos, [], False)  # the M1-S h1 refitted the same way: demos only
    demo_only = [forward(h_demo, t, final=y) for t, y in roll]
    h1_all, h3_all = fit(demos, roll, False), fit(demos, roll, True)
    res = {
        "n_rollouts": len(rows), "force_params": fp.tolist(),
        "cv_loglik_per_rollout": {k: float(np.mean(v)) for k, v in cv.items()},
        "c1_per_fold": c1s, "demo_only_h1_loglik_per_rollout": float(np.mean(demo_only)),
        "baseline_label_freq_loglik": float(np.mean([np.log(np.mean([r["y"] == y for r in rows])) for r in rows
                                                    for y in [r["y"]]])),  # fmt: skip
        "h1_all": dict(zip(ss.H_NAMES, map(float, h1_all))), "h3_all": dict(zip(ss.H_NAMES, map(float, h3_all))),
    }
    adopt = res["cv_loglik_per_rollout"]["h3"] > res["cv_loglik_per_rollout"]["h1"] and sum(c > 0 for c in c1s) >= 4
    res["ADOPT_h3"] = bool(adopt)
    # what each model says about the rollouts: P(final state) per rollout
    for name, h in (("demo_only_h1", h_demo), ("h1_all", h1_all), ("h3_all", h3_all)):
        P = np.array([[np.exp(forward(h, t, final=s)) for s in range(3)] for t, _ in roll])
        res[name + "_mean_P_final"] = P.mean(0).round(3).tolist()
    res["observed_final_freq"] = [float(np.mean([r["y"] == s for r in rows])) for s in range(3)]
    res["rollouts"] = [{"set": r["set"], "episode": r["episode"], "policy": r["policy"], "y": r["y"],
                        "n_pushes": len(t)} for r, (t, _) in zip(rows, roll)]  # fmt: skip
    print(json.dumps({k: v for k, v in res.items() if k != "rollouts"}, indent=1))
    json.dump(res, open("plug_twin/out/push_location.json", "w"), indent=1)


if __name__ == "__main__":
    main()
