"""Build the 4 arms' datasets from the collected one (PLAN §3 arms, §7 step 4).

    python make_variants.py --src ../datasets/wipe_force_sim/wipe_force_100

  <src>                  control, perfect F/T       (the collected dataset, unchanged)
  <src>_c                instrumented, perfect F/T  action = [action(9), load(1)]
  <src>_imp              control, imperfect F/T     observation.state[9:15] = the `ft_imperfect` column
  <src>_imp_c            instrumented, imperfect F/T

Copies of the source: same episodes, frames and videos. Only observation.state's F/T slots (imperfect) and the
action width (instrumented) change; the load cell (the extra action channel) is exact in both. The changed feature's
per-episode stats (meta/episodes) and global stats (meta/stats.json) are recomputed; the global action stats are then
the RELATIVE-action stats again (write_relative_action_stats passes the load channel through unchanged).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from collect import DROP_N_LAST, HORIZON, N_OBS_STEPS
from policy_obs import EEF_POSE_KEY, FT, STATE_KEY

QUANTILES = (1, 10, 50, 90, 99)


def _stats(v: np.ndarray) -> dict[str, list]:
    v = v.astype(np.float64)
    out = {"min": v.min(0), "max": v.max(0), "mean": v.mean(0), "std": v.std(0)}
    out.update({f"q{q:02d}": np.quantile(v, q / 100, axis=0) for q in QUANTILES})
    return {k: x.tolist() for k, x in out.items()}


def _set_column(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    col = pa.array(list(values.astype(np.float32)), type=pa.list_(pa.float32(), values.shape[1]))
    return table.set_column(table.column_names.index(name), name, col)


def rewrite(root: Path, feature: str, fn) -> None:
    """feature := fn(table) in every data file; recompute its per-episode and global stats."""
    per_episode, everything = {}, []
    for f in sorted((root / "data").glob("*/*.parquet")):
        t = pq.read_table(f)
        new = fn(t)
        t = _set_column(t, feature, new)
        pq.write_table(t, f)
        eps = t["episode_index"].to_numpy()
        for ep in np.unique(eps):
            per_episode[int(ep)] = _stats(new[eps == ep])
        everything.append(new)
    for f in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        t = pq.read_table(f)
        eps = t["episode_index"].to_numpy()
        for stat in per_episode[int(eps[0])]:
            name = f"stats/{feature}/{stat}"
            if name in t.column_names:
                col = pa.array([per_episode[int(e)][stat] for e in eps], type=t.schema.field(name).type)
                t = t.set_column(t.column_names.index(name), name, col)
        pq.write_table(t, f)
    stats_path = root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    all_values = np.concatenate(everything)
    stats[feature] = {**_stats(all_values), "count": [int(len(all_values))]}
    stats_path.write_text(json.dumps(stats, indent=4))


def stack(t: pa.Table, name: str) -> np.ndarray:
    return np.stack(t[name].to_numpy(zero_copy_only=False))


def imperfect(t: pa.Table) -> np.ndarray:
    s = stack(t, STATE_KEY).copy()
    s[:, FT] = stack(t, "ft_imperfect")
    return s


def instrumented(t: pa.Table) -> np.ndarray:
    return np.c_[stack(t, "action"), stack(t, "instrumentation")[:, 0]]


def make(src: Path, dst: Path, imp: bool, inst: bool) -> None:
    from robot_imitation_glue.lerobot_dataset.relative_action_stats import write_relative_action_stats

    if dst.exists():
        raise SystemExit(f"{dst} exists; never overwrite a dataset in place")
    shutil.copytree(src, dst)
    info_path = dst / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    if imp:
        rewrite(dst, STATE_KEY, imperfect)
    if inst:
        rewrite(dst, "action", instrumented)
        info["features"]["action"]["shape"] = [10]
        info["features"]["action"]["names"] = list(info["features"]["action"]["names"]) + ["load"]
    info_path.write_text(json.dumps(info, indent=4))
    write_relative_action_stats(dst, HORIZON, N_OBS_STEPS, DROP_N_LAST, state_key=EEF_POSE_KEY, pose_layout="rot6d")
    (dst / "variant.json").write_text(json.dumps({"source": src.name, "imperfect_ft": imp, "instrumented": inst}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    args = ap.parse_args()
    for suffix, imp, inst in (("_c", False, True), ("_imp", True, False), ("_imp_c", True, True)):
        make(args.src, args.src.with_name(args.src.name + suffix), imp, inst)
        print("built", args.src.name + suffix)


if __name__ == "__main__":
    main()
