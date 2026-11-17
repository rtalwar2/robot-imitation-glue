"""Normalisation check (PLAN §2a lessons, §7 step 4): the MIN_MAX ranges the policies will be trained with.

    python norm_check.py --src ../datasets/wipe_force_sim/wipe_force_100 --out results/norm_check.json

For each of the 4 arms' datasets: observation.state and (relative) action min / max per dimension from
meta/stats.json, the widest |value| (a glitch would show as a range far beyond the physics), and where the
evaluation commands land after MIN_MAX to [-1, 1] (the command is constant per episode, 3-11 N in training).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from policy_obs import COMMAND, STATE_NAMES

EVAL_SETPOINTS = [3.0, 5.0, 7.0, 9.0, 11.0, 16.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = {}
    for suffix in ("", "_c", "_imp", "_imp_c"):
        root = args.src.with_name(args.src.name + suffix)
        st = json.loads((root / "meta/stats.json").read_text())
        s_min, s_max = np.array(st["observation.state"]["min"]), np.array(st["observation.state"]["max"])
        a_min, a_max = np.array(st["action"]["min"]), np.array(st["action"]["max"])
        lo, hi = s_min[COMMAND], s_max[COMMAND]
        out[root.name] = {
            "state_range": {n: [round(float(a), 4), round(float(b), 4)] for n, a, b in zip(STATE_NAMES, s_min, s_max)},
            "action_range_relative": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(a_min, a_max)],
            "max_abs_state": round(float(np.abs(np.r_[s_min, s_max]).max()), 3),
            "max_abs_ft_force": round(float(np.abs(np.r_[s_min[9:12], s_max[9:12]]).max()), 3),
            "command_minmax_normalised": {f"{sp:g}": round(float(2 * (sp - lo) / (hi - lo) - 1), 3) for sp in EVAL_SETPOINTS},
        }
        o = out[root.name]
        print(f"{root.name:24s} action dim {len(a_min)}  max|state| {o['max_abs_state']}  F/T force range "
              f"{np.round(s_min[9:12], 2)} .. {np.round(s_max[9:12], 2)}  command -> {o['command_minmax_normalised']}")
        if len(a_min) == 10:
            print(f"{'':24s} load channel range {a_min[9]:.2f} .. {a_max[9]:.2f} N")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
