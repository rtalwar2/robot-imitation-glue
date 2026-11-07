"""M1 ingredient: how the UR tracks its servo target, in free air and in contact (target vs measured TCP, vs force).

The open-loop replay of `target_pose` reproduces contact forces only if the twin models this tracking compliance:
in contact the target runs ahead of (below) the measured pose. Reads the raw demos only (no scene camera).
"""

import glob
import json
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "datasets/plugs_big_round_black_2026-11-06_sensors_light"
OUT = "plug_twin/out/tracking.json"
LAG = 3  # frames: free-air tracking lag found by the dataset audit (300 ms)


def main():
    frames = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{ROOT}/data/*/*.parquet")).sort_values("index")
    rows = []
    for episode, ep in frames.groupby("episode_index"):
        target = np.stack(ep.target_pose)[:, :3]
        measured = np.stack(ep.robot_pose)[:, :3]
        fz = np.stack(ep.wrench_corrected)[:, 2]
        # target of LAG frames earlier vs measured now: removes the pure free-air delay
        dz = (target[:-LAG, 2] - measured[LAG:, 2]) * 1000  # mm, < 0: target below the measured TCP
        rows.append(pd.DataFrame({"episode": episode, "fz": fz[LAG:], "dz_mm": dz}))
    data = pd.concat(rows)
    free = data[data.fz.abs() < 3]
    contact = data[data.fz < -10]  # pushing down: the TCP force is negative z in the base frame? sign checked below
    if len(contact) < 50:
        contact = data[data.fz > 10]
    slope, intercept = np.polyfit(contact.fz, contact.dz_mm, 1)
    result = {
        "free_air_dz_mm": {
            "median": float(free.dz_mm.median()),
            "p05": float(free.dz_mm.quantile(0.05)),
            "p95": float(free.dz_mm.quantile(0.95)),
            "n": int(len(free)),
        },
        "contact_dz_mm_vs_fz": {
            "slope_mm_per_N": float(slope),
            "intercept_mm": float(intercept),
            "stiffness_N_per_mm": float(1 / slope) if slope else None,
            "n": int(len(contact)),
            "fz_sign_used": "negative" if (contact.fz < 0).all() else "positive",
        },
        "contact_dz_mm": {"median": float(contact.dz_mm.median()), "min": float(contact.dz_mm.min())},
    }
    json.dump(result, open(OUT, "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
