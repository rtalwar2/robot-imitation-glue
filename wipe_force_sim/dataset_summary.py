"""Gate B dataset summary from collect_log.json: counts per setpoint x material, the demos' tracking per setpoint.

    python dataset_summary.py --dataset ../datasets/wipe_force_sim/wipe_force_100 --out results/gate_b/dataset_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    log = json.loads((args.dataset / "collect_log.json").read_text())
    kept = log["kept"]
    sps = sorted({r["setpoint"] for r in kept})
    mats = list(dict.fromkeys(r["material"] for r in kept))
    out = {"dataset": str(args.dataset), "episodes": len(kept), "frames": int(sum(r["frames"] for r in kept)),
           "dropped": log["dropped_rows"],
           "counts": {f"{sp:g}": {m: sum(r["setpoint"] == sp and r["material"] == m for r in kept) for m in mats} for sp in sps},
           "per_setpoint": {}}
    for sp in sps:
        r = [x for x in kept if x["setpoint"] == sp]
        e = np.array([x["tracking_error"] for x in r])
        out["per_setpoint"][f"{sp:g}"] = {
            "n": len(r), "frames_mean": round(float(np.mean([x["frames"] for x in r])), 1),
            "tracking_error_mean": round(float(e.mean()), 3), "tracking_error_p90": round(float(np.percentile(e, 90)), 3),
            "mean_load": round(float(np.mean([x["mean_load"] for x in r])), 3),
            "liftoff_episodes": int(sum(x["liftoff_steps"] > 0 for x in r)),
            "coverage_min": float(min(x["coverage"] for x in r))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "dropped"}, indent=1))


if __name__ == "__main__":
    main()
