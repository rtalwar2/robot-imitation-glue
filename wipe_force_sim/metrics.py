"""Force-tracking metrics, the same for the expert (Gate A) and the policies (eval.py). Fixed before any policy ran.

Contact span: from the first control step whose load reaches CONTACT_N to the last one that does. Dips below
CONTACT_N inside the span (lift-offs) stay in it, so a policy cannot hide a lift-off from the tracking error.
  tracking_error   mean |load - setpoint| over the span (PLAN §4, the primary metric)
  mean_load        mean load over the span (the "achieved force" of the ordering analysis)
  liftoff_steps    steps inside the span with load < CONTACT_N (the cloth off the plate)
  steady_sd        sd of the load from the first step at >= 90% of the setpoint to the span's end (the fluctuation
                   without the initial ramp)
  peak_ratio       peak load / setpoint
"""

from __future__ import annotations

import numpy as np

from wipe_env import COVER_LOAD

CONTACT_N = COVER_LOAD  # 0.5 N (the fixed-band sim's eval.py used 1.0 N)
SETPOINTS_TRAIN = (3.0, 7.0, 11.0)
SETPOINTS_INTERP = (5.0, 9.0)
SETPOINTS_EXTRAP = (16.0,)
SETPOINTS = (3.0, 5.0, 7.0, 9.0, 11.0, 16.0)
ROLE = {3.0: "train", 5.0: "interp.", 7.0: "train", 9.0: "interp.", 11.0: "train", 16.0: "extrap."}


def tracking_metrics(loads, setpoint: float) -> dict:
    L = np.asarray(loads, dtype=float)
    idx = np.nonzero(L >= CONTACT_N)[0]
    if len(idx) == 0:
        return {"contact_steps": 0, "tracking_error": None, "mean_load": None, "liftoff_steps": 0,
                "steady_sd": None, "peak_ratio": round(float(L.max(initial=0.0)) / setpoint, 3)}
    span = L[idx[0]:idx[-1] + 1]
    reach = np.nonzero(span >= 0.9 * setpoint)[0]
    steady = span[reach[0]:] if len(reach) else span
    return {"contact_steps": int(len(span)),
            "tracking_error": round(float(np.abs(span - setpoint).mean()), 4),
            "mean_load": round(float(span.mean()), 4),
            "liftoff_steps": int((span < CONTACT_N).sum()),
            "steady_sd": round(float(steady.std()), 4),
            "peak_ratio": round(float(L.max()) / setpoint, 3)}
