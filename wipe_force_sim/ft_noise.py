"""The imperfect wrist F/T: the error model fitted by ft_error_model.py, applied to the sim's perfect wrench.

Per episode (seeded), in the sim tool frame (origin fingertips, z up the gripper; the UR TCP frame of the fit is this
frame turned 180 deg about y, so x and z of the tool-frame vectors flip sign):

    err(t) = R(t)^T w - R_zero^T w            orientation: the sensor is zeroed at a vertical home pose (tool
                                               pointing straight down, the start yaw), as the rig zeroes at home,
                                               then wipes a plate tilted up to 30 deg
           + eps_e                             the zeroing residual, N(0, zeroing_residual_sd) per axis
           + d_e * t                           drift, N(drift_mean, drift_sd) per axis (N/s), t from the episode start
           + n(t)                              AR(1) noise at 10 Hz (noise_sd, lag-1 autocorrelation)
  torque: the same, with the orientation term r x (R^T w) (fitted lever arm r).
Errors that only appear under load (scale, cross-talk) could not be fitted (no reference force on the bottle) and are
not modelled. The load cell (the instrumented arm's target) stays exact.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

MODEL_JSON = Path(__file__).parent / "results/ft_error_model/ft_error_model.json"
FLIP = np.array([-1.0, 1.0, -1.0])  # UR TCP frame -> sim tool frame (180 deg about y)
DT = 0.1


class FTErrorModel:
    def __init__(self, path: Path = MODEL_JSON):
        m = json.loads(Path(path).read_text())
        f, tq = m["force"], m["torque"]
        self.w = np.array(f["w_world_N"])
        self.lever = FLIP * np.array(tq["lever_arm_m"])
        self.eps_sd = np.r_[f["zeroing_residual_sd"], tq["zeroing_residual_sd"]]
        self.drift_mean = np.r_[FLIP * np.array(f["drift_per_s_mean"]), FLIP * np.array(tq["drift_per_s_mean"])]
        self.drift_sd = np.r_[f["drift_per_s_sd"], tq["drift_per_s_sd"]]
        self.noise_sd = np.r_[f["noise_sd"], tq["noise_sd"]]
        self.rho = np.r_[f["noise_lag1_autocorr"], tq["noise_lag1_autocorr"]]
        self.params = m

    def _orientation(self, R: np.ndarray) -> np.ndarray:
        f = R.T @ self.w
        return np.r_[f, np.cross(self.lever, f)]

    def reset(self, seed: int, start_R: np.ndarray):
        """Draw this episode's offsets; the zeroing pose: tool z = world up (pointing down), the start pose's yaw."""
        rng = np.random.default_rng(seed + 7_000_000)
        self.rng = rng
        yaw = np.arctan2(start_R[1, 0], start_R[0, 0])
        self.R_zero = Rotation.from_euler("z", yaw).as_matrix()  # tool x along the start's heading, tool z = world z
        self.zero = self._orientation(self.R_zero)
        self.eps = rng.normal(0.0, self.eps_sd) * np.r_[FLIP, FLIP]  # sign flip only matters for asymmetric terms
        self.drift = rng.normal(self.drift_mean, self.drift_sd)
        self.noise = rng.normal(0.0, self.noise_sd)
        self.t = 0.0

    def error(self, R: np.ndarray) -> np.ndarray:
        """This control step's F/T error (6,), then advance time by one control period."""
        e = self._orientation(R) - self.zero + self.eps + self.drift * self.t + self.noise
        self.noise = self.rho * self.noise + np.sqrt(1 - self.rho ** 2) * self.rng.normal(0.0, self.noise_sd)
        self.t += DT
        return e.astype(np.float32)

    def apply(self, wrench: np.ndarray, R: np.ndarray) -> np.ndarray:
        return (np.asarray(wrench, np.float32) + self.error(R)).astype(np.float32)
