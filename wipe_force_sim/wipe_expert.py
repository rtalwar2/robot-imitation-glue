"""Force pilot copy (2026-11-17) of ~/robot-imitation-glue/wipe_sim_experiment/wipe_expert.py: the force target is the
episode's commanded SETPOINT (N) instead of a draw from 10-14 N, and the low-force constants are changed (PLAN §6;
values and reasons in REPORT.md §1). Original docstring:

Scripted wiping expert: a snake (boustrophedon) over the TRUE wipe area at a constant load-cell force.

Like a demonstrator on the instrumented rig it knows the true area, the bump layout and the load cell:
- approach: from the hover start to APPROACH_GAP above the first row's start, tool z onto the true normal and the
  tool yaw onto the area's long axis (speed-capped, closed-loop on the measured pose);
- descend: along -normal at DESCEND_SPEED until the load cell reads CONTACT_LOAD;
- wipe: the snake, rows along the area's long axis ROW_PITCH apart, at WIPE_SPEED. Along the normal the target is
  the highest bumpy-surface point under the cloth's footprint, here or LOOKAHEAD ahead (feed-forward) minus a press depth that a PI loop on the load cell trims
  towards the episode's force target (drawn inside FORCE_BAND);
- lift: LIFT_HEIGHT along the normal, then done.
One snake, never revisiting, so a memoryless policy can tell where it is in the sequence from the tool pose
relative to the goal corners. DART noise (an Ornstein-Uhlenbeck offset on the EXECUTED target) only during the
approach; the CLEAN target is what gets recorded.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from wipe_env import AREA_HALF, CLOTH, CONTROL_HZ, WipeEnv, pose_to_action, surface_height

DT = 1.0 / CONTROL_HZ
APPROACH_SPEED = 0.10
APPROACH_GAP = 0.02
APPROACH_MIN_GAP = 0.01  # force pilot: the noisy executed approach target never comes closer to the surface than this
DESCEND_SPEED = 0.01
CONTACT_LOAD = 1.0  # force pilot (old 2.0 N, too close to the 3 N setpoint): the descent hands over to the PI loop here
WIPE_SPEED = 0.04
ROW_PITCH = 0.03
ROW_MARGIN = (0.01, 0.015)  # the snake's rows stop this far inside the area edges (x, y): the cloth is wide
LOOKAHEAD = 0.01
FOOTPRINT_R = 0.02  # the bunched cloth's contact patch: any bump under it lifts the cloth
# Force pilot (old 5e-5 m/N, 4e-4 m/(N s), tuned at ~12 N): the old loop was integral-dominated and slow (time constant
# 1-3 s), so at 3 N the load drifted over the bumps and the cloth lifted off. Tuned 2026-11-17 on scenes 1000 m + 50..51
# (not the Gate A scenes): 3 N tracking error 0.96 -> 0.28 N, 16 N 2.26 -> 0.92 N; KP 1.2e-3 goes unstable (16 N aborts).
# KP 4e-4 made the commanded press chatter step to step at 11-16 N (second difference sd 1.6 mm at 16 N); KP 1e-4 halves
# that (0.7 mm) at the same tracking error, so the demos are smoother to imitate.
PI_KP, PI_KI = 0.0001, 0.004  # m per N, m per N s
PRESS_MAX = 0.03
ROT_STEP = np.deg2rad(4.0)
LIFT_HEIGHT = 0.08
LIFTED_LOAD = 0.5  # N: below this while wiping the cloth has lifted off (= wipe_env.COVER_LOAD)
NOISE_POS, NOISE_THETA = 0.003, 0.85


def snake_waypoints() -> np.ndarray:
    """(N, 2) area-frame waypoints: rows along x, alternating direction."""
    x0, x1 = -AREA_HALF[0] + ROW_MARGIN[0], AREA_HALF[0] - ROW_MARGIN[0]
    ys = np.arange(-AREA_HALF[1] + ROW_MARGIN[1], AREA_HALF[1] - ROW_MARGIN[1] + 1e-9, ROW_PITCH)
    pts = []
    for k, y in enumerate(ys):
        a, b = (x0, x1) if k % 2 == 0 else (x1, x0)
        pts += [(a, y), (b, y)]
    return np.array(pts)


class WipeExpert:
    def __init__(self, env: WipeEnv, rng: np.random.Generator, setpoint: float, kp: float | None = None,
                 ki: float | None = None, contact_load: float | None = None, lift_push: float = 0.0):
        self.env, self.rng = env, rng
        spec = env.spec
        self.P0, self.R = spec.plate_pos, spec.plate_R  # true plate at rest
        self.n = self.R[:, 2]
        self.wp = snake_waypoints()
        self.wp_i = 1
        self.uv = self.wp[0].copy()  # the wipe's current area-frame point
        self.phase = "approach"
        self.force_target = float(setpoint)
        self.kp = PI_KP if kp is None else kp
        self.ki = PI_KI if ki is None else ki
        self.contact_load = CONTACT_LOAD if contact_load is None else contact_load
        self.clamp_approach = True
        self.lift_push = lift_push  # m per control step of extra press while the cloth is lifted off (load < LIFTED_LOAD)
        self.press = 0.0  # below the bumpy surface's rest height
        self.integral = 0.0
        self.lift_from = None
        self.noise = np.zeros(3)
        self.recording = True
        self.retries = 0

    def _surface(self, uv: np.ndarray) -> np.ndarray:
        """World point on the (unloaded) bumpy surface + the cloth's contact radius, at area-frame uv."""
        ring = uv + FOOTPRINT_R * np.array([[0, 0]] + [[np.cos(a), np.sin(a)] for a in np.arange(8) * np.pi / 4])
        h = surface_height(self.env.spec.bumps, ring).max() + CLOTH["radius"]
        return self.P0 + self.R @ np.array([uv[0], uv[1], h])

    def _rotate_towards(self, R: np.ndarray) -> np.ndarray:
        rel = Rotation.from_matrix(R.T @ self.R).as_rotvec()  # target = the area frame: z normal, x long axis
        ang = np.linalg.norm(rel)
        if ang > ROT_STEP:
            rel *= ROT_STEP / ang
        return R @ Rotation.from_rotvec(rel).as_matrix()

    def act(self) -> tuple[np.ndarray, np.ndarray, bool]:
        """(clean action, executed action, done) for this control step."""
        env = self.env
        p, R = env.tcp()
        R1 = self._rotate_towards(R)
        done = False
        if self.phase == "approach":
            goal = self._surface(self.uv) + APPROACH_GAP * self.n
            d = goal - p
            step = min(np.linalg.norm(d), APPROACH_SPEED * DT)
            p1 = p + d / max(np.linalg.norm(d), 1e-9) * step
            if np.linalg.norm(d) < 0.002 and Rotation.from_matrix(R.T @ self.R).magnitude() < np.deg2rad(1.0):
                self.phase = "descend"
        elif self.phase == "descend":
            p1 = p - DESCEND_SPEED * DT * self.n
            if env.load >= self.contact_load:
                self.phase = "wipe"
                self.press = float((self._surface(self.uv) - p) @ self.n)  # where contact happened
        elif self.phase == "wipe":
            err = self.force_target - env.load
            self.integral = self.integral + err * DT + (self.lift_push / self.ki if env.load < LIFTED_LOAD else 0.0)
            self.integral = np.clip(self.integral, -PRESS_MAX / self.ki, PRESS_MAX / self.ki)
            target = self.wp[self.wp_i]
            d = target - self.uv
            dist = np.linalg.norm(d)
            if dist <= WIPE_SPEED * DT:
                self.uv = target.copy()
                self.wp_i += 1
                if self.wp_i == len(self.wp):
                    self.phase = "lift"
                    self.lift_from = p.copy()
            else:
                self.uv = self.uv + d / dist * WIPE_SPEED * DT
            ahead = self.uv + (d / max(dist, 1e-9)) * min(LOOKAHEAD, dist)
            # feed-forward: the surface under the cloth (the higher of here and just ahead); feedback: the load cell
            height = max((self._surface(self.uv) - self.P0) @ self.n, (self._surface(ahead) - self.P0) @ self.n)
            press = np.clip(self.press + self.kp * err + self.ki * self.integral, -0.005, PRESS_MAX)
            p1 = self.P0 + self.R @ np.array([self.uv[0], self.uv[1], height - press])
        else:  # lift
            p1 = p + min(DESCEND_SPEED * 3, LIFT_HEIGHT - (p - self.lift_from) @ self.n) * self.n
            done = (p - self.lift_from) @ self.n >= LIFT_HEIGHT - 0.003
        clean = pose_to_action(p1, R1)
        executed = clean.copy()
        if self.phase == "approach":
            self.noise = NOISE_THETA * self.noise + np.sqrt(1 - NOISE_THETA ** 2) * self.rng.normal(0, NOISE_POS, 3)
            executed[:3] += self.noise
            # Force pilot fix: the label is computed from the measured (noisy) pose, so the OU noise integrates; on a
            # tilted plate the old expert's cloth could hit the plate during the approach (5 N on seed 5000). Keep the
            # executed target at least APPROACH_MIN_GAP above the bumpy surface along the normal.
            floor = (self._surface(self.uv) - self.P0) @ self.n
            h = (executed[:3] - self.P0) @ self.n
            if self.clamp_approach and h < floor + APPROACH_MIN_GAP:
                executed[:3] += (floor + APPROACH_MIN_GAP - h) * self.n
        return clean, executed, done
