"""Twin B physics: the reversible lip-segment model (oracle_reversible.py), with the parameters fitted on the 6 fit
episodes (final_reversible.py; held-out "ends seated" 2/5 -- the twin's known weakness), as the shared interface

    simulate(robot_pose (T,6), gripper_state (T,), hole (6,), fps=10, seed=0) -> dict
        fz (T,) N, plug_state (T,) 0 on the hole / not inserted, 1 partially inserted, 2 seated,
        plug_pose (T,7) xyz + quaternion (w, x, y, z), events: list of (frame, "partial_snap" | "seat_snap" | "pop")

Model (README / oracle_reversible): Fz = k (z_c - z_tcp)+ while the plug is released; N = 8 lip segments share the
force with an off-centre lever (TCP xy + tilt lever - plug centre); a segment snaps through above its threshold and
can pop back (the plug rocks when its side is lifted under a large force, or on unloading while only partly in);
all through = seated (stable). The plug centre = the cell's triangulated hole + the fitted bias (the sheet is
static); `hole` (the per-recording tag estimate) is accepted for the interface but not needed.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
N_SEG, R_HOLE_MM = 8, 10.0
U = np.stack([np.cos(np.arange(N_SEG) * 2 * np.pi / N_SEG), np.sin(np.arange(N_SEG) * 2 * np.pi / N_SEG)], axis=1)
REST_ABOVE_M = 0.006  # the plug resting on the hole: its lip on the rim, 6 mm higher than seated
PARTIAL_TILT_DEG = 8.0


def _params():
    """the parameters fitted with the twin's own convention (one triangulated hole) if present (fit_twin_physics.py)."""
    path = ROOT / "out/final_reversible_tri.json"
    return json.load(open(path if path.exists() else ROOT / "out/final_reversible.json"))["params"]


def _hole():
    return np.array(json.load(open(ROOT / "out/hole_triangulated.json"))["hole_centre"])


def simulate(robot_pose, gripper_state, hole=None, fps=10, seed=0):
    p = _params()
    pose = np.asarray(robot_pose, float)
    xy, z = pose[:, :2] * 1000, pose[:, 2] * 1000
    grip = np.asarray(gripper_state, float).ravel() * 1000
    release = int(np.argmax(grip > np.median(grip[: min(40, len(grip))]) + 3))
    tilt = np.degrees(Rotation.from_euler("xyz", pose[:, 3:6]).as_matrix()[:, :2, 2])  # tool z axis in xy, degrees
    centre_mm = _hole()[:2] * 1000 + (p["bias_x"], p["bias_y"])
    rng = np.random.default_rng(seed)
    thresholds = np.exp(rng.normal(p["mu_in"], p["sigma_in"], N_SEG))
    fz = p["k"] * np.clip(p["z_c"] - z, 0.0, None)
    fz[:release] = 0.0
    inside = np.zeros(N_SEG, bool)
    state = np.zeros(len(z), int)
    side = np.zeros((len(z), 2))  # the direction of the inserted side (plug tilt)
    events, loaded, seated = [], False, False
    for t in range(release, len(z)):
        if not seated:
            f = fz[t]
            if f <= 0:
                if loaded and inside.any() and rng.random() < p["p_pop"] * (1 - inside.mean()):
                    inside[:] = False
                    events.append((t, "pop"))
                loaded = False
            else:
                loaded = True
                lever = 1.0 + p["lam"] * (U @ (xy[t] + p["tilt_lever"] * tilt[t] - centre_mm)) / R_HOLE_MM
                share = f / N_SEG * np.clip(lever, 0.0, None)
                rocked = inside & (lever < 0) & (f > p["f_rock"])
                if rocked.any():
                    events.append((t, "pop"))
                inside &= ~rocked
                new = (share > thresholds) & ~inside
                inside |= new
                if inside.all():
                    seated = True
                    events.append((t, "seat_snap"))
                elif new.any() and inside.sum() == new.sum():
                    events.append((t, "partial_snap"))  # only the 0 -> partly-in transition (one audible event)
                elif new.any():
                    events.append((t, "segment"))  # further lip segments through: no separate click
        state[t] = 2 if seated else (1 if inside.any() else 0)
        if inside.any() and not seated:
            side[t] = U[inside].mean(axis=0)
    # plug pose: before the release it is in the gripper (reported at the hole for the interface); on the hole it rests
    # 6 mm higher than seated; partly in, it tilts about the axis perpendicular to the inserted side
    hole_xyz = _hole()
    normal = np.array([0.0, 0.0, 1.0])
    plug_pose = np.zeros((len(z), 7))
    for t in range(len(z)):
        lift = 0.0 if state[t] == 2 else (REST_ABOVE_M / 2 if state[t] == 1 else REST_ABOVE_M)
        R = Rotation.identity()
        if state[t] == 1 and np.linalg.norm(side[t]) > 1e-6:
            axis = np.cross(normal, np.append(side[t] / np.linalg.norm(side[t]), 0.0))
            R = Rotation.from_rotvec(np.radians(PARTIAL_TILT_DEG) * axis / np.linalg.norm(axis))
        q = R.as_quat()
        plug_pose[t] = np.concatenate([hole_xyz + normal * lift, q[[3, 0, 1, 2]]])
    return {"fz": fz, "plug_state": state, "plug_pose": plug_pose, "events": events, "release": release}
