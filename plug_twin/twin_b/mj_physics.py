"""Twin B physics in MuJoCo: the plug as a rigid body on the real hole, pushed by the kinematic gripper, with the
snap-fit lip as per-segment latch forces (rigid geoms cannot snap through, so the lip is the one custom force).

Same interface as physics.py (the reduced model), plus `params`:

    simulate(robot_pose (T,6), gripper_state (T,), hole=None, fps=10, seed=0, params=None) -> dict
        fz (T,) N (the contact force on the fingers along +z, like the wrist F/T), plug_state (T,) 0 not inserted /
        1 partially inserted / 2 seated, plug_pose (T,7) xyz + quaternion (w, x, y, z) in the robot base frame,
        events [(frame, "partial_snap" | "segment" | "seat_snap" | "pop")], release, sheet_dz (T,) m

Model (units: m, N; frame = the hole, origin at the hole centre on the sheet's top surface, z up):
- the UR is rigid in contact (README, tracking.py): the fingers are mocap bodies that follow the MEASURED TCP pose and
  gripper width; the fingertips sit `d_tip` above the TCP along the tool axis (the recorded TCP is ~2 cm beyond them)
- the plug's rubber body is a vertical spring `k_dome` between the dome (what the fingers press) and the flange: most
  of the ~8 mm push travel at ~5 N/mm (contact_stiffness.py), since the wrist view shows the sheet hardly moving
- the sheet (2 mm, Ø20 mm hole as a 24-gon ring of boxes) moves on a stiffer vertical spring `k_sheet` (its mount
  deflects a little: the wrist render of push frames fits best with ~15 N/mm, and worse with the full 6 N/mm)
- the plug: cap Ø35 mm (SAM 3 plug masks of the seated frames), 6 mm above the sheet when seated (the user's
  "6 mm protrusion"), a short stem in the hole; a free body (heavy + gravity-compensated: the motion is quasi-static,
  and a realistic 10 g body makes MuJoCo's soft contacts too soft against the kinematic fingers)
- the lip: N_SEG points around the stem, rest_h below the flange (rest_h = how high the flange rests above the
  sheet with the lip on the rim; seated = flange on the sheet, lip under it). A segment that is not through is pressed onto the
  rim: upward force k_lip * depth below the rim, and snaps through once that force exceeds its threshold (lognormal
  mu_in, sigma_in per segment and seed). A segment that is through holds its side down with at most f_out
  (k_lip * how far that lip point has been lifted above the sheet's underside) and pops back out once lifted more
  than d_pop. All through = seated. Rocking, pop-back on unloading and the tilt come from the rigid-body dynamics.
"""

import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco's import: mj_render's offscreen context needs it
import mujoco  # noqa: E402
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
N_SEG = 8
R_HOLE, T_SHEET = 0.010, 0.002
R_CAP, H_CAP = 0.0175, 0.006
R_STEM, L_STEM = 0.0085, 0.0035
R_DOME, H_FLANGE = 0.012, 0.003  # the gripper holds the plug by its dome (grip width 24 mm)
R_LIP = 0.0106  # the lip's widest point
FINGER_HALF = (0.004, 0.009, 0.020)  # along the closing axis, across, along the tool axis
DT, SUBSTEPS_PER_FRAME = 0.001, 100
PLUG_MASS = 1.0
OUT, TRANSIT, IN = 0, 1, 2

DEFAULT_PARAMS = {
    "k_sheet": 15.0,  # N/mm; the wrist view shows little sheet motion during pushes (README B19)
    "k_dome": 6.0,  # N/mm: the plug's rubber body between the fingers and the lip (most of the push travel)
    "k_lip": 2.0,  # N/mm per segment
    "mu_in": 1.8,  # log N: snap-through threshold per segment
    "sigma_in": 0.15,
    "f_out": 4.0,  # N per segment: holding force of a segment that is through
    "d_pop": 0.8,  # mm a through segment must be lifted (above the sheet's underside) to pop out
    "rest_h": 2.5,  # mm, flange above the sheet when the plug rests on the hole (lip on the rim)
    "d_tip": 23.8,  # mm, TCP -> fingertips along the tool axis
    "bias_x": 0.0,  # mm, hole centre correction (the triangulated hole vs the TCP calibration)
    "bias_y": 0.0,
    "friction": 0.8,
}


def _xml(p):
    ring, n_ring, r_out = [], 24, 0.045
    half_t = r_out * np.tan(np.pi / n_ring) * 1.05
    for i in range(n_ring):
        a = 2 * np.pi * i / n_ring
        c = (R_HOLE + r_out) / 2
        ring.append(
            f'<geom type="box" size="{(r_out - R_HOLE) / 2} {half_t} {T_SHEET / 2}" pos="{c * np.cos(a)} '
            f'{c * np.sin(a)} {-T_SHEET / 2}" euler="0 0 {a}" rgba=".7 .7 .7 1"/>'
        )
    plate = 0.15
    for sx, sy, hx, hy in ((1, 0, (plate - r_out) / 2, plate), (-1, 0, (plate - r_out) / 2, plate),
                           (0, 1, r_out, (plate - r_out) / 2), (0, -1, r_out, (plate - r_out) / 2)):  # fmt: skip
        ring.append(
            f'<geom type="box" size="{hx} {hy} {T_SHEET / 2}" pos="{sx * (r_out + hx)} {sy * (r_out + hy)} '
            f'{-T_SHEET / 2}" rgba=".7 .7 .7 1"/>'
        )
    k_sheet = p["k_sheet"] * 1000
    k_dome = p["k_dome"] * 1000
    return f"""
<mujoco>
  <option timestep="{DT}" gravity="0 0 -9.81" cone="elliptic" impratio="5" noslip_iterations="3"/>
  <default><geom solref="0.002 1" solimp="0.95 0.99 0.0005" friction="{p["friction"]} 0.005 0.0001" condim="4"/></default>
  <worldbody>
    <body name="sheet">
      <joint name="sheet_z" type="slide" axis="0 0 1" stiffness="{k_sheet}" damping="{2 * np.sqrt(k_sheet * 2.0)}"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      {"".join(ring)}
    </body>
    <body name="plug" pos="0 0 {p["rest_h"] / 1000}" gravcomp="1">
      <freejoint name="plug"/>
      <inertial pos="0 0 {H_CAP / 2}" mass="{PLUG_MASS}" diaginertia="{PLUG_MASS * R_CAP**2 / 4} {PLUG_MASS * R_CAP**2 / 4} {PLUG_MASS * R_CAP**2 / 2}"/>
      <geom name="cap" type="cylinder" size="{R_CAP} {H_FLANGE / 2}" pos="0 0 {H_FLANGE / 2}" rgba=".05 .05 .05 1"/>
      <body name="dome" pos="0 0 {H_FLANGE}" gravcomp="1">
        <joint name="dome_z" type="slide" axis="0 0 1" stiffness="{k_dome}" damping="{2 * np.sqrt(k_dome * 0.5)}" range="-0.02 0" limited="true"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="1e-4 1e-4 1e-4"/>
        <geom name="dome" type="cylinder" size="{R_DOME} {(H_CAP - H_FLANGE) / 2}" pos="0 0 {(H_CAP - H_FLANGE) / 2}" contype="2" conaffinity="2" rgba=".05 .05 .05 1"/>
      </body>
      <geom name="stem" type="cylinder" size="{R_STEM} {L_STEM / 2}" pos="0 0 {-L_STEM / 2}" friction="0.1 0.005 0.0001" rgba=".1 .1 .1 1"/>
    </body>
    <body name="finger_a" mocap="true"><geom name="finger_a" type="box" contype="3" conaffinity="3" size="{FINGER_HALF[0]} {FINGER_HALF[1]} {FINGER_HALF[2]}" rgba=".6 .65 .7 1"/></body>
    <body name="finger_b" mocap="true"><geom name="finger_b" type="box" contype="3" conaffinity="3" size="{FINGER_HALF[0]} {FINGER_HALF[1]} {FINGER_HALF[2]}" rgba=".6 .65 .7 1"/></body>
  </worldbody>
</mujoco>"""


def plug_damping(p):
    """damping of the plug's free joint (3 translational, 3 rotational dofs): quasi-static pushes, no ringing of the
    heavy plug on the lip springs. Depends on k_lip (a per-world value in the GPU batch)."""
    return np.array([2 * np.sqrt(p["k_lip"] * 1000 * N_SEG * PLUG_MASS)] * 3 + [0.02] * 3)


def build_model(p):
    """the MjModel of these parameters (shared by the CPU reference and the GPU batch, mj_warp_batch.py)."""
    m = mujoco.MjModel.from_xml_string(_xml(p))
    a = m.joint("plug").dofadr[0]
    m.dof_damping[a : a + 6] = plug_damping(p)
    return m


@lru_cache(maxsize=1)
def _hole_base():
    return np.array(json.load(open(ROOT / "out/hole_triangulated.json"))["hole_centre"])


def _params(params):
    p = dict(DEFAULT_PARAMS)
    path = ROOT / "out/mj_physics.json"
    if params is None and path.exists():
        p.update(json.load(open(path))["params"])
    p.update(params or {})
    return p


def release_frame(gripper_state):
    grip = np.asarray(gripper_state, float).ravel() * 1000
    return int(np.argmax(grip > np.median(grip[: min(40, len(grip))]) + 3))


class PlugSim:
    """one rollout: step(tcp_pos (3,) hole frame, tcp_rot (3,3), width m) per substep."""

    def __init__(self, p, seed=0):
        self.p = p
        self.model = build_model(p)
        self.data = mujoco.MjData(self.model)
        self.plug = self.model.body("plug").id
        self.sheet_dof = self.model.joint("sheet_z").dofadr[0]
        self.sheet_q = self.model.joint("sheet_z").qposadr[0]
        self.plug_qadr = self.model.joint("plug").qposadr[0]
        self.plug_dadr = self.model.joint("plug").dofadr[0]
        self.fingers = [self.model.geom("finger_a").id, self.model.geom("finger_b").id]
        self.mocap = [self.model.body("finger_a").mocapid[0], self.model.body("finger_b").mocapid[0]]
        a = np.arange(N_SEG) * 2 * np.pi / N_SEG
        self.lip_local = np.stack([R_LIP * np.cos(a), R_LIP * np.sin(a), -p["rest_h"] / 1000 * np.ones(N_SEG)], axis=1)
        rng = np.random.default_rng(seed)
        self.thresholds = np.exp(rng.normal(p["mu_in"], p["sigma_in"], N_SEG))
        self.seg = np.zeros(N_SEG, int)  # OUT / TRANSIT / IN
        self.inside = np.zeros(N_SEG, bool)
        self.seated = False
        self.k_lip = p["k_lip"] * 1000
        self.events_now = []
        self.released = False
        self.fingers_free = False  # finger contacts are off from the release until the fingers have opened
        self.forced = False  # snap="hazard": segments go through only when force_through() says so, no pops

    def force_through(self, mask):
        """the hazard model's outcome: these segments snap through (TRANSIT; the lip pulls them in)."""
        new = mask & (self.seg == OUT)
        if new.any():
            first = not (self.seg != OUT).any()
            self.seg[new] = TRANSIT
            self.events_now.append("partial_snap" if first else "segment")

    def place_plug(self, xy):
        """the released plug drops onto the hole: stem in the hole (self-centring lead-in), lip resting on the rim."""
        off = np.asarray(xy, float)
        n = np.linalg.norm(off)
        if n > R_HOLE - R_STEM - 1e-4:
            off = off / n * (R_HOLE - R_STEM - 1e-4)
        q = self.plug_qadr
        self.data.qpos[q : q + 3] = [off[0], off[1], self.p["rest_h"] / 1000 + self.data.qpos[self.model.joint("sheet_z").qposadr[0]]]
        self.data.qpos[q + 3 : q + 7] = [1, 0, 0, 0]
        self.data.qvel[self.plug_dadr : self.plug_dadr + 6] = 0
        self.released = True
        self.model.geom_contype[self.fingers] = 0
        self.model.geom_conaffinity[self.fingers] = 0

    def set_fingers(self, tcp_pos, tcp_rot, width, quat_wxyz):
        if self.released and not self.fingers_free and width > 2 * R_DOME + 0.004:
            self.fingers_free = True
            self.model.geom_contype[self.fingers] = 3  # bit 1: sheet + plug, bit 2: the dome
            self.model.geom_conaffinity[self.fingers] = 3
        z_tool, x_tool = tcp_rot[:, 2], tcp_rot[:, 0]  # the tool z axis points down, towards the plug
        centre = tcp_pos - (self.p["d_tip"] / 1000 + FINGER_HALF[2]) * z_tool
        quat = quat_wxyz
        for s, m in zip((1, -1), self.mocap):
            self.data.mocap_pos[m] = centre + s * (max(width, 0.0) / 2 + FINGER_HALF[0]) * x_tool
            self.data.mocap_quat[m] = quat

    def _lip_forces(self):
        d, p = self.data, self.p
        self.data.xfrc_applied[self.plug] = 0
        self.data.qfrc_applied[self.sheet_dof] = 0
        if not self.released:
            return
        R = d.xmat[self.plug].reshape(3, 3)
        pts = d.xpos[self.plug] + self.lip_local @ R.T
        sheet_z = d.qpos[self.sheet_q]
        s = pts[:, 2] - sheet_z  # lip height above the sheet's top surface
        # per segment: OUT (pressed onto the rim), TRANSIT (snapped through, pulled in by the lip's recovery until it
        # sits under the sheet), IN (holds its side down; pops out when that side is lifted by more than d_pop)
        f = np.zeros(N_SEG)
        seg = self.seg
        out, transit, inn = seg == OUT, seg == TRANSIT, seg == IN
        f[out] = self.k_lip * np.clip(-s[out], 0.0, None)  # pressed onto the rim: pushes the plug up
        lifted = s + self.p["rest_h"] / 1000  # > 0: above its seated place (flange on the sheet)
        f[transit] = -p["f_out"]
        f[inn] = -np.minimum(self.k_lip * np.clip(lifted[inn], 0.0, None), p["f_out"])
        snapped = out & (f > self.thresholds) & (not self.forced)
        seg[transit & (lifted <= 0.0002)] = IN
        if not self.forced:
            seg[transit & (s > 0.0005)] = OUT  # pushed back above the rim before it got in
        popped = inn & (lifted > p["d_pop"] / 1000) & (not self.forced)
        if popped.any():
            seg[popped] = OUT
            self.events_now.append("pop")
        if snapped.any():
            first = not (seg != OUT).any()
            seg[snapped] = TRANSIT
            self.events_now.append("partial_snap" if first else "segment")
        if (seg != OUT).all() and not self.seated:
            self.seated = True
            if self.events_now and self.events_now[-1] in ("partial_snap", "segment"):
                self.events_now[-1] = "seat_snap"
            else:
                self.events_now.append("seat_snap")
        elif self.seated and (seg == OUT).any():
            self.seated = False
        self.inside = seg != OUT
        r = pts - d.xipos[self.plug]  # vertical forces: torque = r x (0, 0, f) = (r_y f, -r_x f, 0)
        d.xfrc_applied[self.plug] = [0.0, 0.0, f.sum(), r[:, 1] @ f, -(r[:, 0] @ f), 0.0]
        d.qfrc_applied[self.sheet_dof] = -f.sum()  # reaction on the sheet

    def finger_fz(self):
        """upward contact force on the fingers (what the wrist F/T reads as Fz)."""
        d, total, c6 = self.data, 0.0, np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            g = (con.geom1, con.geom2)
            if self.fingers[0] not in g and self.fingers[1] not in g:
                continue
            mujoco.mj_contactForce(self.model, d, i, c6)
            on_geom2 = con.frame.reshape(3, 3).T @ c6[:3]  # the force geom1 exerts on geom2, world frame
            total += on_geom2[2] if g[1] in self.fingers else -on_geom2[2]
        return total

    def finger_wrench(self, tcp_pos):
        """(6,) contact force on the fingers (world frame, N) and its torque about the TCP (N m)."""
        d, out, c6 = self.data, np.zeros(6), np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            g = (con.geom1, con.geom2)
            if self.fingers[0] not in g and self.fingers[1] not in g:
                continue
            mujoco.mj_contactForce(self.model, d, i, c6)
            f = con.frame.reshape(3, 3).T @ c6[:3]
            f = f if g[1] in self.fingers else -f
            out[:3] += f
            out[3:] += np.cross(con.pos - tcp_pos, f)
        return out

    def step(self):
        self._lip_forces()
        mujoco.mj_step(self.model, self.data)

    def state(self):
        return 2 if self.seated else (1 if self.inside.any() else 0)


HELD_TOUCH_MM = -17.0  # TCP height above the sheet at which the HELD plug touches down (the 11 demos release at
# -14.5 .. -17.9 mm, never lower; their Fz before the release stays < 3 N)
HELD_OFF_HOLE_MM = 16.0  # TCP xy farther than this from the hole: the stem lands on the flat sheet, L_STEM earlier


def held_plug_force(tcp_rel, p):
    """Fz (N) of the plug still in the gripper pressed onto the sheet / the hole's rim: the demos never did this (they
    release at touchdown), but a policy can; without it the twin let the arm sink through the sheet. The rubber
    dome (k_dome) is the compliance."""
    touch = HELD_TOUCH_MM / 1000
    if np.linalg.norm(tcp_rel[:2]) > HELD_OFF_HOLE_MM / 1000:
        touch += L_STEM
    return p["k_dome"] * 1000 * max(touch - tcp_rel[2], 0.0)


class TwinPhysics:
    """the MuJoCo twin one 10 Hz frame at a time (closed-loop sim): step(robot_pose (6,), width m) -> dict of this
    frame. `release`: the frame the gripper lets go (None: detected online, the width opening 3 mm past its median
    over the first frames)."""

    def __init__(self, params=None, seed=0, fps=10, release=None, snap="lip"):
        p = self.p = _params(params)
        self.centre = _hole_base() + np.array([p["bias_x"], p["bias_y"], 0.0]) / 1000
        self.sim = PlugSim(p, seed)
        self.hazard = HazardSnap(seed) if snap == "hazard" else None
        self.sim.forced = self.hazard is not None
        self.substeps = int(round(1.0 / fps / DT))
        self.tip_clear = p["d_tip"] / 1000 + 0.004  # fingertips > 4 mm above the plug's top and the plug at rest
        self.release, self.t, self.prev, self.widths = release, -1, None, []
        self.sheet_q = self.sim.model.joint("sheet_z").qposadr[0]

    def _released_now(self, width):
        if self.release is not None:
            return self.t == self.release
        w = np.asarray(self.widths[:40]) * 1000
        if width * 1000 > np.median(w) + 3:
            self.release = self.t
            return True
        return False

    def step(self, robot_pose, width):
        sim, p, centre = self.sim, self.p, self.centre
        self.t += 1
        self.widths.append(float(width))
        pose = np.asarray(robot_pose, float)
        rot = Rotation.from_euler("xyz", pose[3:6])
        tcp = pose[:3] - centre
        prev = self.prev if self.prev is not None else (tcp, rot, float(width))
        self.prev = (tcp, rot, float(width))
        out = {"fz": 0.0, "wrench": np.zeros(6), "events": []}
        if not sim.released and self._released_now(width):
            sim.place_plug(tcp[:2])
        if not sim.released:
            out["fz"] = held_plug_force(tcp, p)
            out["wrench"][2] = out["fz"]
            out.update(plug_state=0, sheet_dz=0.0, plug_offset=np.zeros(3),
                       plug_pose=np.concatenate([centre + [0, 0, p["rest_h"] / 1000], [1, 0, 0, 0]]))  # fmt: skip
            return out
        plug_top = sim.data.xpos[sim.plug][2] + H_CAP
        dadr = sim.plug_dadr
        at_rest = not (sim.seg == TRANSIT).any() and np.abs(sim.data.qvel[dadr : dadr + 6]).max() < 1e-3
        if (prev[0][2] - self.tip_clear > plug_top and tcp[2] - self.tip_clear > plug_top
                and self.t > self.release + 3 and at_rest):  # fmt: skip
            sim.set_fingers(tcp, rot.as_matrix(), width, rot.as_quat()[[3, 0, 1, 2]])  # free air: plug rests
        else:
            u = np.arange(1, self.substeps + 1) / self.substeps
            r = Slerp([0, 1], Rotation.concatenate([prev[1], rot]))(u)
            r_mats, r_quats = r.as_matrix(), r.as_quat()[:, [3, 0, 1, 2]]
            pos = (1 - u)[:, None] * prev[0] + u[:, None] * tcp
            wid = (1 - u) * prev[2] + u * width
            acc, wacc = 0.0, np.zeros(6)
            for k in range(self.substeps):
                sim.set_fingers(pos[k], r_mats[k], wid[k], r_quats[k])
                sim.step()
                if k >= self.substeps - 10:
                    acc += sim.finger_fz()
                    wacc += sim.finger_wrench(pos[k])
            out["fz"], out["wrench"] = acc / 10, wacc / 10
        if self.hazard is not None:
            self.hazard.step(self, pose, out["fz"])
        out["events"] = list(sim.events_now)
        sim.events_now = []
        q = sim.data.qpos[sim.plug_qadr : sim.plug_qadr + 7]
        sheet_dz = float(sim.data.qpos[self.sheet_q])
        out.update(plug_state=sim.state(), sheet_dz=sheet_dz, plug_pose=np.concatenate([q[:3] + centre, q[3:]]),
                   plug_offset=q[:3] - np.array([0, 0, sheet_dz]))  # fmt: skip
        return out


HAZARD_FIT = Path(__file__).resolve().parents[1] / "out/stochastic_snap_final.json"
LOCATION_FIT = Path(__file__).resolve().parents[1] / "out/push_location.json"


class HazardSnap:
    """snap="hazard": the M1-L h3 model (push location; README 2026-11-12) if adopted, else the M1-S h1 model (stochastic_snap.py, fitted on the fit episodes) decides the plug's state, push
    by push; MuJoCo only carries it out (contact force, plug pose, tilt). A push = a run of twin Fz > PUSH_N; at its peak
    (the first frame the model force k (z_c - TCP z) falls below PEAK_DROP x its running max, or the push ends) one
    transition is drawn: out -> partly in / seated, partly in -> seated. Partly in = the half of the lip on the pushed
    side (TCP xy relative to the plug) goes through, so the plug tilts like a half-seated real plug."""

    PUSH_N, PEAK_DROP = 5.0, 0.8

    def __init__(self, seed):
        fit = json.load(open(HAZARD_FIT))
        self.k, self.z_c = fit["force_params"]
        loc = json.load(open(LOCATION_FIT)) if LOCATION_FIT.exists() else {}
        if loc.get("ADOPT_h3"):  # M1-L: h3 (push location), fitted on the fit demos + the real policy rollouts
            self.h, self.model = [loc["h3_all"][k] for k in ("a0", "b0", "q", "a1", "b1", "c1")], "h3"
        else:
            self.h, self.model = [fit["params"][k] for k in ("a0", "b0", "q", "a1", "b1", "c1")], "h1"
        self.rng = np.random.default_rng(10_007 * (seed + 1))
        self.state, self.in_push, self.drawn, self.peak, self.pushes = 0, False, False, 0.0, []
        self.peak_xy, self.partial_xy = None, None  # mm, base frame: this push's peak / the push that made it partly in

    def probs(self, peak, dist=15.0):
        a0, b0, q, a1, b1, c1 = self.h
        sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
        p_adv, p_seat1 = sig(a0 + b0 * (peak - 60) / 10), sig(a1 + b1 * (peak - 60) / 10 + c1 * (dist - 15) / 5)
        return np.array([[1 - p_adv, p_adv * (1 - sig(q)), p_adv * sig(q)], [0.0, 1 - p_seat1, p_seat1], [0, 0, 1.0]])

    def step(self, tp, pose, fz):
        sim = tp.sim
        if not sim.released:
            return
        force = self.k * max(self.z_c - pose[2] * 1000, 0.0)
        if fz > self.PUSH_N:
            if not self.in_push:
                self.in_push, self.drawn, self.peak = True, False, 0.0
            if force >= self.peak:
                self.peak, self.peak_xy = force, pose[:2] * 1000
            if not self.drawn and force < self.PEAK_DROP * self.peak:
                self._draw(tp, pose)
        elif self.in_push:
            if not self.drawn:
                self._draw(tp, pose)
            self.in_push = False

    def _draw(self, tp, pose):
        self.drawn = True
        if self.state == 2:
            return
        dist = float(np.hypot(*(self.peak_xy - self.partial_xy))) if self.partial_xy is not None else 15.0
        P = self.probs(self.peak, dist)[self.state]
        new = int(self.rng.choice(3, p=P / P.sum()))
        sim = tp.sim
        plug_xy = sim.data.xpos[sim.plug][:2]
        d = (pose[:2] - tp.centre[:2]) - plug_xy
        ang = np.arctan2(d[1], d[0]) if np.linalg.norm(d) > 0.002 else self.rng.uniform(-np.pi, np.pi)
        self.pushes.append({"t": tp.t, "peak_model_N": round(self.peak, 1), "from": self.state, "to": max(new, self.state),
                            "p": P.round(3).tolist(), "side_deg": round(float(np.degrees(ang)), 0),
                            "dist_mm": round(dist, 1) if self.state == 1 else None})  # fmt: skip
        if new <= self.state:
            return
        a = np.arange(N_SEG) * 2 * np.pi / N_SEG
        sim.force_through(np.ones(N_SEG, bool) if new == 2 else np.cos(a - ang) > 0.1)
        if new == 1:
            self.partial_xy = self.peak_xy.copy()
        self.state = new


def simulate(robot_pose, gripper_state, hole=None, fps=10, seed=0, params=None, snapshots=(), snap_model="lip"):
    pose = np.asarray(robot_pose, float)
    width = np.asarray(gripper_state, float).ravel()
    T = len(pose)
    release = release_frame(width)
    tw = TwinPhysics(params, seed, fps, release, snap=snap_model)
    keys = ("fz", "plug_state", "plug_pose", "sheet_dz", "plug_offset", "wrench")
    rows, events, snap = {k: [] for k in keys}, [], {}
    for t in range(T):
        r = tw.step(pose[t], width[t])
        for k in keys:
            rows[k].append(r[k])
        events += [(t, e) for e in r["events"]]
        if t in snapshots and tw.sim.released:  # MuJoCo state for a debug view (mj_view.py)
            d = tw.sim.data
            snap[t] = (d.qpos.copy(), d.mocap_pos.copy(), d.mocap_quat.copy())
    # plug_offset: the plug's displacement from its seated pose (flange on the sheet, centred on the hole), relative
    # to the sheet: what the posed wrist render (render.render_wrist_posed) moves the plug's Gaussians by
    out = {k: np.array(v) for k, v in rows.items()}
    out["plug_state"] = out["plug_state"].astype(int)
    out.update(events=events, release=release, pushes=tw.hazard.pushes if tw.hazard else [])
    if snapshots:
        out["snapshots"], out["model"] = snap, tw.sim.model
    return out
