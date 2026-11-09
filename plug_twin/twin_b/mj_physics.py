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
from functools import lru_cache
from pathlib import Path

import mujoco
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
        snapped = out & (f > self.thresholds)
        seg[transit & (lifted <= 0.0002)] = IN
        seg[transit & (s > 0.0005)] = OUT  # pushed back above the rim before it got in
        popped = inn & (lifted > p["d_pop"] / 1000)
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

    def step(self):
        self._lip_forces()
        mujoco.mj_step(self.model, self.data)

    def state(self):
        return 2 if self.seated else (1 if self.inside.any() else 0)


def simulate(robot_pose, gripper_state, hole=None, fps=10, seed=0, params=None, snapshots=()):
    p = _params(params)
    pose = np.asarray(robot_pose, float)
    width = np.asarray(gripper_state, float).ravel()
    T = len(pose)
    centre = _hole_base() + np.array([p["bias_x"], p["bias_y"], 0.0]) / 1000
    tcp = pose[:, :3] - centre
    rots = Rotation.from_euler("xyz", pose[:, 3:6])
    mats, quats = rots.as_matrix(), rots.as_quat()[:, [3, 0, 1, 2]]
    release = release_frame(width)
    sim = PlugSim(p, seed)
    fz, state, plug_pose, sheet_dz, events = np.zeros(T), np.zeros(T, int), np.zeros((T, 7)), np.zeros(T), []
    snap = {}
    sheet_q = sim.model.joint("sheet_z").qposadr[0]
    substeps = int(round(1.0 / fps / DT))
    tip_clear = p["d_tip"] / 1000 + 0.004  # fingertips more than 4 mm above the plug's top and the plug at rest
    # (no segment mid-snap): nothing to simulate
    for t in range(T):
        if t == release:
            sim.place_plug(tcp[t, :2])
        if not sim.released:
            plug_pose[t] = np.concatenate([centre + [0, 0, p["rest_h"] / 1000], [1, 0, 0, 0]])
            continue
        plug_top = sim.data.xpos[sim.plug][2] + H_CAP
        a, b = max(t - 1, 0), t
        at_rest = not (sim.seg == TRANSIT).any() and np.abs(sim.data.qvel[sim.plug_dadr : sim.plug_dadr + 6]).max() < 1e-3
        if tcp[a, 2] - tip_clear > plug_top and tcp[b, 2] - tip_clear > plug_top and t > release + 3 and at_rest:
            sim.set_fingers(tcp[b], mats[b], width[b], quats[b])  # free air: the plug rests, skip the physics
        else:
            u = np.arange(1, substeps + 1) / substeps
            r = Slerp([0, 1], Rotation.concatenate([rots[a], rots[b]]))(u)
            r_mats, r_quats = r.as_matrix(), r.as_quat()[:, [3, 0, 1, 2]]
            pos = (1 - u)[:, None] * tcp[a] + u[:, None] * tcp[b]
            wid = (1 - u) * width[a] + u * width[b]
            acc = 0.0
            for k in range(substeps):
                sim.set_fingers(pos[k], r_mats[k], wid[k], r_quats[k])
                sim.step()
                if k >= substeps - 10:
                    acc += sim.finger_fz()
            fz[t] = acc / 10
        events += [(t, e) for e in sim.events_now]
        sim.events_now = []
        state[t] = sim.state()
        q = sim.data.qpos[sim.plug_qadr : sim.plug_qadr + 7]
        plug_pose[t] = np.concatenate([q[:3] + centre, q[3:]])
        sheet_dz[t] = sim.data.qpos[sheet_q]
        if t in snapshots:  # MuJoCo state for a debug view (mj_view.py)
            snap[t] = (sim.data.qpos.copy(), sim.data.mocap_pos.copy(), sim.data.mocap_quat.copy())
    # the plug's displacement from its seated pose (flange on the sheet, centred on the hole), relative to the sheet:
    # what the posed wrist render (render.render_wrist_posed) moves the plug's Gaussians by
    plug_offset = plug_pose[:, :3] - centre - np.column_stack([np.zeros((T, 2)), sheet_dz])
    plug_offset[:release] = 0.0
    out = {"fz": fz, "plug_state": state, "plug_pose": plug_pose, "events": events, "release": release,
           "sheet_dz": sheet_dz, "plug_offset": plug_offset}  # fmt: skip
    if snapshots:
        out["snapshots"], out["model"] = snap, sim.model
    return out
