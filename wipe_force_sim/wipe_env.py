"""MuJoCo wiping, force-conditioned pilot (copy of ~/robot-imitation-glue/wipe_sim_experiment/wipe_env.py, 2026-11-17).

Changes from the fixed-band sim (PLAN.md §2, §6): no force band -- coverage counts a cell when a cloth contact passes
it with the load above COVER_LOAD (0.5 N, below the lowest setpoint minus its fluctuation); the wrist camera is the
newest plug hand-eye pose (camera_pose_left_wrist.json, 2026-11-05) at 320 x 180 with the plug twin's intrinsics;
the glitch rule is relative to the load (GLITCH_*); observe() returns the raw parts (tool pose, wrench, corners,
image) and policy_obs.py builds the policy's observation.state from them (relative_eef pose, F/T, corners,
command). Original docstring:

MuJoCo wiping, step A: a cloth held under the gripper wipes a marked area on a sprung plate with a load cell.

Plate. A rectangular plate (34 x 24 cm) on a stand that tilts up to PLATE_TILT_DEG about a random horizontal axis,
at a yaw within PLATE_YAW_DEG, anywhere in reach. The plate rides on a slide joint along its normal with a spring: its MATERIAL sets
the spring stiffness and the cloth friction (MATERIALS, the protocol's six surfaces: four train, two test). The
"load cell" is the cloth-on-plate contact force along the plate normal, averaged over the control period. On the
plate a thin dark border marks the WIPE AREA (20 x 12 cm), divided into 1 cm cells for coverage.

Undulations (the user's choice, 2026-10-26: "smooth hidden" bumps, the keyboard idea without visible keys). Each
episode places N_BUMPS low ellipsoid caps (4.5-7 cm semi-axes, 2-5 mm tall) in the area, in the plate's
matte colour, so the camera barely sees them. On a flat plate the right press depth is constant and can be learnt
open-loop; over the bumps it changes every few centimetres, so holding the force band takes force feedback.

Arm. The real UR5 is position-controlled and stiff: in contact the commanded and actual tool pose barely differ, so
the force comes from the environment's compliance, not from a controller spring. Here the gripper hangs from a
mocap target through a STIFF weld (WELD_SOLREF; a soft weld would make command - actual a hidden force sensor that
a relative-action policy reads for free). The compliance is the plate spring in series with the pad.

Cloth. A 9 x 9 flexcomp grid (12 mm pitch) inside a PAD body, its centre 3 x 3 vertices pinned under the
fingertips; the pad rides on a spring along the tool axis (PAD_STIFFNESS), the folded cloth's give (pyramidal friction cone: physics_check.py, 2.5x faster and 2x smoother than elliptic). Tool frame:
origin at the fingertips (the pinned cloth), +z up the gripper, so wiping presses along -z.

observation.state (24) = [tcp xyz, tcp extrinsic-xyz Euler, F_tool(3), T_tool(3), goal(12)], the plug sim's
layout: F/T is the plate's wrench on the cloth (= on the gripper) in the tool frame, averaged over the control
period; goal = the wipe area's four corners in the CURRENT tool frame, with the scene's goal error (mostly along the
normal, so the tool pose cannot tell how deep the plate has sunk). F/T is an input in BOTH arms (the user's choice,
2026-10-26): the question is whether the load cell as an auxiliary target makes the policy use the F/T it is given
-- the bottle and plug policies ignored theirs (input sensitivity 0.3x run-to-run noise). Action = absolute tool
target [xyz, rot6d], relative at training time, as in the plug sim.

Coverage: each control step whose load is inside FORCE_BAND (force pilot: above COVER_LOAD) marks every cell within CELL_REACH of a cloth-plate
contact point as wiped. Success = WIPED_SUCCESS of the cells wiped, the load never above FORCE_ABORT, no physics glitch.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

CONTROL_HZ = 10
# The wrist camera of the newest plug policies: plug_twin/camera.py (320 x 180, fx = fy = 931/4 px, principal point
# at the centre, zero distortion).
IMAGE_H, IMAGE_W = 180, 320
CAM_FPX = 931.0 / 4
CAM_LENS = f'resolution="{IMAGE_W} {IMAGE_H}" sensorsize="{IMAGE_W * 1e-5:.5f} {IMAGE_H * 1e-5:.5f}" focalpixel="{CAM_FPX:.2f} {CAM_FPX:.2f}"'
REPO = Path(__file__).resolve().parents[1]
CAMERA_POSE_JSON = REPO / "robot_imitation_glue/ur5station/plugs/camera_pose_left_wrist.json"
# ur_left's TCP lies 21.1 mm past the fingertips (grasp_plug.FINGERTIPS_SHORT_OF_TCP_M); the UR TCP frame has z along
# the approach, this tool frame has z up the gripper: a 180 deg rotation about y turns one into the other (as the plug
# sim turned the rig's calibration into its tool frame).
FINGERTIPS_SHORT_OF_TCP = 0.0211


def pose_to_action(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.concatenate([p, R[:, 0], R[:, 1]]).astype(np.float32)


def action_to_pose(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c1 = a[3:6] / np.linalg.norm(a[3:6])
    c2 = a[6:9] - (c1 @ a[6:9]) * c1
    c2 /= np.linalg.norm(c2)
    return np.asarray(a[:3], dtype=float), np.column_stack([c1, c2, np.cross(c1, c2)])


def plug_camera_in_tool(path: Path = CAMERA_POSE_JSON) -> tuple[np.ndarray, str]:
    """(position, MuJoCo xyaxes) of the plug hand-eye camera in this tool frame (origin fingertips, z up the gripper)."""
    import json

    d = json.loads(Path(path).read_text())
    p, r = d["position_in_meters"], d["rotation_euler_xyz_in_radians"]
    R_tcp_cam = Rotation.from_euler("xyz", [r["roll"], r["pitch"], r["yaw"]]).as_matrix()  # OpenCV: z fwd, y down
    Ry = Rotation.from_euler("y", np.pi).as_matrix()
    pos = np.array([0.0, 0.0, -FINGERTIPS_SHORT_OF_TCP]) + Ry @ np.array([p["x"], p["y"], p["z"]])
    Rc = Ry @ R_tcp_cam
    xyaxes = " ".join(f"{v:.6f}" for v in (*Rc[:, 0], *(-Rc[:, 1])))  # MuJoCo camera: x right, y up, looks along -z
    return pos, xyaxes


SIM_DT = 0.002
SUBSTEPS = int(round(1 / CONTROL_HZ / SIM_DT))

# --- plate, area, materials ---------------------------------------------------------------------------------
PLATE_HALF = (0.17, 0.12, 0.012)  # 24 mm thick: the sunk ellipsoids (down to 4 h = 20 mm) stay inside it
AREA_HALF = (0.10, 0.06)
CELL = 0.01
CELL_REACH = 0.008  # a cell counts as wiped if a loaded cloth contact is this close to its centre
COVER_LOAD = 0.5  # N: "loaded" for coverage (PLAN §4: below the lowest setpoint, 3 N, minus its ~2 N fluctuation)
PLATE_TRAVEL = 0.03  # spring travel before it bottoms out
# (name, spring stiffness N/m, cloth-on-plate friction, split). Visually identical: the material is hidden.
MATERIALS = [
    ("foam", 1500.0, 0.9, "train"),
    ("rubber", 3000.0, 1.0, "train"),
    ("cork", 6000.0, 0.7, "train"),
    ("wood", 12000.0, 0.5, "train"),
    ("felt", 2200.0, 0.8, "test"),  # inside the train range
    ("glass", 30000.0, 0.3, "test"),  # stiffer and slipperier than any train material
]
SPLITS = {s: [k for k, m in enumerate(MATERIALS) if m[3] == s] for s in ("train", "test")}
# Bumps: flattened ellipsoids sunk into the plate. A cap of height h on an ellipsoid with vertical semi-axis c meets
# the plate at its steepest when c = BUMP_C_RATIO h, which is chosen here: slope ~3.3 h / a, <= 18 deg over these
# ranges. (Cosine-profile meshes went unstable against the cloth -- loads of -700 N -- and MuJoCo 3.3.7 does not
# collide flex with height fields, so smooth primitives it is.)
N_BUMPS = 6
BUMP_HEIGHT = (0.002, 0.005)
BUMP_RADIUS = (0.045, 0.07)  # in-plane semi-axes
BUMP_C_RATIO = 2.5
# Plate, area and bumps share one matte colour so the bumps barely show; a thin dark border marks the area.
PLATE_RGBA, BORDER_RGBA, STAND_RGBA = "0.78 0.78 0.76 1", "0.20 0.20 0.22 1", "0.25 0.25 0.27 1"
BORDER_W = 0.002

# --- task rules ---------------------------------------------------------------------------------------------
FORCE_ABORT = 30.0  # N, the damage limit (unchanged): a rollout above it is aborted, a failure
# A physics glitch: a negative load (the cloth pulling the plate), or a wrist force beyond what the load allows
# (friction is at most ~1x the normal force: |F| > max(GLITCH_WRIST, 2 load + 10 N); a legitimate 30 N press stays
# under ~42 N). Two kept demos of the first dataset had them (718 N, -563 N at the end of the
# wipe), which stretched lerobot's MIN_MAX state/action normalisation so far that the 8-16 N band became ~1% of
# the range: both arms then ignored F/T and the auxiliary load target was inert (2026-10-27 runs, superseded).
# Force pilot: the old floor of 40 N let a 30 N wrist spike at a 3 N setpoint pass. Friction is at most 1.0 x the normal
# force (rubber), so a legitimate |F| is <= ~1.42 x load; the rule is now |F| > GLITCH_WRIST_K * load + GLITCH_WRIST_C
# (checked on the Gate A expert runs: results/gate_a/glitch_check.json).
GLITCH_LOAD, GLITCH_WRIST_K, GLITCH_WRIST_C = -1.0, 2.0, 10.0
WIPED_SUCCESS = 0.90

# --- workspace and goal error --------------------------------------------------------------------------------
PLATE_TILT_DEG = 30.0
# The area's yaw stays within +-90 deg (+-20 deg tool yaw on top), so the tool yaw in observation.state never wraps
# at +-180 deg (it did in the first dataset: any yaw). The plug sim kept its nominal pose near identity for the same reason.
PLATE_YAW_DEG = 90.0
PLATE_TRAVEL_XY = 0.20
PLATE_Z = (0.10, 0.20)
HOVER_HEIGHT = 0.12  # start above the noisy area centre, along the noisy normal
GOAL_SIGMA_LAT = 0.01
GOAL_SIGMA_NORMAL = 0.005
GOAL_SIGMA_TILT_DEG = 2.0
START_YAW_DEG = 20.0  # tool yaw about the normal relative to the area's long axis

# --- arm and cloth ------------------------------------------------------------------------------------------
WELD_SOLREF = "0.004 1"
GRIPPER_MASS = 0.5
# The folded cloth's give: the pinned cloth hangs from a PAD on a spring along the tool axis. Without it a stiff arm
# on a stiff plate turns a 1 mm height error into 12 N (wood) and the expert aborted over the bumps.
PAD_STIFFNESS = 3000.0  # N/m
PAD_TRAVEL = 0.015
CLOTH = dict(count=9, spacing=0.012, radius=0.002, young=5e4, pin=3, mass=0.02, solref=0.002)  # 5 ms let pinned vertices tunnel into a stiff plate
# The newest plug hand-eye pose (camera_pose_left_wrist.json, commit 016f256): camera at x 0.1 cm, y -6.2 cm,
# z -14.9 cm in the TCP frame = (-0.1, -6.2, +12.8) cm in this tool frame. (The old wiping camera: (3.4, -6.0, 12.5) cm.)
CAM_POS, CAM_XYAXES = plug_camera_in_tool()


@dataclasses.dataclass
class EpisodeSpec:
    seed: int
    material: int
    plate_pos: np.ndarray  # plate top centre at rest
    plate_R: np.ndarray  # columns: area x (long), area y, normal
    start_pos: np.ndarray
    start_R: np.ndarray
    goal_error: tuple  # (offset (3,), rotation (3, 3)) of the area frame the policy is told about
    bumps: np.ndarray  # (N_BUMPS, 5): centre u, v in the area frame, in-plane semi-axes a, b, height above the plate


def _quat(R: np.ndarray) -> str:
    q = Rotation.from_matrix(R).as_quat()
    return f"{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}"


def surface_height(bumps: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Height of the bumpy surface above the plate top at area-frame points uv (..., 2): the highest ellipsoid cap."""
    out = np.zeros(uv.shape[:-1])
    for u, v, a, b, h in bumps:
        c = BUMP_C_RATIO * h
        r2 = ((uv[..., 0] - u) / a) ** 2 + ((uv[..., 1] - v) / b) ** 2
        z = h - c + c * np.sqrt(np.clip(1 - r2, 0, None))
        out = np.maximum(out, np.where(r2 < 1, z, 0.0))
    return out


def build_xml() -> str:
    c = CLOTH
    n, h = c["count"], c["pin"] // 2
    mid = n // 2
    pins = " ".join(str(i * n + j) for i in range(mid - h, mid + h + 1) for j in range(mid - h, mid + h + 1))
    px, py, pz = PLATE_HALF
    bump_geoms = "\n        ".join(  # placeholders: reset() sets each episode's layout
        f'<geom name="bump{i}" type="ellipsoid" size="0.05 0.05 0.01" pos="0 0 -0.05" material="plate" mass="0.01"/>'
        for i in range(N_BUMPS))
    ax, ay, w = AREA_HALF[0], AREA_HALF[1], BORDER_W
    border = "\n        ".join(
        f'<geom name="border{i}" type="box" pos="{x} {y} 0.0001" size="{sx} {sy} 0.0001" rgba="{BORDER_RGBA}" contype="0" conaffinity="0"/>'
        for i, (x, y, sx, sy) in enumerate([(0, ay + w, ax + 2 * w, w), (0, -ay - w, ax + 2 * w, w),
                                            (ax + w, 0, w, ay), (-ax - w, 0, w, ay)]))
    return f"""
<mujoco model="wipe">
  <option timestep="{SIM_DT}" integrator="implicitfast" cone="pyramidal"/>
  <visual>
    <global offwidth="1280" offheight="720"/><quality shadowsize="2048"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .82" rgb2=".72 .72 .70" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="32 32"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".62 .64 .66" rgb2=".32 .33 .35" width="64" height="64"/>
    <material name="plate" rgba="{PLATE_RGBA}" specular="0" shininess="0"/>
  </asset>
  <default><geom friction="0.6 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"/></default>
  <worldbody>
    <light pos="0.3 0.1 1.5" dir="-0.2 0.1 -1" diffuse="0.4 0.4 0.4" specular="0 0 0" castshadow="true"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="grid"/>
    <camera name="scene" mode="targetbody" target="stand" pos="0.55 -0.25 0.75" fovy="40"/>
    <body name="stand" mocap="true">
      <geom name="stand_post" type="box" pos="0 0 {-pz * 2 - PLATE_TRAVEL - 0.02}" size="0.04 0.04 0.02"
            rgba="{STAND_RGBA}" contype="0" conaffinity="0"/>
      <body name="plate" gravcomp="1">
        <joint name="plate_spring" type="slide" axis="0 0 1" range="{-PLATE_TRAVEL} 0.002" damping="40"/>
        <geom name="plate" type="box" pos="0 0 {-pz}" size="{px} {py} {pz}" material="plate" mass="0.5"/>
        {bump_geoms}
        {border}
      </body>
    </body>
    <body name="target" mocap="true" pos="0 0 0.4"/>
    <body name="gripper" pos="0 0 0.4" gravcomp="1">
      <freejoint/>
      <camera name="wrist" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}" xyaxes="{CAM_XYAXES}" {CAM_LENS}/>
      <geom name="finger_l" type="box" pos="-0.0095 0 0.015" size="0.0085 0.009 0.015" rgba="0.13 0.13 0.14 1" mass="0.02" contype="0" conaffinity="0"/>
      <geom name="finger_r" type="box" pos="0.0095 0 0.015" size="0.0085 0.009 0.015" rgba="0.13 0.13 0.14 1" mass="0.02" contype="0" conaffinity="0"/>
      <geom name="palm" type="box" pos="-0.01 0.012 0.042" size="0.05 0.012 0.012" rgba="0.1 0.1 0.11 1" mass="{GRIPPER_MASS}" contype="0" conaffinity="0"/>
      <body name="pad" gravcomp="1">
      <joint name="pad_spring" type="slide" axis="0 0 1" range="0 {PAD_TRAVEL}" stiffness="{PAD_STIFFNESS}" damping="20"/>
      <geom name="pad" type="box" pos="0 0 0.004" size="0.012 0.012 0.003" rgba="0.2 0.45 0.8 1" mass="0.01" contype="0" conaffinity="0"/>
      <flexcomp name="cloth" type="grid" dim="2" count="{n} {n} 1" spacing="{c['spacing']} {c['spacing']} {c['spacing']}"
                pos="0 0 0" radius="{c['radius']}" mass="{c['mass']}" rgba="0.2 0.45 0.8 1">
        <edge equality="false" damping="0.01"/>
        <elasticity young="{c['young']}" poisson="0.2" thickness="0.001" damping="0.001" elastic2d="stretch"/>
        <contact condim="3" solref="{c['solref']} 1" selfcollide="none" internal="false" friction="0.8 0.005 0.0001"/>
        <pin id="{pins}"/>
      </flexcomp>
      </body>
    </body>
  </worldbody>
  <equality><weld body1="gripper" body2="target" relpose="0 0 0 1 0 0 0" solref="{WELD_SOLREF}"/></equality>
</mujoco>"""


def _tangents(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1)


def sample_episode(seed: int, materials: list[int]) -> EpisodeSpec:
    rng = np.random.default_rng(seed)
    material = int(rng.choice(materials))
    yaw = np.deg2rad(rng.uniform(-PLATE_YAW_DEG, PLATE_YAW_DEG))
    tilt_axis = rng.uniform(-np.pi, np.pi)
    tilt = np.deg2rad(rng.uniform(0.0, PLATE_TILT_DEG))
    R = (Rotation.from_rotvec(tilt * np.array([np.cos(tilt_axis), np.sin(tilt_axis), 0.0]))
         * Rotation.from_euler("z", yaw)).as_matrix()
    pos = np.array([rng.uniform(-PLATE_TRAVEL_XY, PLATE_TRAVEL_XY), rng.uniform(-PLATE_TRAVEL_XY, PLATE_TRAVEL_XY) + 0.35,
                    rng.uniform(*PLATE_Z)])
    off = R @ np.array([rng.normal(0, GOAL_SIGMA_LAT), rng.normal(0, GOAL_SIGMA_LAT), rng.normal(0, GOAL_SIGMA_NORMAL)])
    t1, t2 = _tangents(R[:, 2])
    Rerr = Rotation.from_rotvec(np.deg2rad(GOAL_SIGMA_TILT_DEG) * (rng.normal() * t1 + rng.normal() * t2)).as_matrix()
    # start: above the NOISY area centre along the NOISY normal, tool z = noisy normal, yawed off the area axis
    Rg = Rerr @ R
    start_R = Rg @ Rotation.from_euler("z", np.deg2rad(rng.uniform(-START_YAW_DEG, START_YAW_DEG))).as_matrix()
    start_pos = pos + off + HOVER_HEIGHT * Rg[:, 2]
    bumps = np.column_stack([rng.uniform(-AREA_HALF[0], AREA_HALF[0], N_BUMPS), rng.uniform(-AREA_HALF[1], AREA_HALF[1], N_BUMPS),
                             rng.uniform(*BUMP_RADIUS, N_BUMPS), rng.uniform(*BUMP_RADIUS, N_BUMPS),
                             rng.uniform(*BUMP_HEIGHT, N_BUMPS)])
    return EpisodeSpec(seed, material, pos, R, start_pos, start_R, (off, Rerr), bumps)


class WipeEnv:
    def __init__(self, render: bool = True):
        self.model = mujoco.MjModel.from_xml_string(build_xml())
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, IMAGE_H, IMAGE_W) if render else None
        self.grip_body = self.model.body("gripper").id
        self.grip_qadr = self.model.jnt_qposadr[self.model.body_jntadr[self.grip_body]]
        self.target_mocap = self.model.body("target").mocapid[0]
        self.stand_mocap = self.model.body("stand").mocapid[0]
        self.plate_geom = self.model.geom("plate").id
        self.plate_body = self.model.body("plate").id
        self.bump_geoms = [self.model.geom(f"bump{i}").id for i in range(N_BUMPS)]
        self.spring = self.model.joint("plate_spring").id
        self.spring_qadr = self.model.jnt_qposadr[self.spring]
        self.flex_vadr = self.model.flex_vertadr[0]
        nx, ny = int(round(2 * AREA_HALF[0] / CELL)), int(round(2 * AREA_HALF[1] / CELL))
        gx, gy = np.meshgrid((np.arange(nx) + 0.5) * CELL - AREA_HALF[0], (np.arange(ny) + 0.5) * CELL - AREA_HALF[1])
        self.cells = np.column_stack([gx.ravel(), gy.ravel()])  # area frame
        self.spec: EpisodeSpec | None = None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()

    def reset(self, spec: EpisodeSpec) -> dict:
        self.spec = spec
        _, k, mu, _ = MATERIALS[spec.material]
        self.model.jnt_stiffness[self.spring] = k
        self.model.geom_friction[[self.plate_geom, *self.bump_geoms], 0] = mu
        for g, (u, v, a, b, h) in zip(self.bump_geoms, spec.bumps):
            c = BUMP_C_RATIO * h
            self.model.geom_pos[g] = (u, v, h - c)
            self.model.geom_size[g] = (a, b, c)
            self.model.geom_rbound[g] = max(a, b)
            self.model.geom_aabb[g] = (0, 0, 0, a, b, c)
        mujoco.mj_resetData(self.model, self.data)
        self.data.mocap_pos[self.stand_mocap] = spec.plate_pos
        self.data.mocap_quat[self.stand_mocap] = np.roll(Rotation.from_matrix(spec.plate_R).as_quat(), 1)
        q = np.roll(Rotation.from_matrix(spec.start_R).as_quat(), 1)
        self.data.qpos[self.grip_qadr:self.grip_qadr + 3] = spec.start_pos
        self.data.qpos[self.grip_qadr + 3:self.grip_qadr + 7] = q
        self.data.mocap_pos[self.target_mocap] = spec.start_pos
        self.data.mocap_quat[self.target_mocap] = q
        self.wiped = np.zeros(len(self.cells), dtype=bool)
        self.load, self.peak_load, self.aborted, self.glitch = 0.0, 0.0, False, False
        self.wrench = np.zeros(6)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(SUBSTEPS):  # let the hanging cloth settle at the hover pose
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    # --- geometry -------------------------------------------------------------------------------------------
    def tcp(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.xpos[self.grip_body].copy(), self.data.xmat[self.grip_body].reshape(3, 3).copy()

    def plate_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """The plate top centre and frame NOW (it sinks under load)."""
        R = self.spec.plate_R
        return self.spec.plate_pos + self.data.qpos[self.spring_qadr] * R[:, 2], R

    def area_corners(self, noisy: bool) -> np.ndarray:
        """World corners of the wipe area at REST (the goal is a localisation of the unloaded plate)."""
        p, R = self.spec.plate_pos, self.spec.plate_R
        if noisy:
            off, Rerr = self.spec.goal_error
            p, R = p + off, Rerr @ R
        hx, hy = AREA_HALF
        return np.array([p + R @ np.array([sx * hx, sy * hy, 0.0]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

    def sink(self) -> float:
        return float(-self.data.qpos[self.spring_qadr])

    # --- contact ---------------------------------------------------------------------------------------------
    def _plate_contacts(self) -> tuple[np.ndarray, np.ndarray]:
        """World force of the cloth on the plate (summed) and the contact points."""
        force, pts, buf = np.zeros(3), [], np.zeros(6)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            on_plate = [g >= 0 and self.model.geom_bodyid[g] == self.plate_body for g in con.geom]
            if not any(on_plate):
                continue
            mujoco.mj_contactForce(self.model, self.data, i, buf)
            f = con.frame.reshape(3, 3).T @ buf[:3]  # world force of side 0 on side 1
            force += f if on_plate[1] else -f
            pts.append(con.pos.copy())
        return force, np.array(pts).reshape(-1, 3)

    def _mark_wiped(self, pts: np.ndarray):
        if not len(pts) or self.load < COVER_LOAD:
            return
        p, R = self.plate_frame()
        local = (pts - p) @ R[:, :2]
        d = np.linalg.norm(self.cells[:, None, :] - local[None, :, :], axis=2).min(1)
        self.wiped |= d <= CELL_REACH

    # --- interface -------------------------------------------------------------------------------------------
    def goal_in_tool(self) -> np.ndarray:
        p, R = self.tcp()
        return ((self.area_corners(noisy=True) - p) @ R).ravel().astype(np.float32)

    def observe(self) -> dict:
        """Raw parts; policy_obs.PolicyObservation turns them into the policy's observation.state / eef_pose."""
        p, R = self.tcp()
        obs = {"pose": pose_to_action(p, R), "wrench": self.wrench.astype(np.float32), "corners": self.goal_in_tool()}
        if self.renderer is not None:
            self.renderer.update_scene(self.data, "wrist")
            obs["image"] = self.renderer.render().copy()
        return obs

    def step(self, action: np.ndarray) -> dict:
        """Move the mocap target to the absolute tool pose `action` [xyz, rot6d], interpolated over one control period."""
        p1, R1 = action_to_pose(action)
        p0 = self.data.mocap_pos[self.target_mocap].copy()
        r0 = Rotation.from_quat(np.roll(self.data.mocap_quat[self.target_mocap], -1))
        rel = (r0.inv() * Rotation.from_matrix(R1)).as_rotvec()
        n = self.spec.plate_R[:, 2]
        load, force_w, torque_w = 0.0, np.zeros(3), np.zeros(3)
        for s in range(1, SUBSTEPS + 1):
            u = s / SUBSTEPS
            self.data.mocap_pos[self.target_mocap] = p0 + u * (p1 - p0)
            self.data.mocap_quat[self.target_mocap] = np.roll((r0 * Rotation.from_rotvec(u * rel)).as_quat(), 1)
            mujoco.mj_step(self.model, self.data)
            f, pts = self._plate_contacts()
            load += -f @ n  # the cloth pushes the plate along -n
            force_w -= f  # the plate's reaction on the cloth = on the gripper (the cloth is nearly massless)
            tp, _ = self.tcp()
            if len(pts):
                torque_w += np.cross(pts.mean(0) - tp, -f)
        self.load = load / SUBSTEPS
        self.peak_load = max(self.peak_load, self.load)
        self.aborted |= self.load > FORCE_ABORT
        _, R = self.tcp()
        self.wrench = np.concatenate([R.T @ force_w, R.T @ torque_w]) / SUBSTEPS  # wrist F/T in the tool frame
        self.glitch |= (self.load < GLITCH_LOAD or np.linalg.norm(self.wrench[:3]) > GLITCH_WRIST_K * self.load + GLITCH_WRIST_C
                        or not np.isfinite(self.data.qpos).all())
        self._mark_wiped(self._plate_contacts()[1])
        return self.observe()

    def wiped_fraction(self) -> float:
        return float(self.wiped.mean())

    def success(self) -> bool:
        return self.wiped_fraction() >= WIPED_SUCCESS and not self.aborted and not self.glitch
