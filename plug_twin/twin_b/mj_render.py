"""Twin B wrist camera rendered by MuJoCo (OpenGL, EGL offscreen) from a textured mesh scene, instead of Gaussian
splats. A visual-only model: the sheet panel (mesh with the hole cut out, photo texture), the plug (flange, dome, stem;
black rubber material, lit), and a camera with the D435's intrinsics at the hand-eye pose. Each frame copies the
plug pose and the sheet height from the physics (mj_physics.TwinPhysics); the fingers are the real-frame sprites
(render.finger_sprite: rigid in the camera, so pixel-exact).

Assets (out/mesh/): sheet.obj + its texture (SHEET_TEXTURE; provisional: the cell splat baked from above, to be
replaced by an RGB-D scan of the sheet), all geometry in the hole frame (origin = hole centre on the sheet's top).

    r = WristRenderer(); img = r.render(robot_pose (6,), width_m, plug_offset (3,), plug_quat (w,x,y,z), held=False)
"""

import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import mj_physics as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MESH_DIR = ROOT / "out/mesh"
SHEET_TEXTURE = MESH_DIR / "sheet_provisional.png"
SHEET_HALF_MM = (110.0, 90.0)  # texture extent (x, y) around the hole
WIDTH, HEIGHT = 320, 180
FY = 931.0 / 4
RUBBER = 'material="rubber"'


def write_sheet_mesh(path, grid_mm=2.0, r_hole_mm=M.R_HOLE * 1000):
    """a flat panel with the hole cut out, UV = planar over the texture extent."""
    hx, hy = SHEET_HALF_MM
    xs = np.arange(-hx, hx + 1e-6, grid_mm)
    ys = np.arange(-hy, hy + 1e-6, grid_mm)
    verts, uvs, faces = [], [], []
    vid = {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            vid[j, i] = len(verts)
            verts.append((x / 1000, y / 1000, 0.0))
            uvs.append(((x + hx) / (2 * hx), (y + hy) / (2 * hy)))
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if np.hypot(cx, cy) < r_hole_mm:
                continue
            a, b, c, d = vid[j, i], vid[j, i + 1], vid[j + 1, i + 1], vid[j + 1, i]
            faces += [(a, b, c), (a, c, d)]
    with open(path, "w") as f:
        f.writelines("v %.6f %.6f %.6f\n" % v for v in verts)
        f.writelines("vt %.6f %.6f\n" % t for t in uvs)
        f.writelines(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n" for a, b, c in faces)


def _xml():
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    sheet = MESH_DIR / "sheet.obj"
    if not sheet.exists():
        write_sheet_mesh(sheet)
    fovy = np.degrees(2 * np.arctan(HEIGHT / 2 / FY))
    lip_z = -0.0025
    return f"""
<mujoco>
  <visual><headlight ambient=".12 .12 .12" diffuse=".2 .2 .2" specular=".05 .05 .05"/>
          <global offwidth="{WIDTH}" offheight="{HEIGHT}"/><quality shadowsize="2048"/></visual>
  <asset>
    <texture name="sheet" type="2d" file="{SHEET_TEXTURE}"/>
    <material name="sheet" texture="sheet" emission="0.7" specular="0" shininess="0" rgba="1 1 1 1"/>
    <mesh name="sheet" file="{sheet}" inertia="shell"/>
    <material name="backlight" rgba="1 .93 .8 1" emission="1"/>
    <material name="rubber" rgba=".045 .045 .05 1" specular="0.25" shininess="0.4" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0.05 -0.1 0.4" dir="-0.1 0.25 -1" diffuse=".25 .25 .25" specular=".5 .5 .5" castshadow="true"/>
    <body name="sheet" pos="0 0 0">
      <joint name="sheet_z" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <geom type="mesh" mesh="sheet" material="sheet" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="{M.R_HOLE + 0.0006} 0.001" pos="0 0 -0.001" rgba=".55 .55 .57 1" contype="0" conaffinity="0"/>
    </body>
    <geom type="cylinder" size="0.02 0.0005" pos="0 0 -0.03" material="backlight" contype="0" conaffinity="0"/>
    <body name="plug" pos="0 0 0">
      <freejoint name="plug"/>
      <geom type="cylinder" size="{M.R_CAP} {M.H_FLANGE / 2}" pos="0 0 {M.H_FLANGE / 2}" {RUBBER} contype="0" conaffinity="0"/>
      <geom type="cylinder" size="{M.R_DOME} {(M.H_CAP - M.H_FLANGE) / 2}" pos="0 0 {(M.H_CAP + M.H_FLANGE) / 2}" {RUBBER} contype="0" conaffinity="0"/>
      <geom type="ellipsoid" size="{M.R_DOME} {M.R_DOME} 0.0012" pos="0 0 {M.H_CAP}" {RUBBER} contype="0" conaffinity="0"/>
      <geom type="cylinder" size="{M.R_STEM} {M.L_STEM / 2}" pos="0 0 {-M.L_STEM / 2}" {RUBBER} contype="0" conaffinity="0"/>
      <geom type="cylinder" size="{M.R_LIP} 0.0006" pos="0 0 {lip_z}" {RUBBER} contype="0" conaffinity="0"/>
    </body>
    <body name="cam" mocap="true"><camera name="wrist" fovy="{fovy}"/></body>
  </worldbody>
</mujoco>"""


@lru_cache(maxsize=1)
def _hole():
    return np.array(json.load(open(ROOT / "out/hole_triangulated.json"))["hole_centre"])


class WristRenderer:
    def __init__(self):
        import camera

        self.camera = camera
        self.model = mujoco.MjModel.from_xml_string(_xml())
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.plug_q = self.model.joint("plug").qposadr[0]
        self.sheet_q = self.model.joint("sheet_z").qposadr[0]
        self.cam = self.model.body("cam").mocapid[0]
        self.T_tcp_cam = camera.tcp_T_camera()

    def render(self, robot_pose, width_m, plug_offset=None, plug_quat=None, held=False, sheet_dz=0.0):
        import render as splat_render  # the finger / held sprites only

        d = self.data
        d.qpos[self.sheet_q] = sheet_dz
        if held or plug_offset is None:
            d.qpos[self.plug_q : self.plug_q + 3] = [0, 0, -1.0]  # out of sight (the held sprite shows it)
            d.qpos[self.plug_q + 3 : self.plug_q + 7] = [1, 0, 0, 0]
        else:
            d.qpos[self.plug_q : self.plug_q + 3] = np.asarray(plug_offset, float) + [0, 0, sheet_dz]
            d.qpos[self.plug_q + 3 : self.plug_q + 7] = plug_quat
        cam = self.camera.base_T_tcp(np.asarray(robot_pose, float)) @ self.T_tcp_cam
        R = cam[:3, :3] @ np.diag([1, -1, -1.0])  # OpenCV (z forward, y down) -> MuJoCo camera (-z forward, y up)
        d.mocap_pos[self.cam] = cam[:3, 3] - _hole()
        d.mocap_quat[self.cam] = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
        mujoco.mj_forward(self.model, d)
        self.renderer.update_scene(d, camera="wrist")
        image = self.renderer.render().astype(np.float32) / 255
        sprite = splat_render._sprite() if held else splat_render.finger_sprite(float(width_m) * 1000)
        a = sprite[..., 3:4]
        return ((sprite[..., :3] * a + image * (1 - a)) * 255).astype(np.uint8)
