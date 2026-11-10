"""Twin B wrist camera rendered by MuJoCo (OpenGL, EGL offscreen) from a textured mesh scene, instead of Gaussian
splats. A visual-only model: the sheet panel (mesh with the hole cut out, photo texture), the plug (flange, dome, stem;
black rubber material, lit), and a camera with the D435's intrinsics at the hand-eye pose. Each frame copies the
plug pose and the sheet height from the physics (mj_physics.TwinPhysics); the fingers are the real-frame sprites
(render.finger_sprite: rigid in the camera, so pixel-exact).

Assets (out/mesh/): sheet.obj + its texture (SHEET_TEXTURE: the cell splat baked from above, a blurry fallback), all
geometry in the hole frame (origin = hole centre on the sheet's top).

Sheet appearance: by default plain MuJoCo raster (the textured sheet mesh, low-fidelity on purpose, as ABCs evals).
Optional (photo=True): projective texturing from the real wrist frames. No scan of the sheet
exists and its geometry cannot be recovered from the splat (depth noise +-30 mm on the plain metal), so the sheet is
the plane of the hole; per rendered frame, the PHOTO_K real frames nearest to the camera (position + PHOTO_M_PER_RAD x
rotation angle) are warped through that plane into the view (a homography each), fingers and plug masked out (SAM 3),
and blended with weights exp(-(d - d_min) / PHOTO_SIGMA_M), so the nearest dominates and the texture stays sharp,
while farther frames fill what the nearest miss (image borders, the masked fingers / plug).
Pixels no real frame covers are inpainted (a few: finger area, image edges); a view that far from all real frames
(>30 % uncovered) falls back to the MuJoCo-rendered textured sheet. The plug comes from MuJoCo (its
pixels by segmentation, incl. through the hole), and its shadow is the ratio of the MuJoCo sheet with / without it.
The frames' cache: out/mesh/views.npz (python plug_twin/twin_b/mj_render.py --bake-views; FIT episodes only).

    r = WristRenderer(); img = r.render(robot_pose (6,), width_m, plug_offset (3,), plug_quat (w,x,y,z), held=False)
"""

import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import mj_physics as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MESH_DIR = ROOT / "out/mesh"
SHEET_TEXTURE = MESH_DIR / "sheet_provisional.png"
TEXTURE_HALF_MM = (110.0, 90.0)  # SHEET_TEXTURE's extent (x, y) around the hole
SHEET_HALF_MM = (250.0, 250.0)  # the rendered panel: the texture mirror-padded to this (no black frame edges from
# the start height, ~100 mm above the hole)
WIDE_TEXTURE = MESH_DIR / "sheet_wide.png"
WIDTH, HEIGHT = 320, 180
FY = 931.0 / 4
RUBBER = 'material="rubber"'
VIEWS = MESH_DIR / "views.npz"
PHOTO_K = 40  # the nearest ones dominate; farther ones (weight exp(-dd / sigma)) only fill what those miss
PHOTO_SIGMA_M = 0.003
PHOTO_M_PER_RAD = 0.05
PLUG_DILATE_PX = 5  # the plug's SAM 3 mask dilation in the texture frames
FEATHER_PX = 8.0  # each frame's weight ramps up over this distance from its masked pixels / border (no seams)
SS = 2  # MuJoCo renders at SS x the resolution and is box-filtered down (anti-aliased plug edges)  # 10 deg of camera rotation ~ 9 mm of camera translation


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


def write_wide_texture():
    import cv2

    tex = cv2.imread(str(SHEET_TEXTURE))
    px_x, px_y = tex.shape[1] / (2 * TEXTURE_HALF_MM[0]), tex.shape[0] / (2 * TEXTURE_HALF_MM[1])
    ax = int(round((SHEET_HALF_MM[0] - TEXTURE_HALF_MM[0]) * px_x))
    ay = int(round((SHEET_HALF_MM[1] - TEXTURE_HALF_MM[1]) * px_y))
    wide = cv2.copyMakeBorder(tex, ay, ay, ax, ax, cv2.BORDER_REFLECT_101).astype(np.float32)
    inside = np.zeros(wide.shape[:2], np.uint8)
    inside[ay : ay + tex.shape[0], ax : ax + tex.shape[1]] = 1
    dist = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)  # px outside the real texture
    w = np.clip(dist / (15 * px_x), 0, 1)[..., None]  # 15 mm: from the mirrored texture to a blurred plain sheet
    plain = 0.5 * cv2.GaussianBlur(wide, (0, 0), 25 * px_x) + 0.5 * np.median(tex.reshape(-1, 3), 0)
    cv2.imwrite(str(WIDE_TEXTURE), np.clip((1 - w) * wide + w * plain, 0, 255).astype(np.uint8))


def _xml():
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    sheet = MESH_DIR / "sheet_wide.obj"
    if not sheet.exists():
        write_sheet_mesh(sheet, grid_mm=2.5)
    if not WIDE_TEXTURE.exists():
        write_wide_texture()
    fovy = np.degrees(2 * np.arctan(HEIGHT / 2 / FY))
    lip_z = -0.0025
    return f"""
<mujoco>
  <visual><headlight ambient=".12 .12 .12" diffuse=".2 .2 .2" specular=".05 .05 .05"/>
          <global offwidth="{WIDTH * SS}" offheight="{HEIGHT * SS}"/><quality shadowsize="2048"/></visual>
  <asset>
    <texture name="sheet" type="2d" file="{WIDE_TEXTURE}"/>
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


def bake_views(episodes=None):
    """the real wrist frames for the photo texture: images, masks (1 = sheet: fingers and the dilated SAM 3 plug
    removed, cell_splat.episode_views) and camera poses (base_T_camera), FIT episodes only."""
    import sys

    sys.path.insert(0, str(ROOT))
    import cell_splat
    import train_splat as ts

    episodes = episodes or ts.FIT
    cell_splat.PLUG_DILATE = PLUG_DILATE_PX  # the splat's 15 px leaves a ring around the plug that no near frame covers
    views = [cell_splat.episode_views(e) for e in episodes]
    imgs, vms, masks, _ = (np.concatenate(a) for a in zip(*views))
    ep = np.concatenate([np.full(len(v[0]), e) for e, v in zip(episodes, views)])
    feather = np.empty(masks.shape, np.uint8)
    for i, m in enumerate(masks):  # 0 at masked pixels and the image border, ramping to 1 over FEATHER_PX
        m = np.pad((m > 0.5).astype(np.uint8), 1)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)[1:-1, 1:-1]
        feather[i] = (np.clip((dist - 2) / FEATHER_PX, 0, 1) * 255).round()  # 2 px margin: no finger bleed
    np.savez(VIEWS, images=(imgs * 255).round().astype(np.uint8), masks=feather,
             cams=np.linalg.inv(vms.astype(np.float64)), episode=ep)  # fmt: skip
    print(VIEWS, len(imgs), "frames")


class WristRenderer:
    def __init__(self, photo=False, exclude_episodes=()):
        import camera

        self.camera = camera
        self.model = mujoco.MjModel.from_xml_string(_xml())
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, HEIGHT * SS, WIDTH * SS)
        self.seg = mujoco.Renderer(self.model, HEIGHT * SS, WIDTH * SS)
        self.seg.enable_segmentation_rendering()
        self.plug_q = self.model.joint("plug").qposadr[0]
        self.sheet_q = self.model.joint("sheet_z").qposadr[0]
        self.cam = self.model.body("cam").mocapid[0]
        self.plug_geoms = set(np.flatnonzero(self.model.geom_bodyid == self.model.body("plug").id).tolist())
        self.T_tcp_cam = camera.tcp_T_camera()
        self.K = camera.K * np.array([[WIDTH / camera.WIDTH], [HEIGHT / camera.HEIGHT], [1]])
        self.photo = photo
        if photo:
            v = np.load(VIEWS)
            keep = ~np.isin(v["episode"], list(exclude_episodes))  # e.g. the replayed episode itself
            self.v_images = v["images"][keep]  # uint8: float32 would be ~2.4 GB
            self.v_masks = v["masks"][keep]  # feathered weight, 0..255
            self.v_cams = v["cams"][keep]
            self.v_view = np.linalg.inv(self.v_cams)

    def _photo_sheet(self, cam, plane_z):
        """(H, W, 3) the nearest real frames warped through the sheet plane into this camera, and (H, W) their weight."""
        d_pos = np.linalg.norm(self.v_cams[:, :3, 3] - cam[:3, 3], axis=1)
        cos = (np.einsum("nij,ij->n", self.v_cams[:, :3, :3], cam[:3, :3]) - 1) / 2
        d = d_pos + PHOTO_M_PER_RAD * np.arccos(np.clip(cos, -1, 1))
        near = np.argpartition(d, PHOTO_K)[:PHOTO_K]
        near = near[np.argsort(d[near])]
        px = np.array([[40.0, 30], [WIDTH - 40, 30], [WIDTH - 40, HEIGHT - 30], [40, HEIGHT - 30]])
        rays = cam[:3, :3] @ np.linalg.inv(self.K) @ np.c_[px, np.ones(4)].T
        X = cam[:3, 3, None] + rays * (plane_z - cam[2, 3]) / rays[2]  # (3, 4) on the sheet plane
        acc = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        wsum = np.zeros((HEIGHT, WIDTH), np.float32)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        size = (WIDTH, HEIGHT)
        for i in near:
            w_i = float(np.exp(-(d[i] - d[near[0]]) / PHOTO_SIGMA_M))
            if np.mean(wsum < 100 * w_i) < 0.002:  # the rest would change < 1 % of almost every pixel
                break
            Xc = self.v_view[i, :3, :3] @ X + self.v_view[i, :3, 3:]
            uv = self.camera.K @ Xc
            H = cv2.getPerspectiveTransform(px.astype(np.float32), (uv[:2] / uv[2]).T.astype(np.float32))
            img = cv2.warpPerspective(self.v_images[i], H, size, flags=flags, borderMode=cv2.BORDER_CONSTANT)
            m = cv2.warpPerspective(self.v_masks[i], H, size, flags=flags, borderMode=cv2.BORDER_CONSTANT)
            img = img.astype(np.float32) / 255
            w = m.astype(np.float32) * (w_i / 255)
            acc += img * w[..., None]
            wsum += w
        return acc / np.maximum(wsum, 1e-6)[..., None], wsum

    def _set(self, plug_offset, plug_quat, sheet_dz, show_plug):
        d = self.data
        d.qpos[self.sheet_q] = sheet_dz
        if not show_plug:
            d.qpos[self.plug_q : self.plug_q + 3] = [0, 0, -1.0]  # out of sight
            d.qpos[self.plug_q + 3 : self.plug_q + 7] = [1, 0, 0, 0]
        else:
            d.qpos[self.plug_q : self.plug_q + 3] = np.asarray(plug_offset, float) + [0, 0, sheet_dz]
            d.qpos[self.plug_q + 3 : self.plug_q + 7] = plug_quat
        mujoco.mj_forward(self.model, d)

    def _render(self, renderer):
        """the frame at (HEIGHT, WIDTH): float RGB 0..1, or for the segmentation renderer the plug's coverage 0..1."""
        renderer.update_scene(self.data, camera="wrist")
        out = renderer.render()
        if renderer is self.seg:
            out = np.isin(out[..., 0], list(self.plug_geoms)).astype(np.float32)
        else:
            out = out.astype(np.float32) / 255
        return cv2.resize(out, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

    def render(self, robot_pose, width_m, plug_offset=None, plug_quat=None, held=False, sheet_dz=0.0):
        import render as splat_render  # the finger / held sprites only

        d = self.data
        cam = self.camera.base_T_tcp(np.asarray(robot_pose, float)) @ self.T_tcp_cam
        R = cam[:3, :3] @ np.diag([1, -1, -1.0])  # OpenCV (z forward, y down) -> MuJoCo camera (-z forward, y up)
        d.mocap_pos[self.cam] = cam[:3, 3] - _hole()
        d.mocap_quat[self.cam] = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
        show_plug = not held and plug_offset is not None
        self._set(plug_offset, plug_quat, sheet_dz, show_plug)
        image = self._render(self.renderer)
        if self.photo:
            photo, w = self._photo_sheet(cam, _hole()[2] + sheet_dz)
            hole_mask = (w < 1e-6).astype(np.uint8)
            if hole_mask.mean() < 0.3:  # a few uncovered pixels (fingers, image edges): inpainted from around them
                photo8 = (np.clip(photo, 0, 1) * 255).astype(np.uint8)
                sheet = cv2.inpaint(photo8, hole_mask, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
            else:  # far from every real view: the MuJoCo-rendered sheet fills in
                a = (w >= 1e-6)[..., None]
                sheet = np.where(a, photo, image)
            if show_plug:
                plug_a = self._render(self.seg)[..., None]
                self._set(plug_offset, plug_quat, sheet_dz, False)
                bare = self._render(self.renderer)
                lum = bare.mean(-1)
                shadow = np.clip(image.mean(-1) / np.maximum(lum, 1e-3), 0, 1)
                shadow = np.where((lum > 0.02) & (plug_a[..., 0] < 0.01), shadow, 1.0)[..., None]
                image = image * plug_a + sheet * shadow * (1 - plug_a)
            else:
                image = sheet
        sprite = splat_render._sprite() if held else splat_render.finger_sprite(float(width_m) * 1000)
        a = sprite[..., 3:4]
        return ((sprite[..., :3] * a + image * (1 - a)) * 255).astype(np.uint8)


if __name__ == "__main__":
    import sys

    if "--bake-views" in sys.argv:
        bake_views()
