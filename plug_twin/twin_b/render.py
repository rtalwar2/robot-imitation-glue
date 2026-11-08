"""Twin B wrist-camera renderer: splat background + released plug (dark rubber Gaussians) + gripper photo sprite.

Layers, back to front:
1. the cell: the pruned Gaussian splat of the fit episodes (plug_twin/out/splat/splat_pruned.pt), robot base frame;
2. the plug when it is NOT in the gripper: a disk-shaped cloud of dark rubber Gaussians (top cap + rim) at plug_pose;
3. the gripper, rigid in the camera frame: the "held" photo sprite while the plug is in the gripper, otherwise the
   two finger regions of that sprite shifted by the gripper width (1.875 px per mm per finger, 24 mm = held pose).
Needs ~/tools/splat_env (torch + gsplat) and a CUDA GPU.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import camera  # noqa: E402

DEVICE = "cuda"
PLUG_RADIUS_M = 0.0125  # top cap seen from above (fits the held sprite: ~40-45 px at ~1.9 px/mm)
PLUG_CAP_M = 0.004
PLUG_RGB = (0.07, 0.07, 0.08)
HOLE_CLEAR_RADIUS_M = 0.012  # splat Gaussians removed around the plug axis when the plug is on / in the hole
HOLE_CLEAR_DEPTH_M = 0.03
PX_PER_MM = 45 / 24
HELD_WIDTH_MM = 24.0
FINGER_BOXES = {"left": (120, 140, 152), "right": (180, 206, 152)}


# background splat per plug state (state_splats.py): 0 = not released / no plug on the hole (the empty cell),
# 1 = on the hole or partially in (the "on_hole" splat), 2 = seated
STATE_SPLATS = {
    "empty": "out/splat/splat_pruned.pt",
    0: "out/splat/state_on_hole.pt",
    1: "out/splat/state_partial.pt",
    2: "out/splat/state_seated.pt",
}  # in the gripper -> empty cell; physics plug_state 0 / 1 / 2


LOCAL_RADIUS_M = 0.06
SPLICE_LOCAL = (
    False  # splicing state splats onto the empty cell left a seam: the state splats are trained locally instead
)


@lru_cache(maxsize=4)
def _scene(plug_state="empty"):
    """The state's splat, composed LOCALLY: its Gaussians within LOCAL_RADIUS_M of the hole + the empty-cell splat's
    Gaussians outside (the fine-tuning otherwise leaves floaters, e.g. speckle at the top border, far from the hole).
    """
    p = torch.load(ROOT / STATE_SPLATS[plug_state])
    if plug_state != "empty" and SPLICE_LOCAL:
        base = torch.load(ROOT / STATE_SPLATS["empty"])
        hole = torch.tensor(json.load(open(ROOT / "out/hole_triangulated.json"))["hole_centre"], dtype=torch.float32)
        near = torch.linalg.norm(p["means"] - hole, dim=1) < LOCAL_RADIUS_M
        far_base = torch.linalg.norm(base["means"] - hole, dim=1) >= LOCAL_RADIUS_M
        p = {k: torch.cat([p[k][near], base[k][far_base]]) for k in p}
    return {k: v.to(DEVICE) for k, v in p.items()}


@lru_cache(maxsize=1)
def _sprite():
    held = cv2.cvtColor(cv2.imread(str(ROOT / "out/sprites/held.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    return held.astype(np.float32) / 255


def _plug_gaussians(plug_pose, n=1500, seed=0):
    """A dark rubber disk: a filled top cap plus its rim, in the plug frame (z = plug axis, pointing up), posed."""
    rng = np.random.default_rng(seed)
    r = PLUG_RADIUS_M * np.sqrt(rng.random(n))
    t = rng.random(n) * 2 * np.pi
    z = rng.random(n) * PLUG_CAP_M
    local = np.column_stack([r * np.cos(t), r * np.sin(t), z])
    R = Rotation.from_quat(np.asarray(plug_pose[3:7])[[1, 2, 3, 0]]).as_matrix()  # plug_pose: xyz + quat (w, x, y, z)
    world = local @ R.T + np.asarray(plug_pose[:3])
    shade = 1.0 + 0.6 * (r / PLUG_RADIUS_M) ** 4  # a slightly lighter rim
    colours = np.clip(np.outer(shade, PLUG_RGB), 0, 1)
    return world, colours


def _render_layers(robot_pose, plug_pose=None, plug_state="empty"):
    p = _scene(plug_state)
    means, colours = p["means"], torch.sigmoid(p["colors"])
    scales, quats, opac = p["scales"].exp(), F.normalize(p["quats"], dim=-1), torch.sigmoid(p["opacities"])
    if plug_pose is not None:
        # the released plug covers the hole: drop the splat's see-through-hole light, which (imprecise depth) floats
        # just in front of the plug -- every splat Gaussian within the hole's cylinder around the plug axis
        axis = Rotation.from_quat(np.asarray(plug_pose[3:7])[[1, 2, 3, 0]]).as_matrix()[:, 2]
        rel = means - torch.tensor(np.asarray(plug_pose[:3]), dtype=torch.float32, device=DEVICE)
        along = rel @ torch.tensor(axis, dtype=torch.float32, device=DEVICE)
        radial = torch.linalg.norm(
            rel - along[:, None] * torch.tensor(axis, dtype=torch.float32, device=DEVICE), dim=1
        )
        keep = ~((radial < HOLE_CLEAR_RADIUS_M) & (along.abs() < HOLE_CLEAR_DEPTH_M))
        means, colours, scales, quats, opac = means[keep], colours[keep], scales[keep], quats[keep], opac[keep]
        pm, pc = _plug_gaussians(plug_pose)
        k = len(pm)
        means = torch.cat([means, torch.tensor(pm, dtype=torch.float32, device=DEVICE)])
        colours = torch.cat([colours, torch.tensor(pc, dtype=torch.float32, device=DEVICE)])
        scales = torch.cat([scales, torch.full((k, 3), 0.0008, device=DEVICE)])
        quats = torch.cat([quats, torch.tensor([[1.0, 0, 0, 0]], device=DEVICE).expand(k, 4)])
        opac = torch.cat([opac, torch.full((k,), 0.95, device=DEVICE)])
    view = np.linalg.inv(camera.base_T_tcp(np.asarray(robot_pose, float)) @ camera.tcp_T_camera())
    K = torch.tensor(camera.K, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        img, _, _ = rasterization(means, quats, scales, opac, colours, torch.tensor(view, dtype=torch.float32, device=DEVICE)[None],
                                  K[None], camera.WIDTH, camera.HEIGHT, packed=False)  # fmt: skip
    return img[0].clamp(0, 1).cpu().numpy()


FINGER_BINS_MM = [(-1, 2), (2, 10), (10, 20), (28, 50)]  # finger_sprites.py: sprites cut from real frames per width


@lru_cache(maxsize=8)
def _finger_bin_sprite(lo, hi):
    path = ROOT / f"out/sprites/fingers_{lo}-{hi}mm.png"
    if not path.exists():
        return None
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255


def finger_sprite(width_mm):
    """The real-frame sprite of the fingers at this width (nearest width bin); the shifted held sprite as fallback."""
    centres = [((lo + hi) / 2, (lo, hi)) for lo, hi in FINGER_BINS_MM]
    _, (lo, hi) = min(centres, key=lambda c: abs(c[0] - width_mm))
    sprite = _finger_bin_sprite(lo, hi)
    return sprite if sprite is not None else _finger_sprite(width_mm)


def _finger_sprite(width_mm):
    held = _sprite()
    h, w = held.shape[:2]
    out = np.zeros_like(held)
    shift = int(round((HELD_WIDTH_MM - width_mm) / 2 * PX_PER_MM))
    for side, (x0, x1, y0) in FINGER_BOXES.items():
        region = np.zeros((h, w), bool)
        region[y0:, x0:x1] = True
        finger = region & (held[..., 3] > 0) & (held[..., :3].mean(axis=2) > 0.2)
        ys, xs = np.nonzero(finger)
        out[ys, np.clip(xs + (shift if side == "left" else -shift), 0, w - 1)] = held[ys, xs]
    return out


def render_wrist(robot_pose, gripper_state, plug_pose, hole=None, plug_in_gripper=False, plug_state=None):
    """(180, 320, 3) uint8 RGB wrist image. The released plug, the hole's collar and whether light comes through the
    hole come from the state's splat (learned from the real frames of that state) when `plug_state` (0/1/2) is
    given (the physics' state: 0 on the hole, 1 partly in, 2 seated); without it, the older hand-made dark disk at
    `plug_pose` is drawn on the empty cell. `hole` is accepted for
    the shared interface (the splats contain the sheet)."""
    width_mm = float(np.asarray(gripper_state).ravel()[0]) * 1000
    if plug_state is not None:
        image = _render_layers(robot_pose, None, "empty" if plug_in_gripper else int(plug_state))
    else:
        image = _render_layers(robot_pose, None if plug_in_gripper else plug_pose)
    sprite = _sprite() if plug_in_gripper else finger_sprite(width_mm)
    a = sprite[..., 3:4]
    image = sprite[..., :3] * a + image * (1 - a)
    return (image * 255).astype(np.uint8)
