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


COMPLETE_SPRITE_MAX_MM = 5.0  # the closed sprites (0, 4 mm; 800+ frames each) have the whole black fingertips; SAM 3
# misses the fingertips in many open frames, so wider widths shift the closed sprite's fingers instead


@lru_cache(maxsize=1)
def _finger_sprites():
    """{mean width mm: RGBA sprite} of the closed-width sprites cut from real frames (finger_sprites.py), the gripper's
    centre column, and the sideways move of one finger per mm of gripper width (px), measured on the bright silicone
    pads of the closed vs the open sprite (the open sprite lacks the dark fingertips, which would bias it)."""
    info = json.load(open(ROOT / "out/sprites/fingers.json"))
    load = lambda name: cv2.cvtColor(cv2.imread(str(ROOT / f"out/sprites/{name}.png"), cv2.IMREAD_UNCHANGED),  # noqa: E731
                                     cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255  # fmt: skip
    all_sprites = {v["mean_width_mm"]: load(name) for name, v in info.items() if name != "held"}
    ws = sorted(all_sprites)
    cols = np.arange(camera.WIDTH)
    pads = lambda s: (s[..., 3] > 0.5) & (s[..., :3].mean(axis=2) > 0.18)  # noqa: E731 (pads ~0.3, black tips ~0.1)
    closed, opened = pads(all_sprites[ws[0]]), pads(all_sprites[ws[-1]])
    side = lambda m, a, b: (m[:, a:b].sum(axis=0) @ cols[a:b]) / m[:, a:b].sum()  # noqa: E731 (pad column centroid)
    pad_cols = np.flatnonzero(closed[camera.HEIGHT - 15 :].any(axis=0))
    centre = int(round((pad_cols.min() + pad_cols.max()) / 2))  # the gap between the two closed pads
    right = lambda m: side(m, centre, camera.WIDTH)  # noqa: E731
    px_per_mm = (right(opened) - right(closed)) / (ws[-1] - ws[0])  # one finger moves half the width change
    complete = {w: s for w, s in all_sprites.items() if w <= COMPLETE_SPRITE_MAX_MM}
    return complete, centre, float(px_per_mm)


def finger_sprite(width_mm):
    """The fingers at this width: the nearest real-frame sprite, each finger (with its black fingertip) moved
    sideways by the remaining width difference."""
    sprites, centre, px_per_mm = _finger_sprites()
    w0 = min(sprites, key=lambda w: abs(w - width_mm))
    src = sprites[w0]
    shift = int(round((width_mm - w0) * px_per_mm))
    if shift == 0:
        return src
    out = np.zeros_like(src)
    left, right = src[:, :centre], src[:, centre:]
    if shift > 0:  # wider: the left finger moves left, the right one right
        out[:, : centre - shift] = left[:, shift:]
        out[:, centre + shift :] = right[:, : right.shape[1] - shift]
    else:
        s = -shift
        out[:, s:centre] = np.maximum(out[:, s:centre], left[:, : centre - s])
        seg = right[:, s:]
        out[:, centre : centre + seg.shape[1]] = np.where(seg[..., 3:4] > out[:, centre : centre + seg.shape[1], 3:4], seg, out[:, centre : centre + seg.shape[1]])
    return out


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


SUPPORT_MM = (15.0, 40.0)  # full weight within 15 mm of a training camera of that state, none beyond 40 mm
STATE_NAMES = {0: "on_hole", 1: "partial", 2: "seated"}


@lru_cache(maxsize=3)
def _state_cams(state):
    return np.load(ROOT / f"out/splat/state_{STATE_NAMES[state]}_cams.npy")


def view_support(robot_pose, state):
    """1 = this camera pose is among the state splat's training views, 0 = far from all of them."""
    c = (camera.base_T_tcp(np.asarray(robot_pose, float)) @ camera.tcp_T_camera())[:3, 3]
    d = np.linalg.norm(_state_cams(state) - c, axis=1).min() * 1000
    return float(np.clip((SUPPORT_MM[1] - d) / (SUPPORT_MM[1] - SUPPORT_MM[0]), 0.0, 1.0))


PLUG_IDX = "out/splat/plug_gauss_idx_{}.npy"  # plug Gaussians per state splat (plug_gaussians.py: in the SAM 3 plug
# mask in > 80 % of that state's views; robust to the splat's poor depth)


@lru_cache(maxsize=3)
def _posed_background(state):
    """the state splat without its plug, on the device."""
    p = torch.load(ROOT / STATE_SPLATS[state])
    keep = torch.ones(len(p["means"]), dtype=torch.bool)
    keep[torch.tensor(np.load(ROOT / PLUG_IDX.format(STATE_NAMES[state])))] = False
    return {k: v[keep].to(DEVICE) for k, v in p.items()}


@lru_cache(maxsize=1)
def _posed_plug():
    """the plug Gaussians of the seated splat (the best-covered plug: seen close up and from far)."""
    p = torch.load(ROOT / STATE_SPLATS[2])
    idx = torch.tensor(np.load(ROOT / PLUG_IDX.format("seated")))
    return {k: v[idx].to(DEVICE) for k, v in p.items()}


BACKGROUND_FADE = 5  # frames over which the background cross-fades to the new state's splat after a state change


def background_schedule(plug_states, robot_poses, fade=BACKGROUND_FADE):
    """per frame {state: weight} of the plug-free backgrounds: the current plug state's own splat (best accuracy:
    trained on that state's frames), cross-faded over `fade` frames after a state change (no jump), and blended into
    the seated splat where the camera is outside that state splat's training views (view_support)."""
    out, prev, since = [], None, fade
    for st, pose in zip(np.asarray(plug_states).astype(int), robot_poses):
        if prev is not None and st != prev:
            old, since = prev, 0
        w_new = min(1.0, (since + 1) / (fade + 1)) if since < fade else 1.0
        weights = {}
        for state, w in ((st, w_new), (old if since < fade else st, 1.0 - w_new)):
            if w <= 0:
                continue
            support = 1.0 if state == 2 else view_support(pose, state)
            weights[state] = weights.get(state, 0.0) + w * support
            weights[2] = weights.get(2, 0.0) + w * (1.0 - support)
        out.append({k: v for k, v in weights.items() if v > 0.01})
        prev, since = st, since + 1
    return out


def _quat_mul(a, b):  # (w, x, y, z), a: (4,), b: (N, 4)
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], dim=-1)  # fmt: skip


def render_wrist_posed(robot_pose, gripper_state, plug_pose, plug_offset, plug_in_gripper=False, background=None):
    """The wrist image with the plug where the PHYSICS puts it: the seated splat's plug Gaussians moved rigidly by the
    plug's displacement from its seated pose (plug_offset = (dx, dy, dz) m relative to the seated pose and the sheet,
    rotation = plug_pose's quaternion), on the seated splat without its plug. One render path for every plug state
    (no switching between state splats). Before the release (plug_in_gripper): the empty cell + the held sprite."""
    if plug_in_gripper:
        return render_wrist(robot_pose, gripper_state, None, plug_in_gripper=True, plug_state=0)
    plug = _posed_plug()
    hole = torch.tensor(json.load(open(ROOT / "out/hole_triangulated.json"))["hole_centre"], dtype=torch.float32,
                        device=DEVICE)  # fmt: skip
    q = np.asarray(plug_pose[3:7], float)
    R = torch.tensor(Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(), dtype=torch.float32, device=DEVICE)
    t = torch.tensor(np.asarray(plug_offset, float), dtype=torch.float32, device=DEVICE)
    plug_means = (plug["means"] - hole) @ R.T + hole + t
    plug_quats = _quat_mul(torch.tensor(q, dtype=torch.float32, device=DEVICE), F.normalize(plug["quats"], dim=-1))
    view = np.linalg.inv(camera.base_T_tcp(np.asarray(robot_pose, float)) @ camera.tcp_T_camera())
    K = torch.tensor(camera.K, dtype=torch.float32, device=DEVICE)
    viewmat = torch.tensor(view, dtype=torch.float32, device=DEVICE)[None]
    image = 0.0
    for state, w in (background or {2: 1.0}).items():
        bg = _posed_background(state)
        with torch.no_grad():
            img, _, _ = rasterization(
                torch.cat([bg["means"], plug_means]),
                torch.cat([F.normalize(bg["quats"], dim=-1), plug_quats]),
                torch.cat([bg["scales"], plug["scales"]]).exp(),
                torch.sigmoid(torch.cat([bg["opacities"], plug["opacities"]])),
                torch.sigmoid(torch.cat([bg["colors"], plug["colors"]])),
                viewmat, K[None], camera.WIDTH, camera.HEIGHT, packed=False,
            )  # fmt: skip
        image = image + w * img[0].clamp(0, 1).cpu().numpy()
    sprite = finger_sprite(float(np.asarray(gripper_state).ravel()[0]) * 1000)
    a = sprite[..., 3:4]
    return ((sprite[..., :3] * a + image * (1 - a)) * 255).astype(np.uint8)


def render_wrist(robot_pose, gripper_state, plug_pose, hole=None, plug_in_gripper=False, plug_state=None):
    """(180, 320, 3) uint8 RGB wrist image. The released plug, the hole's collar and whether light comes through the
    hole come from the state's splat (learned from the real frames of that state) when `plug_state` (0/1/2) is
    given (the physics' state: 0 on the hole, 1 partly in, 2 seated); without it, the older hand-made dark disk at
    `plug_pose` is drawn on the empty cell. `hole` is accepted for
    the shared interface (the splats contain the sheet)."""
    width_mm = float(np.asarray(gripper_state).ravel()[0]) * 1000
    if plug_state is not None and not plug_in_gripper and int(plug_state) != 2:
        # the on-hole / partly-in splats only saw close-up push views (a real demo never lifts away before the seat):
        # outside their training views they are unconstrained (black smears, floaters), so blend into the seated
        # splat -- the only state seen from far, and from far a partly-in plug looks almost seated
        w = view_support(robot_pose, int(plug_state))
        image = _render_layers(robot_pose, None, int(plug_state)) if w > 0 else 0.0
        if w < 1:
            image = w * image + (1 - w) * _render_layers(robot_pose, None, 2)
    elif plug_state is not None:
        image = _render_layers(robot_pose, None, "empty" if plug_in_gripper else int(plug_state))
    else:
        image = _render_layers(robot_pose, None if plug_in_gripper else plug_pose)
    sprite = _sprite() if plug_in_gripper else finger_sprite(width_mm)
    a = sprite[..., 3:4]
    image = sprite[..., :3] * a + image * (1 - a)
    return (image * 255).astype(np.uint8)


# B22: one plug-free cell splat from all frames (cell_splat.py: view-balanced; held-out error 9 -> 16 at 0 -> 40 mm
# from the training views, vs 15 -> 30 for the old per-state splats) + the plug as Gaussians on its known shape
# (plug_splat.py), posed by the physics. One render path for every plug state and every camera pose.
CELL_SPLAT = "out/splat/cell.pt"
PLUG_SHAPE = "out/splat/plug_shape.pt"


@lru_cache(maxsize=1)
def _cell():
    p = torch.load(ROOT / CELL_SPLAT)
    return {"means": p["means"].to(DEVICE), "quats": F.normalize(p["quats"], dim=-1).to(DEVICE),
            "scales": p["scales"].exp().to(DEVICE), "opacities": torch.sigmoid(p["opacities"]).to(DEVICE),
            "colors": torch.sigmoid(p["colors"]).to(DEVICE)}  # fmt: skip


def cell_without_hole_light(c, hole):
    """the cell splat minus its Gaussians in the hole's cylinder (the see-through light, whose depth is poor: it
    floats in front of a plug on the hole)."""
    rel = c["means"] - hole
    keep = ~((torch.linalg.norm(rel[:, :2], dim=1) < HOLE_CLEAR_RADIUS_M) & (rel[:, 2] > -HOLE_CLEAR_DEPTH_M)
             & (rel[:, 2] < 0.012))  # fmt: skip
    return {k: v[keep] for k, v in c.items()}


@lru_cache(maxsize=1)
def _cell_cleared():
    hole = torch.tensor(json.load(open(ROOT / "out/hole_triangulated.json"))["hole_centre"], dtype=torch.float32,
                        device=DEVICE)  # fmt: skip
    return cell_without_hole_light(_cell(), hole)


@lru_cache(maxsize=1)
def _plug_shape():
    p = torch.load(ROOT / PLUG_SHAPE)
    return {"means": p["means"].to(DEVICE), "quats": F.normalize(p["quats"], dim=-1).to(DEVICE),
            "scales": p["scales"].exp().to(DEVICE), "opacities": torch.sigmoid(p["opacities"]).to(DEVICE),
            "colors": torch.sigmoid(p["colors"]).to(DEVICE)}  # fmt: skip


def render_wrist_twin(robot_pose, gripper_state, plug_pose=None, plug_offset=None, plug_in_gripper=False):
    """(180, 320, 3) uint8: the cell + the plug at the physics' pose (plug_offset (3,) m from its seated pose, rotation
    from plug_pose's (w, x, y, z) quaternion) + the finger sprite; before the release the held sprite (the plug in the
    gripper is rigid in the camera) over the cell."""
    c = _cell() if plug_in_gripper else _cell_cleared()
    parts = [c]
    if not plug_in_gripper:
        pl = _plug_shape()
        hole = torch.tensor(json.load(open(ROOT / "out/hole_triangulated.json"))["hole_centre"], dtype=torch.float32,
                            device=DEVICE)  # fmt: skip
        q = np.asarray(plug_pose[3:7], float)
        R = torch.tensor(Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(), dtype=torch.float32, device=DEVICE)
        t = torch.tensor(np.asarray(plug_offset, float), dtype=torch.float32, device=DEVICE)
        parts.append({**pl, "means": (pl["means"] - hole) @ R.T + hole + t,
                      "quats": _quat_mul(torch.tensor(q, dtype=torch.float32, device=DEVICE), pl["quats"])})  # fmt: skip
    cat = {k: torch.cat([p[k] for p in parts]) for k in c}
    view = np.linalg.inv(camera.base_T_tcp(np.asarray(robot_pose, float)) @ camera.tcp_T_camera())
    K = torch.tensor(camera.K, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        img, _, _ = rasterization(cat["means"], cat["quats"], cat["scales"], cat["opacities"], cat["colors"],
                                  torch.tensor(view, dtype=torch.float32, device=DEVICE)[None], K[None],
                                  camera.WIDTH, camera.HEIGHT, packed=False)  # fmt: skip
    image = img[0].clamp(0, 1).cpu().numpy()
    width_mm = float(np.asarray(gripper_state).ravel()[0]) * 1000
    sprite = _sprite() if plug_in_gripper else finger_sprite(width_mm)
    a = sprite[..., 3:4]
    return ((sprite[..., :3] * a + image * (1 - a)) * 255).astype(np.uint8)
