"""
Tag-free sheet pose: the panel's holes seen from home, matched to the phone-photo hole map (sheet_map.json).

One wrist frame at home -> SAM 3 "hole" + "grommet" centres -> grid search over the panel's placement (base x, y and
yaw about the nominal pose) scoring detections that land on a projected map hole -> PnP on mutual nearest pairs. The
map frame is the big tag's frame (the map was aligned to the tag's corners), so the result replaces the tag pose.

    python -m robot_imitation_glue.ur5station.plugs.sheet_map   # check at home: pose + plan for holes 1-5, no motion

Measured 2026-12-12 (Raman's panel, holes 1-5 vs the close-up check): offline over 57 tool runs median 6.2 mm
uncorrected; live in 5 placements (moved up to ~20 cm, turned end for end, tag covered or removed) and 3 lightings
all holes found, corrected 0.6-2.5 mm median in the usual orientation, uncorrected 0.7-7.6 mm; exposure x1/8..x4 and
17 image augmentations x 7 frames all posed (shift <= 9.8 mm). The close-up hole check fixes up to 25 mm.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MAP_PATH = Path(__file__).with_name("sheet_map.json")
PROMPTS = {"hole": 0.4, "grommet": 0.4}  # SAM 3 prompt -> score threshold; a plug's two masks merge (DEDUP_PX)
DEDUP_PX = 6.0
ELLIPSE_PX = (6.0, 140.0)  # major axis of a detection at home (66 cm): screw holes .. the big round openings
GATE_PX = 8.0  # soft-match gate of the fine search
REFINE_GATES_PX = (8.0, 5.0, 4.0)  # PnP passes on mutual nearest pairs
MIN_PAIRS = 6  # PnP needs at least this many pairs per pass
MIN_INLIERS, MAX_RMS_PX = 10, 3.0  # trusted pose (a wrong one had 4-5 inliers, the right ones 15-29, 2026-12-12)
# fewer holes: only with the closer look's check (panel turned 180 deg: the home view holds 8-13 map holes, run 45-47)
CHECK_MIN_INLIERS = 7
CORRECT_MAX_TURN_DEG = 45.0  # the corrections were measured in the usual orientation; turned end for end they hurt


@dataclass(frozen=True)
class Search:
    xy_m: float  # +- around the nominal placement
    yaw_deg: float
    xy_step_m: float
    yaw_step_deg: float
    top_k: int  # coarse cells refined (several when the coarse grid is wide and a single best cell can be wrong)
    coarse_gate_px: float


NORMAL = Search(0.15, 20.0, 0.01, 1.0, 1, GATE_PX)
# the panel moved further or turned (placement D: ~175 deg, 17 cm): the true pose can lie between 2 cm / 3 deg cells
WIDE = Search(0.35, 180.0, 0.02, 3.0, 30, 30.0)
# the closer look: around the home pose (run 45: 13 mm off when turned end for end, no corrections, 10-12 inliers)
CLOSE = Search(0.03, 4.0, 0.005, 0.5, 3, 30.0)


def load_map(path=MAP_PATH):
    data = json.loads(Path(path).read_text())
    return {
        "holes": np.asarray(data["holes"], float),
        "registry_to_map": {int(k): int(v) for k, v in data["registry_to_map"].items()},
        "corrections": {int(k): np.asarray(v["xyz"], float) for k, v in data["corrections"].items()},
        "nominal": np.asarray(data["nominal_base_from_sheet"], float),
    }


def project(cam_from_x, points, K):
    """Pixel coordinates and depths of `points` (N x 3, frame x) in a camera at `cam_from_x`."""
    p = points @ cam_from_x[:3, :3].T + cam_from_x[:3, 3]
    return (p / p[:, 2:3]) @ np.asarray(K).T[:, :2], p[:, 2]


def detect(frame):
    """Hole/grommet centres (N x 2 px), one per opening."""
    from robot_imitation_glue.ur5station.plugs import plug_sam3

    centres = []
    for prompt, threshold in PROMPTS.items():
        for mask, _ in plug_sam3.masks(frame, prompt=prompt, threshold=threshold):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            if len(contour) < 5:
                continue
            (u, v), (a, b), _ = cv2.fitEllipse(contour)
            if ELLIPSE_PX[0] <= max(a, b) <= ELLIPSE_PX[1]:
                centres.append((u, v))
    keep: list[np.ndarray] = []
    for p in np.asarray(centres, float).reshape(-1, 2):
        if all(np.linalg.norm(p - q) > DEDUP_PX for q in keep):
            keep.append(p)
    return np.asarray(keep, float).reshape(-1, 2)


def search(dets, holes, nominal, cam_pose, K, params=NORMAL):
    """Candidate base_from_sheet poses [(4x4, score)], best first: a coarse grid over base x, y and yaw about the
    nominal sheet origin's vertical, then a 5x finer grid around each of the params.top_k best distinct cells."""
    import torch

    dev, f64 = ("cuda" if torch.cuda.is_available() else "cpu"), torch.float64
    H = torch.tensor(np.c_[holes, np.ones(len(holes))], dtype=f64, device=dev)
    D = torch.tensor(dets, dtype=f64, device=dev)
    Kt = torch.tensor(np.asarray(K), dtype=f64, device=dev)
    B2C = torch.tensor(np.linalg.inv(cam_pose), dtype=f64, device=dev)
    N0 = torch.tensor(nominal, dtype=f64, device=dev)
    pivot = N0[:3, 3]

    def placements(X, Y, A):
        T = torch.eye(4, dtype=f64, device=dev).repeat(len(X), 1, 1)
        c, s = torch.cos(A), torch.sin(A)
        T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c, -s, s, c
        T[:, :3, 3] = pivot - T[:, :3, :3] @ pivot + torch.stack([X, Y, torch.zeros_like(X)], 1)
        return T

    def scores(xs, ys, yaws, gate):
        X, Y, A = (g.reshape(-1) for g in torch.meshgrid(xs, ys, yaws, indexing="ij"))
        T = placements(X, Y, A)
        out = torch.zeros(len(X), dtype=f64, device=dev)
        for k in range(0, len(X), 4096):
            P = (B2C @ T[k : k + 4096] @ N0 @ H.T).transpose(1, 2)[:, :, :3]  # holes in the camera
            uv = (P / P[:, :, 2:3]) @ Kt.T[:, :2]
            d = torch.cdist(D.expand(len(uv), -1, -1), uv)  # (cells, dets, holes)
            d = torch.where((P[:, :, 2] > 0.1).unsqueeze(1), d, torch.full_like(d, 1e9))
            out[k : k + 4096] = torch.clamp(1 - d.min(2).values / gate, min=0).sum(1)
        return X, Y, A, T, out

    def grid(half, step):
        return torch.arange(-half, half + step / 2, step, dtype=f64, device=dev)

    yaw_step = np.radians(params.yaw_step_deg)
    X, Y, A, _, coarse = scores(grid(params.xy_m, params.xy_step_m), grid(params.xy_m, params.xy_step_m),
                                grid(np.radians(params.yaw_deg), yaw_step), params.coarse_gate_px)  # fmt: skip
    picks: list[int] = []
    for i in torch.argsort(coarse, descending=True)[:20000].tolist():
        if all(abs(float(X[i] - X[j])) > 2 * params.xy_step_m or abs(float(Y[i] - Y[j])) > 2 * params.xy_step_m
               or abs(float(A[i] - A[j])) > 2 * yaw_step for j in picks):  # fmt: skip
            picks.append(i)
        if len(picks) >= params.top_k:
            break
    fine_xy, fine_yaw = grid(params.xy_step_m, params.xy_step_m / 5), grid(yaw_step, yaw_step / 5)
    out = []
    for i in picks:
        _, _, _, T, s = scores(fine_xy + X[i], fine_xy + Y[i], fine_yaw + A[i], GATE_PX)
        j = int(torch.argmax(s))
        out.append(((T[j] @ N0).cpu().numpy(), float(s[j])))
    return sorted(out, key=lambda c: -c[1])


def refine(dets, holes, base_sheet, cam_pose, K):
    """PnP from `base_sheet` on mutual nearest detection/hole pairs, gates REFINE_GATES_PX. Returns (pose, pairs,
    rms px); pose None if a pass had fewer than MIN_PAIRS pairs."""
    K = np.asarray(K, float)
    cam = np.linalg.inv(cam_pose) @ base_sheet
    rvec, tvec = cv2.Rodrigues(cam[:3, :3])[0], cam[:3, 3].reshape(3, 1).copy()
    obj = img = None
    for gate in REFINE_GATES_PX:
        cam = np.eye(4)
        cam[:3, :3], cam[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
        uv, z = project(cam, holes, K)
        d = np.linalg.norm(dets[:, None] - uv[None], axis=2)
        d[:, z <= 0.1] = 1e9
        nearest = d.argmin(1)
        pairs = [(i, int(j)) for i, j in enumerate(nearest) if d[i, j] < gate and int(d[:, j].argmin()) == i]
        if len(pairs) < MIN_PAIRS:
            return None, len(pairs), None
        obj, img = holes[[j for _, j in pairs]], dets[[i for i, _ in pairs]]
        _, rvec, tvec = cv2.solvePnP(obj, img, K, np.zeros(5), rvec, tvec, useExtrinsicGuess=True,
                                     flags=cv2.SOLVEPNP_ITERATIVE)  # fmt: skip
    cam = np.eye(4)
    cam[:3, :3], cam[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    uv, _ = project(cam, obj, K)
    return cam_pose @ cam, len(pairs), float(np.sqrt(np.mean(np.sum((uv - img) ** 2, 1))))


def better(a, b):
    """(pose, inliers, rms): more inliers, then lower rms."""
    if a[0] is None:
        return False
    return b[0] is None or a[1] > b[1] or (a[1] == b[1] and a[2] < b[2])


@dataclass
class SheetPose:
    pose: np.ndarray | None  # base_from_sheet (= the big tag's pose), None if not trusted
    inliers: int
    rms_px: float | None
    detections: int
    wide: bool  # the normal search failed, the wide one found it
    seconds: float
    reason: str = ""  # why it is not trusted
    dets: np.ndarray | None = None  # the detections (px), for the overlay

    @property
    def ok(self):
        return self.pose is not None


def trusted(pose, inliers, rms):
    return pose is not None and inliers >= MIN_INLIERS and rms is not None and rms <= MAX_RMS_PX


def locate(frame, cam_pose, K, sheet=None, wide=True):
    """The sheet's pose from one frame: the normal search, then (wide=True) the wide one if that is not trusted."""
    sheet = sheet or load_map()
    t0 = time.time()
    dets = detect(frame)
    holes = sheet["holes"]
    best = (None, 0, None)
    tries = [(NORMAL, False)] + ([(WIDE, True)] if wide else [])
    for params, is_wide in tries:
        if len(dets) < MIN_INLIERS:
            break
        for candidate, _ in search(dets, holes, sheet["nominal"], cam_pose, K, params):
            result = refine(dets, holes, candidate, cam_pose, K)
            if better(result, best):
                best = result
        if trusted(*best):
            return SheetPose(best[0], best[1], best[2], len(dets), is_wide, time.time() - t0, dets=dets)
    if wide and best[0] is not None and best[1] >= CHECK_MIN_INLIERS and best[2] <= MAX_RMS_PX:
        # wide=True: locate_by_map checks it from close by before anything relies on it
        return SheetPose(best[0], best[1], best[2], len(dets), True, time.time() - t0, "few holes: check", dets)
    reason = f"{len(dets)} detections, best {best[1]} inliers" + (f", rms {best[2]:.1f} px" if best[2] else "")
    return SheetPose(None, best[1], best[2], len(dets), wide, time.time() - t0, reason, dets)


def turn_deg(pose, nominal):
    """Yaw of the sheet about the base vertical relative to the nominal placement (0..180)."""
    rel = pose[:3, :3] @ nominal[:3, :3].T
    return abs(float(np.degrees(np.arctan2(rel[1, 0], rel[0, 0]))))


def hole_pose(base_sheet, hole, sheet=None):
    """A registered hole's base pose with the sheet at `base_sheet`: its orientation from the registry (pose_in_sheet,
    tag frame), its centre from the map: the close-up-check correction near the usual orientation, else the map hole.
    Returns (pose, corrected)."""
    from robot_imitation_glue.ur5station.plugs import sheet_holes

    sheet = sheet or load_map()
    pose = sheet_holes.hole_pose_from_sheet(base_sheet, hole)
    index = hole["index"]
    corrected = index in sheet["corrections"] and turn_deg(base_sheet, sheet["nominal"]) <= CORRECT_MAX_TURN_DEG
    if corrected:
        xyz = sheet["corrections"][index]
    elif index in sheet["registry_to_map"]:
        xyz = sheet["holes"][sheet["registry_to_map"][index]]
    else:
        return pose, False  # no map hole: the registry position (in the tag frame)
    pose[:3, 3] = (base_sheet @ np.append(xyz, 1.0))[:3]
    return pose, corrected


def overlay(frame, dets, base_sheet, cam_pose, K, sheet=None):
    """Map holes (red circles) where the pose puts them, detections (green crosses)."""
    sheet = sheet or load_map()
    vis = frame.copy()
    if base_sheet is not None:
        uv, z = project(np.linalg.inv(cam_pose) @ base_sheet, sheet["holes"], K)
        for (x, y), depth in zip(uv, z):
            if depth > 0 and 0 <= x < vis.shape[1] and 0 <= y < vis.shape[0]:
                cv2.circle(vis, (int(x), int(y)), 9, (0, 0, 255), 2)
    for x, y in dets:
        cv2.drawMarker(vis, (int(x), int(y)), (0, 255, 0), cv2.MARKER_CROSS, 10, 2)
    return vis


VERIFY_HEIGHT_M, VERIFY_GATE_PX, VERIFY_MIN_MATCHED = 0.40, 15.0, 4


def verify_view(image, cam_pose, K, base_sheet, sheet=None, dets=None):
    """A closer look (camera VERIFY_HEIGHT_M above a hole): first the pose refined on these holes (CLOSE search around
    `base_sheet`, then PnP), then the SAM 3 holes must lie on the projected map holes, at least VERIFY_MIN_MATCHED
    and half of the smaller set. Returns (ok, text, overlay image, pose: the refined one if it is better)."""
    sheet = sheet or load_map()
    dets = detect(image) if dets is None else np.asarray(dets, float)
    pose, note = base_sheet, ""
    if len(dets) >= MIN_PAIRS:
        best = (None, 0, None)
        for candidate, _ in search(dets, sheet["holes"], base_sheet, cam_pose, K, CLOSE):
            result = refine(dets, sheet["holes"], candidate, cam_pose, K)
            if better(result, best):
                best = result
        if best[0] is not None and best[2] <= MAX_RMS_PX:
            shift = np.linalg.norm((best[0] - base_sheet)[:3, 3])
            pose, note = best[0], f"; pose refined by {shift * 1000:.0f} mm"
    uv, z = project(np.linalg.inv(cam_pose) @ pose, sheet["holes"], K)
    uv = uv[(z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < image.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < image.shape[0])]
    vis = image.copy()
    for x, y in uv:
        cv2.circle(vis, (int(x), int(y)), 12, (0, 0, 255), 2)
    for x, y in dets:
        cv2.drawMarker(vis, (int(x), int(y)), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    if len(dets) == 0 or len(uv) == 0:
        return False, f"{len(dets)} detections, {len(uv)} map holes in view", vis, base_sheet
    matched = int((np.linalg.norm(dets[:, None] - uv[None], axis=2).min(1) < VERIFY_GATE_PX).sum())
    ok = matched >= VERIFY_MIN_MATCHED and matched >= 0.5 * min(len(dets), len(uv))
    return ok, f"{matched} of {len(dets)} detections on a map hole ({len(uv)} map holes in view){note}", vis, pose


def main():
    """Check at home, no motion: the pose from one frame, and where holes 1-5 would be."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot-ip", default=None)
    parser.add_argument("--out", default="outputs/plugs/sheet_map_check")
    args = parser.parse_args()

    from airo_dataset_tools.data_parsers.pose import Pose
    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    from robot_imitation_glue.ur5station.plugs import pick_lube_hover, plug_tool_insert, register_holes, sheet_holes

    with open(register_holes.CAMERA_POSE_PATH) as f:
        tcp_to_camera = Pose.model_validate_json(f.read()).as_homogeneous_matrix()
    ur_left = URrtde(ip_address=args.robot_ip or pick_lube_hover.LEFT_ROBOT_IP)
    if np.abs(np.asarray(ur_left.get_joint_configuration()) - pick_lube_hover.LEFT_HOME_JOINTS).max() > 0.05:
        raise SystemExit("not at home (LEFT_HOME_JOINTS): the check needs the home view")
    camera = register_holes.WristCamera()
    K = np.asarray(camera.intrinsics_matrix())
    out = Path(args.out) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    time.sleep(1.0)
    cam_pose = ur_left.get_tcp_pose() @ tcp_to_camera
    frame = camera.get_bgr()
    cv2.imwrite(str(out / "home.png"), frame)
    sheet = load_map()
    found = locate(frame, cam_pose, K, sheet)
    cv2.imwrite(str(out / "home_pose.png"), overlay(frame, found.dets, found.pose, cam_pose, K, sheet))
    print(f"[sheet map] {found.detections} detections, {found.inliers} inliers, rms {found.rms_px} px, "
          f"{found.seconds:.1f} s{' (wide search)' if found.wide else ''}: "
          f"{'ok' if found.ok else found.reason}")  # fmt: skip
    log = {"detections": found.detections, "inliers": found.inliers, "rms_px": found.rms_px, "wide": found.wide,
           "ok": found.ok, "reason": found.reason, "holes": {}}  # fmt: skip
    if found.ok:
        log["base_from_sheet"] = found.pose.tolist()
        print(f"[sheet map] turned {turn_deg(found.pose, sheet['nominal']):.0f} deg from the usual placement")
        registry = sheet_holes.load_registry(pick_lube_hover.REGISTRY_PATH)
        for hole in registry["holes"]:
            if hole["index"] not in plug_tool_insert.Q_HOLES:
                continue
            pose, corrected = hole_pose(found.pose, hole, sheet)
            ref, q_ref = plug_tool_insert.reference_for(pose[:3, 3], hole["index"], tcp_to_camera)
            view = plug_tool_insert.look_down_pose(
                cam_pose, tcp_to_camera, pose[:3, 3], plug_tool_insert.HOLE_VIEW_HEIGHT_M
            )
            reach = plug_tool_insert.ik_near(view, q_ref)
            log["holes"][hole["index"]] = {"xyz": pose[:3, 3].tolist(), "corrected": corrected, "reference": ref,
                                           "reachable": reach}  # fmt: skip
            print(f"[plan] hole {hole['index']}: {np.round(pose[:3, 3] * 1000).tolist()} mm "
                  f"({'corrected' if corrected else 'map'}), reference {ref}, "
                  f"{'reachable' if reach else 'NO IK near the reference'}")  # fmt: skip
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
