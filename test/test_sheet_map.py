"""The tag-free sheet pose (sheet_map) on synthetic detections, the hole reference by position and the seat cue window."""

import numpy as np
import pytest

from robot_imitation_glue.ur5station.plugs import sheet_map

torch = pytest.importorskip("torch")

K = np.array([[931.0, 0.0, 640.0], [0.0, 931.0, 360.0], [0.0, 0.0, 1.0]])
SHEET = sheet_map.load_map()


def _yaw(deg, about):
    T = np.eye(4)
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = about - T[:3, :3] @ about
    return T


def _camera_over(point, height=0.66):
    cam = np.eye(4)
    cam[:3, :3] = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]  # looking straight down
    cam[:3, 3] = point + [0.0, 0.0, height]
    return cam


def _detections(base_sheet, cam, rng, noise_px=0.7, outliers=5):
    uv, z = sheet_map.project(np.linalg.inv(cam) @ base_sheet, SHEET["holes"], K)
    inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 1280) & (uv[:, 1] >= 0) & (uv[:, 1] < 720)
    dets = uv[inside] + rng.normal(0, noise_px, (inside.sum(), 2))
    return np.vstack([dets, rng.uniform([0, 0], [1280, 720], (outliers, 2))])


def _error_mm(a, b):
    return float(
        np.max(
            np.linalg.norm(
                (
                    a @ np.c_[SHEET["holes"], np.ones(len(SHEET["holes"]))].T
                    - b @ np.c_[SHEET["holes"], np.ones(len(SHEET["holes"]))].T
                )[:3],
                axis=0,
            )
        )
        * 1000
    )


def _locate(base_sheet, cam, params):
    rng = np.random.default_rng(0)
    dets = _detections(base_sheet, cam, rng)
    best = (None, 0, None)
    for candidate, _ in sheet_map.search(dets, SHEET["holes"], SHEET["nominal"], cam, K, params):
        pose, n, rms = sheet_map.refine(dets, SHEET["holes"], candidate, cam, K)
        if pose is not None and n > best[1]:
            best = (pose, n, rms)
    return best


def test_normal_search_finds_a_moved_panel():
    nominal = SHEET["nominal"]
    truth = _yaw(8.0, nominal[:3, 3]) @ nominal
    truth[:2, 3] += [0.07, -0.05]
    pose, inliers, rms = _locate(truth, _camera_over(nominal[:3, 3]), sheet_map.NORMAL)
    assert sheet_map.trusted(pose, inliers, rms)
    assert _error_mm(pose, truth) < 3.0


def test_wide_search_finds_a_panel_turned_end_for_end():
    nominal = SHEET["nominal"]
    truth = _yaw(175.0, nominal[:3, 3]) @ nominal
    truth[:2, 3] += [-0.12, 0.10]
    pose, inliers, rms = _locate(truth, _camera_over(truth[:3, 3]), sheet_map.WIDE)
    assert sheet_map.trusted(pose, inliers, rms)
    assert _error_mm(pose, truth) < 3.0


def test_corrections_only_near_the_usual_orientation():
    nominal = SHEET["nominal"]
    hole = {"index": 4, "pose_in_sheet": np.eye(4).tolist()}
    pose, corrected = sheet_map.hole_pose(nominal, hole, SHEET)
    assert corrected
    assert np.allclose(pose[:3, 3], (nominal @ np.append(SHEET["corrections"][4], 1))[:3])
    turned = _yaw(175.0, nominal[:3, 3]) @ nominal
    pose, corrected = sheet_map.hole_pose(turned, hole, SHEET)
    assert not corrected
    assert np.allclose(pose[:3, 3], (turned @ np.append(SHEET["holes"][SHEET["registry_to_map"][4]], 1))[:3])
    assert sheet_map.turn_deg(turned, nominal) == pytest.approx(175.0)


def test_too_few_detections_is_not_trusted():
    assert not sheet_map.trusted(np.eye(4), sheet_map.MIN_INLIERS - 1, 1.0)
    assert not sheet_map.trusted(np.eye(4), 20, sheet_map.MAX_RMS_PX + 0.1)
    assert not sheet_map.trusted(None, 20, 1.0)


def test_reference_by_position():
    ur5e = pytest.importorskip("ur_analytic_ik").ur5e
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    tcp_to_camera = np.eye(4)
    tcp_to_camera[:3, 3] = [0.0, 0.05, 0.05]

    def camera_xy(q):
        return (np.asarray(ur5e.forward_kinematics(*[float(v) for v in q])) @ tcp_to_camera)[:2, 3]

    for k, q in pti.Q_HOLES.items():  # at its own camera: its own reference
        assert pti.reference_for(np.append(camera_xy(q), 0.0), k, tcp_to_camera)[0] == k
    far, near = 1, 4  # hole 1 asked where hole 4's reference looks: hole 4's reference
    assert np.linalg.norm(camera_xy(pti.Q_HOLES[far]) - camera_xy(pti.Q_HOLES[near])) > pti.REF_OWN_MAX_M
    assert pti.reference_for(np.append(camera_xy(pti.Q_HOLES[near]), 0.0), far, tcp_to_camera)[0] == near


class _Recorder:
    rms = 0.0

    def __init__(self):
        self.rms_history, self.rms_times = [100.0] * 30, [0.0] * 30


def test_drop_cue_window_is_bounded_and_fires_on_the_drop():
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    cues = pti.SeatCues(_Recorder(), fused_only=True)
    t, why = 0.0, None
    for i in range(3000):  # 30 s rising to 40 N at 100 Hz: no cue, the window keeps only the last 0.5 s
        t = i * 0.01
        why = cues(t, min(40.0, i * 0.02), i * 1e-5)
        assert why is None
    assert len(cues.forces) <= int(pti.FUSED_PEAK_WINDOW_S / 0.01) + 2
    why = cues(t + 0.01, 40.0 - pti.DROP_ONLY_N - 0.5, 0.03)
    assert why is not None and why.startswith("drop")


def test_round_fused_snap_waits_for_40_n():
    """Raman 2026-12-15: the round's mic snap only above 40 N; other plugs keep the 30 N gate."""
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    def snap_at(peak, **kw):
        rec = _Recorder()
        cues = pti.SeatCues(rec, fused_only=True, **kw)
        cues(0.0, 0.0, 0.0)  # the mic baseline (100) before contact
        for i in range(1, 50):
            cues(i * 0.01, peak * i / 49, i * 1e-4)
        rec.rms_history.append(1000.0)
        rec.rms_times.append(0.5)
        return cues(0.5, peak - 2.5, 0.006)

    assert (snap_at(34.0) or "").startswith("snap")  # the 30 N default
    round_min = pti.FUSED_MIN_N_BY_TYPE["big_round_black"]
    assert round_min == 40.0
    assert snap_at(34.0, fused_min_n=round_min) is None
    assert (snap_at(44.0, fused_min_n=round_min) or "").startswith("snap")
    assert "big_oval_black" not in pti.FUSED_MIN_N_BY_TYPE  # the oval recipe stays


class _Arm:
    def __init__(self):
        self.moves = []

    def get_tcp_pose(self):
        return np.eye(4)

    def move_to_tcp_pose(self, pose, joint_speed=None):
        self.moves.append(pose)
        return self

    def wait(self):
        return True


def _hover_run(monkeypatch, results, pick=lambda *a, **k: True):
    import argparse

    from robot_imitation_glue.ur5station.plugs import dashboard, grasp_plug, hover_hole, pick_lube_hover

    phases = []
    monkeypatch.setattr(dashboard, "phase", lambda name, detail="": phases.append((name, detail)))
    monkeypatch.setattr(grasp_plug, "pick", pick)
    monkeypatch.setattr(hover_hole, "plan_hover", lambda *a, **k: np.eye(4))
    monkeypatch.setattr(pick_lube_hover, "ASK_LOOK_S", 0.0)
    calls = iter(results)
    monkeypatch.setattr(pick_lube_hover, "locate_by_map", lambda *a, **k: next(calls))
    args = argparse.Namespace(type="big_round_black", height=0.1, lubricate=False, sheet_pose="map", number=None,
                              lift_black=0.0, lift_white=0.0)  # fmt: skip
    setup = {"hole": {"index": 4}, "tcp_to_camera": np.eye(4), "plate_view_joints": np.zeros(6)}
    arm, log = _Arm(), {}
    ok = pick_lube_hover.run_to_hover(arm, None, None, setup, args, log, confirm_phases=False, out_dir="/tmp/x")
    return ok, phases, arm, log


def test_panel_not_found_asks_on_the_dashboard_and_looks_again(monkeypatch):
    moved = np.eye(4)
    moved[0, 3] = 0.05  # the operator's hand still on the panel: this look differs from the next two
    ok, phases, arm, log = _hover_run(monkeypatch, [(None, "panel not found"), (None, "panel not found"),
                                                     (moved, ""), (np.eye(4), ""), (np.eye(4), "")])  # fmt: skip
    assert ok and len(arm.moves) == 1
    assert [n for n, _ in phases].count("attention") == 1  # asked once, looked twice
    assert [d for _, d in phases].count("panel found: checking that it holds still") == 2
    assert "move the panel" in dict(phases)["attention"]
    assert len(log["sheet_asks"]) == 2


def test_panel_never_found_stops_with_the_plug_held(monkeypatch):
    from robot_imitation_glue.ur5station.plugs import pick_lube_hover

    ok, phases, arm, _ = _hover_run(monkeypatch, [(None, "panel not found")] * (pick_lube_hover.ASK_LOOKS + 1))
    assert not ok and not arm.moves
    assert phases[-1][0] == "stopped"


def test_ik_near_wraps_joint_angles():
    ur5e = pytest.importorskip("ur_analytic_ik").ur5e
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    q = np.array([-3.2, -1.19, -2.24, -1.28, 1.76, -1.58])  # base past -pi, as Q_HOLDER
    target = np.asarray(ur5e.forward_kinematics(*q), float)
    assert pti.ik_near(target, q)
    far = q.copy()
    far[1] += 1.5
    assert not pti.ik_near(target, far)


def test_big_round_seat_drop_after_the_travel_only():
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    def push(seat_drop):
        cues = pti.SeatCues(_Recorder(), fused_only=True, seat_drop=seat_drop)
        for i in range(400):  # 1 mm/s... touch at 2 mm, 3 N/mm; a 2.5 N dip at 7 mm past the touch; 4 N at 10 mm
            t, depth = i * 0.03, 0.002 + i * 0.00003
            past = (depth - 0.002) * 1000
            f = 0.5 if past <= 0 else min(3.0 * past, 27.0)
            f -= 2.5 if 7.0 < past < 7.3 else 4.0 if past >= 10.0 else 0.0
            why = cues(t, f, depth)
            if why:
                return past, why
        return None, None

    past, why = push(pti.SEAT_DROP_BY_TYPE["big_round_black"])
    assert why and why.startswith("drop") and 10.0 <= past < 10.5
    assert push(None) == (None, None)  # other plug types: peak below 30 N, no cue


def test_crowded_tray_asks_on_the_dashboard_and_picks_again(monkeypatch):
    from robot_imitation_glue.ur5station.plugs import grasp_plug

    tries = iter(
        [
            grasp_plug.TrayProblem("the big oval black plug lies too close to another one", "Please spread"),
            grasp_plug.TrayProblem("no usable plug on the tray (looking for a big oval black plug)", "Please put one"),
            True,
        ]
    )

    def pick(*a, **k):
        got = next(tries)
        if isinstance(got, BaseException):  # TrayProblem is a SystemExit
            raise got
        return got

    settles = []

    def pick_settle(*a, **k):
        settles.append(k.get("settle"))
        return pick(*a, **k)

    ok, phases, arm, log = _hover_run(monkeypatch, [(np.eye(4), "")], pick=pick_settle)
    assert ok and len(arm.moves) == 1 and len(log["tray_asks"]) == 2
    assert settles[0] == 0.0 and settles[-1] is not None  # after an ask the pick waits for a still tray
    asks = [d for n, d in phases if n == "attention"]
    assert asks[0].startswith("The big oval black plug lies too close") and "Please spread" in asks[0]
    assert "rerun" not in " ".join(asks) and asks[1].startswith("No usable plug on the tray")
    assert str(grasp_plug.TrayProblem("no usable plug on the tray (x)", "")).startswith("no usable plug")  # pick_all


def test_tray_never_fixed_stops_with_the_reason(monkeypatch):
    from robot_imitation_glue.ur5station.plugs import grasp_plug, pick_lube_hover

    def pick(*a, **k):
        raise grasp_plug.TrayProblem("no plug can be grasped", "Please spread the plugs out a bit")

    with pytest.raises(SystemExit, match=f"looked {pick_lube_hover.ASK_LOOKS} times"):
        _hover_run(monkeypatch, [], pick=pick)


def test_closer_look_refines_a_pose_13mm_off():
    """Run 45 (panel turned 177 deg): the home pose was ~13 mm off, every hole ~30 px from its detection at 0.40 m."""
    pytest.importorskip("torch")
    from robot_imitation_glue.ur5station.plugs import sheet_map

    sheet = sheet_map.load_map()
    true = sheet["nominal"].copy()
    hole = (true @ np.append(sheet["holes"][sheet["registry_to_map"][1]], 1.0))[:3]
    cam = np.eye(4)
    cam[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking straight down
    cam[:3, 3] = hole + [0.0, 0.0, sheet_map.VERIFY_HEIGHT_M]
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    uv, z = sheet_map.project(np.linalg.inv(cam) @ true, sheet["holes"], K)
    dets = uv[(z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < 1280) & (uv[:, 1] >= 0) & (uv[:, 1] < 720)]
    off = true.copy()
    off[:3, 3] += [0.0, 0.013, 0.0]
    image = np.zeros((720, 1280, 3), np.uint8)
    ok, text, _, pose = sheet_map.verify_view(image, cam, K, off, sheet, dets=dets)
    assert ok and "refined" in text, text
    got = (pose @ np.append(sheet["holes"][sheet["registry_to_map"][1]], 1.0))[:3]
    assert np.linalg.norm(got - hole) < 0.001  # hole 1 where it really is
    assert not sheet_map.verify_view(image, cam, K, off, sheet, dets=dets[:3])[0]  # too few holes: no match


def test_pop_ratio_after_the_drop():
    from types import SimpleNamespace

    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    times = list(np.arange(0.0, 12.0, 0.02))
    quiet = [100.0] * len(times)
    trace = [[2.0, 3.0], [10.0, 52.0]]  # the push from 2 s, the drop stop at 10 s
    rec = SimpleNamespace(rms_times=times, rms_history=quiet)
    assert pti.pop_ratio(rec, trace) == 1.0  # silent
    popped = [1460.0 if 10.3 <= t < 10.35 else 100.0 for t in times]
    assert pti.pop_ratio(SimpleNamespace(rms_times=times, rms_history=popped), trace) > 14  # 0.3 s after the stop
    late = [1460.0 if 11.0 <= t < 11.05 else 100.0 for t in times]
    assert pti.pop_ratio(SimpleNamespace(rms_times=times, rms_history=late), trace) == 1.0  # too late: not this push
    assert pti.pop_ratio(SimpleNamespace(rms_times=[], rms_history=[]), trace) is None


def test_few_holes_go_to_the_closer_look(monkeypatch):
    from robot_imitation_glue.ur5station.plugs import sheet_map

    sheet = sheet_map.load_map()
    monkeypatch.setattr(sheet_map, "detect", lambda frame: np.zeros((30, 2)))
    monkeypatch.setattr(sheet_map, "search", lambda *a, **k: [(sheet["nominal"], 1.0)])
    for inliers, ok, wide in [(8, True, True), (6, False, True), (12, True, False)]:
        monkeypatch.setattr(sheet_map, "refine", lambda *a, n=inliers: (sheet["nominal"], n, 2.2))
        found = sheet_map.locate(None, np.eye(4), np.eye(3), sheet)
        assert (found.pose is not None, found.wide) == (ok, wide), inliers


def test_flapping_panel_search_still_goes_on(monkeypatch):
    """Run 47: found / not found in turn; the two good looks agree, so it goes on."""
    found = (np.eye(4), "")
    miss = (None, "panel not found")
    ok, phases, arm, log = _hover_run(monkeypatch, [miss, found, miss, found])
    assert ok and len(arm.moves) == 1


def test_oval_hole_split_by_a_cable():
    """Run 48: a cable across hole 1 split it in two masks; one half must not pass, the merged pair must."""
    import cv2

    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    mm_per_px = 0.25
    big = np.zeros((400, 400), np.uint8)
    cv2.ellipse(big, (200, 200), (int(24.3 / 2 / mm_per_px), int(20.4 / 2 / mm_per_px)), 30, 0, 360, (255,), -1)
    cable = big.copy()
    cv2.line(cable, (150, 120), (230, 290), (0,), 8)  # a dark line across the opening
    n, labels = cv2.connectedComponents(cable)
    halves = [cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
              for k in range(1, n)]  # fmt: skip
    expected = pti.OVAL_HOLE_MM["big_oval_black"]
    predicted = np.array([205.0, 198.0])
    assert len(halves) == 2
    assert not pti.oval_fits(halves, predicted, mm_per_px, expected)  # neither half is the hole
    centre, (minor, major), _ = pti.pick_oval(halves, predicted, mm_per_px, expected)
    assert np.hypot(*(centre - [200, 200])) < 3 and abs(minor - 20.4) < 1.5 and abs(major - 24.3) < 1.5
    whole = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    assert pti.pick_oval(whole, predicted, mm_per_px, expected) is not None  # the usual, unsplit hole


def test_oval_ignores_a_mic_snap():
    """Run 50: a 2.6 N wobble at 43 N with a background sound; without the mic snap only a 6 N drop stops."""
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    rec = _Recorder()
    rec.rms_history, rec.rms_times = [100.0] * 30, [0.0] * 30
    cues = pti.SeatCues(rec, fused_only=True, mic_snap=False)
    cues.quiet()
    rec.rms_history.append(460.0)
    rec.rms_times.append(1.0)
    assert cues(0.9, 43.0, 0.01) is None and cues(1.0, 40.4, 0.011) is None
    assert cues(1.1, 37.0, 0.012).startswith("drop")


def test_gripper_log(tmp_path):
    import threading
    import time

    from robot_imitation_glue.ur5station.plugs import dashboard
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    class Fake:
        def _communicate(self, cmd):
            return "OBJ 2"

        def get_current_width(self):
            return 0.0277

    stop = threading.Event()
    samples, phases = pti.log_gripper(Fake(), stop)
    dashboard.phase("hover", "move above hole 1")
    time.sleep(0.25)
    stop.set()
    dashboard.phase_listeners.clear()
    pti.save_gripper_log(tmp_path / "g.npz", samples, phases)
    data = np.load(tmp_path / "g.npz")
    assert len(data["t"]) >= 2 and data["width_m"][0] == 0.0277 and data["obj"][0] == 2
    assert data["phase"][0] == "hover: move above hole 1"


def test_plug_lost_is_one_class():
    from robot_imitation_glue.ur5station.plugs import grasp_plug
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as pti

    assert pti.PlugLost is grasp_plug.PlugLost


def test_white_between_fingers():
    from robot_imitation_glue.ur5station.plugs import grasp_plug

    wood = np.zeros((720, 1280, 3), np.uint8)
    wood[:] = (40, 80, 140)  # BGR brown
    assert not grasp_plug.white_between_fingers(wood)
    held = wood.copy()
    held[560:700, 570:680] = (215, 220, 225)
    assert grasp_plug.white_between_fingers(held)
