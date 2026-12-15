import pytest

demo_loop = pytest.importorskip("robot_imitation_glue.ur5station.plugs.demo_loop")


def test_held_from_gripper_width():
    assert demo_loop.held(0.0133, None) == "stick"
    assert demo_loop.held(0.025, None) == "plug"
    assert demo_loop.held(0.0225, None) == "plug"  # white
    assert demo_loop.held(0.029, {"tool_back": {}}) == "empty"  # released after the stick went back
    assert demo_loop.held(0.045, None) == "empty"
    assert demo_loop.held(0.002, None) == "empty"  # closed on nothing


def test_recipes_are_the_locked_ones():
    r = demo_loop.RECIPES
    assert r["big_round_black"] == ["--type", "big_round_black", "--hole", "4", "--seat-force", "60", "--fused-snap-only"]
    assert r["big_oval_black"] == ["--type", "big_oval_black", "--hole", "1", "--seat-force", "70", "--fused-snap-only",
                                   "--sides-mm", "2"]  # fmt: skip
    assert r["white"] == ["--type", "white", "--hole", "5", "--no-seat-cues"]  # straight to 65 N (2026-12-15)
    assert demo_loop.RUN_ARGS == ["--dashboard", "--demo"]


def test_recipes_parse_like_the_command_line():
    p = demo_loop.p
    args = p.parse_args([*demo_loop.RECIPES["big_oval_black"], *demo_loop.RUN_ARGS])
    assert (args.type, args.hole, args.seat_force, args.fused_snap_only, args.sides_mm) == ("big_oval_black", 1, 70.0,
                                                                                            True, 2.0)  # fmt: skip
    assert args.demo and args.dashboard and not args.wiggle and not args.align_push
    white = p.parse_args([*demo_loop.RECIPES["white"], *demo_loop.RUN_ARGS])
    assert white.seat_force == p.SEAT_FORCE_BY_TYPE.get("white", p.SEAT_FORCE_N)


def test_setup_process_runs_once(monkeypatch):
    p = demo_loop.p
    monkeypatch.setattr(p, "_process_ready", [])
    monkeypatch.setattr(p.register_holes, "capture", lambda *a: (None, "no tag"))
    from robot_imitation_glue.ur5station.plugs import hover_hole

    monkeypatch.setattr(hover_hole, "localize_sheet", hover_hole.localize_sheet)
    args = p.parse_args(["--type", "white", "--hole", "5", "--no-rerun"])
    p.setup_process(args)
    wrapped = p.register_holes.capture
    p.setup_process(args)
    assert p.register_holes.capture is wrapped  # not wrapped twice


def test_gripper_log_listener_leaves_with_its_run():
    import threading
    import time

    p = demo_loop.p

    class Gripper:
        def _communicate(self, _):
            return "OBJ 3"

        def get_current_width(self):
            return 0.04

    before = len(p.dashboard.phase_listeners)
    stop = threading.Event()
    _, phases = p.log_gripper(Gripper(), stop)
    p.dashboard.phase("grasp", "test")
    stop.set()
    time.sleep(0.3)
    assert phases and len(p.dashboard.phase_listeners) == before


class FakeCamera:
    depth, name, fps = False, "fake camera", 30

    def get_bgr(self):
        import time

        import numpy as np

        time.sleep(1 / 30)
        return np.zeros((48, 64, 3), np.uint8)


def test_recorded_camera_records_one_video_per_run(tmp_path):
    import shutil
    import time

    if shutil.which("ffmpeg") is None:
        pytest.skip("no ffmpeg")
    camera = demo_loop.register_holes.RecordedCamera(FakeCamera())
    try:
        for name in ("a", "b"):
            camera.record(tmp_path / name / "wrist.mkv")
            time.sleep(0.4)
            camera.get_bgr()
            camera.stop_recording()
        assert camera.alive()
    finally:
        camera.close()
    for name in ("a", "b"):
        assert (tmp_path / name / "wrist.mkv").stat().st_size > 0
        assert len((tmp_path / name / "wrist.mkv.times.txt").read_text().split()) >= 5


def test_output_writes_the_run_log_and_feeds_the_watchdog(tmp_path):
    import io
    import threading

    out = demo_loop.Output(io.StringIO())
    out.start_run(tmp_path / "run.log")
    out.write("[phase] grasp\n")
    out.last = 0.0
    services = threading.Thread(target=out.write, args=("[services] restart\n",), name="services")
    services.start()
    services.join()
    assert out.last == 0.0  # the services thread does not count as the run's progress
    assert out.end_run() == "[phase] grasp"
    out.write("after\n")
    assert (tmp_path / "run.log").read_text() == "[phase] grasp\n[services] restart\n"


@pytest.mark.parametrize(
    "outcome, ok, reason",
    [
        ("seated", True, None),
        ("relook", False, "no usable plug: " + demo_loop.RELOOK),
        ("crash", False, "ValueError: boom"),
        ("early", False, "the run ended early"),
    ],
)
def test_run_recipe_outcomes(monkeypatch, tmp_path, outcome, ok, reason):
    def fake_run(args, ur, gripper, camera, reader, log):
        log["drop"] = {}
        if outcome == "seated":
            log.update(push={}, tool_back={})
        elif outcome == "relook":
            raise SystemExit("no usable plug: " + demo_loop.RELOOK)
        elif outcome == "crash":
            raise ValueError("boom")

    class Station:
        ur = gripper = None

        def wrist(self):
            return object()

    monkeypatch.setattr(demo_loop.p, "run", fake_run)
    monkeypatch.setattr(demo_loop.gripper_module, "prepare", lambda gripper: gripper)
    monkeypatch.setattr(demo_loop, "LOG_DIR", tmp_path)
    got_ok, got_reason, log = demo_loop.run_recipe(Station(), None, "white", 1)
    assert (got_ok, got_reason) == (ok, reason)
    assert "drop" in log and not demo_loop.IN_RUN.is_set()


def test_slow_moves_only_for_the_last_2_cm(monkeypatch):
    """Raman 2026-12-15: drop, stick grasp and stick return fast (guarded) down to 2 cm above, then the slow speed."""
    import numpy as np

    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as p

    calls = []

    def guarded(ur, target, speed, max_n, **kwargs):
        calls.append((round(float(target[2, 3]), 4), speed, max_n))
        return None, 1.0

    class Ur:
        pose = np.eye(4)

        def get_tcp_pose(self):
            return self.pose.copy()

        def move_linear_to_tcp_pose(self, pose, linear_speed):
            calls.append(("free", linear_speed))
            return type("W", (), {"wait": lambda self: None})()

    monkeypatch.setattr(p, "guarded_linear", guarded)
    def tool_pose(ur, z, xy, deg):
        pose = np.eye(4)
        pose[2, 3] = z
        return pose

    monkeypatch.setattr(p, "tool_pose", tool_pose)
    monkeypatch.setattr(p, "approach", lambda *a, **k: None)
    monkeypatch.setattr(p, "gripper_to", lambda *a, **k: None)
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    monkeypatch.setattr(p.dashboard, "phase", lambda *a, **k: None)
    p.holding = "stick"
    p.return_tool(Ur(), None, 0.0484, (0.0, 0.0), 0.0, {})
    zs = [c for c in calls if c[0] != "free"]
    assert zs[0] == (round(0.0484 + p.SLOW_LAST_M, 4), p.FAST_GUARD_SPEED, p.TOOL_BACK_JAM_N)  # fast to 2 cm above
    assert all(c[1] == p.TOOL_BACK_SPEED for c in zs[1:])  # then slow
    assert p.holding is None and calls[-1] == ("free", p.EMPTY_LINEAR_SPEED)  # empty: the way up is fast
    p.holding = "plug"
    assert p.transit_speed() == p.TRANSIT_JOINT_SPEED and p.free_speed() == p.LINEAR_SPEED  # with a plug: unchanged


def test_gentle_transits_while_a_white_plug_is_in_hand():
    """Raman 2026-12-15: slower, softer joint moves with a white plug; everything back after the drop."""
    from robot_imitation_glue.ur5station.plugs import pick_lube_hover
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as p

    class Ur:
        default_leading_axis_joint_acceleration = 1.2

    ur, speed = Ur(), pick_lube_hover.TRANSIT_JOINT_SPEED
    p.holding = "plug"
    p.gentle_transits(ur, True)
    p.gentle_transits(ur, True)  # twice: still restores the real values
    assert ur.default_leading_axis_joint_acceleration == p.WHITE_TRANSIT_ACC
    assert pick_lube_hover.TRANSIT_JOINT_SPEED == p.WHITE_TRANSIT_SPEED == p.transit_speed()
    p.gentle_transits(ur, False)
    assert ur.default_leading_axis_joint_acceleration == 1.2 and pick_lube_hover.TRANSIT_JOINT_SPEED == speed
    assert p.transit_speed() == p.TRANSIT_JOINT_SPEED


def test_drop_only_parses():
    from robot_imitation_glue.ur5station.plugs import plug_tool_insert as p

    assert p.parse_args([*demo_loop.RECIPES["white"], *demo_loop.RUN_ARGS, "--drop-only"]).drop_only
    assert not p.parse_args([*demo_loop.RECIPES["white"], *demo_loop.RUN_ARGS]).drop_only
