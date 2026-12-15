"""
The never-ending Volvo demo (started by demo.sh): look at the tray, run that plug type's locked recipe
(plug_tool_insert.run with --demo, in this process), stick back, again. One process holds the robot, gripper, wrist camera
and SAM 3 for the whole demo; a broken robot connection is reopened. Every cycle starts by making the arm safe (stick back
in its holder, a plug in hand back on the tray, home), which is a no-op when home and empty. A run that prints nothing for
WATCHDOG_S stops the arm and ends the process (demo.sh starts it again).

    python -m robot_imitation_glue.ur5station.plugs.demo_loop     (Ctrl-C: stop after this plug; twice: stop now)

A services thread keeps the fingertip publisher (restarted after a re-plug), the dashboard server, the kiosk and the
headless Rerun server up. Every wait names its reason on the dashboard ("attention").
"""

import glob
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

from robot_imitation_glue.ur5station.plugs import dashboard, grasp_plug, register_holes, status_bus, tcp
from robot_imitation_glue.ur5station.plugs import gripper as gripper_module
from robot_imitation_glue.ur5station.plugs import plug_tool_insert as p
from robot_imitation_glue.ur5station.plugs.finger_ipc import FingerReader

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
ROBOT_IP = grasp_plug.LEFT_ROBOT_IP
DASH_PORT = 8088
RERUN_PORT = 9876  # the headless server of ~/volvo_scratch/restart_headless.sh
LOG_DIR = REPO / "outputs" / "plugs" / "demo"

# the locked recipes (Raman 2026-12-12, tag recipes-locked-2026-12-12) and white run 30's; hole by type
RECIPES = {
    "big_round_black": ["--type", "big_round_black", "--hole", "4", "--seat-force", "60", "--fused-snap-only"],
    "big_oval_black": ["--type", "big_oval_black", "--hole", "1", "--seat-force", "70", "--fused-snap-only",
                       "--sides-mm", "2"],  # fmt: skip
    # white: straight to its 65 N (SEAT_FORCE_BY_TYPE), no cues: seated at 65-66 N, 8-10 mm past the touch (2026-12-10/11,
    # Raman: good); the mic/snap/plateau cues stopped it at 30-45 N on creaks (not seated, 2026-12-15)
    "white": ["--type", "white", "--hole", "5", "--no-seat-cues"],
}
RUN_ARGS = ["--dashboard", "--demo"]
WATCHDOG_S = 300.0  # a run that prints nothing for this long hangs: arm stopped, process restarted (waits print every 30 s)
FAILS_BEFORE_PAUSE, PAUSE_S = 3, 120.0
TRAY_LOOK_S = 10.0
RELOOK = "back to the demo for a new look"  # pick_lube_hover --demo: its type is no longer on the tray
MAX_RELOOKS = 3  # in a row; then it counts as a failed plug (the reason goes on the dashboard)
TRAY_PHOTOS = 3  # the type is the one seen (sure) in most of these; one photo called a big oval round (plug 3, 2026-12-12)

FINGER_GLOB = "/dev/serial/by-id/usb-Espressif*"  # stable across re-plugs (ttyACM0 may come back as ttyACM1)
FINGER_RESTART_S = 20.0  # a publisher without fresh frames this long after its start is restarted
KIOSK_MATCH = "firefox --kiosk --no-remote --profile"
KIOSK_PROFILE = Path.home() / "snap/firefox/common/volvo-kiosk"  # snap firefox only sees non-hidden dirs
KIOSK_PREFS = """user_pref("browser.aboutwelcome.enabled", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.sessionstore.resume_from_crash", false);
user_pref("datareporting.policy.dataSubmissionPolicyBypassNotification", true);
user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);
"""

# what the gripper holds, from its width (it sits at its target whether something is held or not)
STICK_WIDTH_M = (0.008, 0.0155)  # closed on the 16 mm handle (target 13 mm)
PLUG_WIDTH_M = (0.0155, 0.035)  # closed on a plug (targets 18.5-26 mm); 29 mm is also the release after the stick
LOW_TIPS_Z = 0.10  # fingertips below this: retract along the tool axis before any other move
HOLDER_NEAR_M = 0.06
PUT_DOWN_TIPS_Z = p.TABLE_Z + 0.035  # a plug put back on the tray drops ~2 cm

STOP, STOP_NOW, IN_RUN = threading.Event(), threading.Event(), threading.Event()
_said = {"phase": None}


def say(name, detail):
    """A dashboard phase, remembered so a restarted dashboard is told again."""
    if _said["phase"] != (name, detail):
        dashboard.phase(name, detail)
    _said["phase"] = (name, detail)


def pause(seconds):
    """Sleep, but wake on Ctrl-C."""
    STOP.wait(seconds)


def pgrep(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out if int(x) != os.getpid()]


def spawn(cmd, log_name, env=None):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / log_name, "ab") as log:
        return subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env=env)  # fmt: skip


def desktop_env():
    """The capybara desktop session (Wayland), also from ssh; None without a graphical login."""
    run = f"/run/user/{os.getuid()}"
    if not os.path.exists(f"{run}/wayland-0"):
        return None
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "XAUTHORITY")}
    env.update(WAYLAND_DISPLAY="wayland-0", XDG_RUNTIME_DIR=run, DBUS_SESSION_BUS_ADDRESS=f"unix:path={run}/bus")
    return env


class Services(threading.Thread):
    """Every second: fingertip publisher, dashboard server (+ the bridge, a heartbeat), kiosk, Rerun server."""

    def __init__(self):
        super().__init__(daemon=True, name="services")
        self.reader = FingerReader()
        self.started = {"finger": 0.0, "dash": 0.0, "kiosk": 0.0, "rerun": 0.0}
        self.dash_up = False
        self.rerun_restarted = False  # the main loop reconnects the Rerun dashboard before the next plug

    def run(self):
        while True:
            for check in (self.finger, self.dash, self.kiosk, self.rerun):
                try:
                    check()
                except Exception as error:  # noqa: BLE001  a service hiccup must not end the demo
                    print(f"[services] {check.__name__}: {type(error).__name__}: {error}")
            time.sleep(1.0)

    def finger(self):
        now, devices = time.time(), sorted(glob.glob(FINGER_GLOB))
        pids, fresh = pgrep(r"plugs\.finger_ipc publish"), self.reader.fresh(2.0)
        if pids and not self.started["finger"]:
            self.started["finger"] = now  # one from before demo.sh: give it the same grace
        if not devices:
            if pids and not fresh:
                print("[services] fingertip unplugged: publisher stopped")
                for pid in pids:
                    os.kill(pid, signal.SIGTERM)
            return
        if not pids:
            print(f"[services] starting the fingertip publisher on {devices[0]}")
            spawn([PY, "-u", "-m", "robot_imitation_glue.ur5station.plugs.finger_ipc", "publish", "--source",
                   devices[0]], "finger_publish.log")  # fmt: skip
            self.started["finger"] = now
        elif not fresh and now - self.started["finger"] > FINGER_RESTART_S:
            print("[services] fingertip publisher sends nothing: restarting it")
            for pid in pids:
                os.kill(pid, signal.SIGTERM)
            self.started["finger"] = now

    def dash(self):
        now, up = time.time(), status_bus.health(DASH_PORT)
        if not up and now - self.started["dash"] > 15:
            print("[services] starting the dashboard server")
            status_bus._spawn(DASH_PORT)
            self.started["dash"] = now
        if up and not status_bus.active():
            status_bus.attach(port=DASH_PORT, spawn=False)
        if up and not self.dash_up and _said["phase"]:  # back after a restart: tell it again where we are
            dashboard.phase(*_said["phase"])
        self.dash_up = up
        if up and int(now) % 5 == 0:
            status_bus.emit({"kind": "heartbeat"})

    def kiosk(self):
        env = desktop_env()
        if env is None or pgrep(KIOSK_MATCH) or time.time() - self.started["kiosk"] < 20:
            return
        if not status_bus.health(DASH_PORT):
            return
        KIOSK_PROFILE.mkdir(parents=True, exist_ok=True)
        (KIOSK_PROFILE / "user.js").write_text(KIOSK_PREFS)
        print("[services] opening the kiosk")
        spawn(["firefox", "--kiosk", "--no-remote", "--profile", str(KIOSK_PROFILE), f"http://127.0.0.1:{DASH_PORT}/"],
              "kiosk.log", env=env)  # fmt: skip
        self.started["kiosk"] = time.time()

    def rerun(self):
        if pgrep("rerun --serve-grpc") or time.time() - self.started["rerun"] < 30:
            return
        print("[services] starting the headless Rerun server")
        spawn(["bash", str(Path.home() / "volvo_scratch/restart_headless.sh")], "rerun_restart.log")
        self.started["rerun"] = time.time()
        self.rerun_restarted = True


def rerun_listening():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", RERUN_PORT)) == 0


# ---------------------------------------------------------------- robot


def wait_robot_ready():
    """Until the arm is powered, brakes released, no protective/emergency stop (the pendant clears them)."""
    from rtde_receive import RTDEReceiveInterface  # ty: ignore[import-not-found]

    while not STOP.is_set():
        try:
            receive = RTDEReceiveInterface(ROBOT_IP)
            safety, mode = receive.getSafetyMode(), receive.getRobotMode()
            receive.disconnect()
        except Exception as error:  # noqa: BLE001
            reason = f"the robot does not answer ({error}): is it on and connected?"
        else:
            if safety in (1, 2) and mode == 7:  # NORMAL/REDUCED, RUNNING
                return True
            reason = {
                3: "protective stop: clear it on the pendant",
                5: "safeguard stop: clear it on the pendant",
                6: "emergency stop: release it, then power on and release the brakes on the pendant",
                7: "emergency stop: release it, then power on and release the brakes on the pendant",
            }.get(safety, f"the robot is not running (mode {mode}): power it on and release the brakes on the pendant")
        say("attention", f"{reason}; I go on by myself after that")
        pause(2.0)
    return False


class Station:
    """Robot, gripper and wrist camera, opened once and reopened only when broken (one RTDE control client)."""

    def __init__(self):
        self.ur = self.gripper = self.camera = None

    def robot(self):
        if self.ur is not None and not self._robot_ok():
            print("[demo] the robot connection is broken: reconnecting")
            self.drop_robot()
        if self.ur is None:
            from airo_robots.manipulators.hardware.ur_rtde import URrtde

            try:
                ur = URrtde(ip_address=ROBOT_IP)
            except Exception as error:  # noqa: BLE001  local mode on the pendant, or the controller busy
                raise SystemExit(f"cannot take control of the robot ({error}): is the pendant in remote control?")
            self.ur = ur  # dropped again below unless the guard and the gripper are set up too
            try:
                p.guard_joint_moves(ur)
                self.gripper = gripper_module.make_gripper()
            except BaseException:
                self.drop_robot()
                raise
        else:
            try:
                gripper_module.prepare(self.gripper)  # a run leaves it slowed down (stick grasp)
            except BaseException:
                self.drop_robot()  # the gripper socket did not answer: connect afresh next cycle
                raise
        return self

    def _robot_ok(self):
        ur = self.ur
        if ur is None:
            return False
        try:
            return ur.rtde_control.isConnected() and ur.rtde_control.isProgramRunning() and ur.rtde_receive.isConnected()
        except Exception:  # noqa: BLE001
            return False

    def drop_robot(self):
        """Stop the arm and disconnect; the next robot() connects afresh."""
        ur = self.ur
        if ur is None:
            return
        for close in (ur.rtde_control.stopScript, ur.rtde_control.disconnect, ur.rtde_receive.disconnect):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
        self.ur = self.gripper = None

    def wrist(self):
        """The wrist camera, streamed to the dashboard all the time; each run records its own video. None on a stop."""
        if self.camera is not None and not self.camera.alive():
            print("[demo] the wrist camera stopped: reopening it")
            self.camera.close()
            self.camera = None
        while self.camera is None and not STOP.is_set():
            try:
                camera = register_holes.WristCamera(depth=True)
                self.camera = register_holes.RecordedCamera(camera, on_frame=dashboard.wrist_frame)
            except Exception as error:  # noqa: BLE001
                say("attention", f"wrist camera not found ({type(error).__name__}): check its USB cable; I go on once "
                                 "it is back")  # fmt: skip
                pause(3.0)
        return self.camera

    def close(self):
        self.drop_robot()  # the arm stops first (stopScript)
        if self.camera is not None:
            self.camera.close()


def tips_pose(ur):
    return tcp.fingertips(ur.get_tcp_pose())


def retract(ur, distance, speed=0.01):
    """Straight back along the tool axis (out of a hole, off the tray), force-guarded."""
    pose = ur.get_tcp_pose()
    pose[:3, 3] -= pose[:3, 2] * distance
    why, _ = p.guarded_linear(ur, pose, speed, 30.0, zero=False)
    if why:
        print(f"[safe] retract stopped: {why}")


def last_tool():
    """The stick's place: flap height and angle from the newest run that grasped it, the holder at TOOL_XY (old logs
    still hold the place from before a recalibration)."""
    for path in sorted(glob.glob(str(REPO / p.LOG_DIR / "*/log.json")), reverse=True):
        try:
            tool = json.load(open(path)).get("tool", {})
        except (OSError, json.JSONDecodeError):
            continue
        if "flap_z_m" in tool:
            return {**tool, "xy_m": list(p.TOOL_XY)}
    return {"flap_z_m": 0.0485, "xy_m": list(p.TOOL_XY), "long_deg": 0.0}


def held(width, hint):
    if STICK_WIDTH_M[0] <= width < STICK_WIDTH_M[1]:
        return "stick"
    if PLUG_WIDTH_M[0] <= width < PLUG_WIDTH_M[1] and not (hint and ("tool_back" in hint or "drop" in hint)):
        return "plug"
    return "empty"


def make_safe(robot, hint):
    """Stick back in its holder, a plug back on the tray, arm home. `hint`: the last run's log.json (or None)."""
    ur, gripper = robot.ur, robot.gripper
    width = gripper.get_current_width()
    what = held(width, hint)
    p.holding = None if what == "empty" else what  # the transit speeds follow what the gripper holds
    tips = tips_pose(ur)[:3, 3]
    q = ur.get_joint_configuration()
    at_home = np.max(np.abs(q - p.pick_lube_hover.LEFT_HOME_JOINTS)) < 0.02
    at_plate = np.max(np.abs(q - plate_view_joints())) < 0.02  # a run that found its plug gone stops there
    print(f"[safe] gripper {width * 1000:.1f} mm -> {what}; fingertips z {tips[2] * 1000:.0f} mm, home {at_home}")
    if what == "empty" and (at_home or at_plate):
        return
    say("recover", {"stick": "putting the stick back", "plug": "putting the plug back on the tray",
                    "empty": "back home"}[what])  # fmt: skip
    if what == "stick":
        near_holder = np.linalg.norm(tips[:2] - np.array(p.TOOL_XY)) < HOLDER_NEAR_M and tips[2] < p.TOOL_PRE_Z + 0.03
        if near_holder:  # mid grasp, pull or return: the stick is in or over its holder, let go there
            p.gripper_to(gripper, p.TOOL_FLAP_LONG_M - p.TOOL_SQUEEZE_M)
            up = ur.get_tcp_pose()
            up[2, 3] += 0.08
            ur.move_linear_to_tcp_pose(up, linear_speed=0.03).wait()
            p.go_home(ur)
            return
        retract(ur, 0.06)  # out of the plug along the push axis (tool_back_now)
        p.go_home(ur)
        tool = hint["tool"] if hint and "flap_z_m" in hint.get("tool", {}) else last_tool()
        p.return_tool(ur, gripper, tool["flap_z_m"], tuple(tool["xy_m"]), tool["long_deg"], {})
        p.go_home(ur)
        return
    if tips[2] < LOW_TIPS_Z:
        retract(ur, 0.05)
    p.go_home(ur)
    if what == "plug":
        put_back_on_tray(ur, gripper)


def put_back_on_tray(ur, gripper):
    """From the plate view: above the tray centre (the camera's view axis on the table), down, open, up, home."""
    plate = plate_view_joints()
    ur.move_to_joint_configuration(plate, joint_speed=grasp_plug.JOINT_SPEED).wait()
    cam = ur.get_tcp_pose() @ camera_in_tcp()
    axis = cam[:3, 2]
    centre = cam[:3, 3] + axis * (p.TABLE_Z - cam[2, 3]) / axis[2]
    above = ur.get_tcp_pose()
    above[:2, 3] = centre[:2]
    ur.move_linear_to_tcp_pose(above, linear_speed=0.05).wait()
    down = above.copy()
    down[2, 3] = PUT_DOWN_TIPS_Z + tcp.FLANGE_TO_FINGERTIPS_M
    p.guarded_linear(ur, down, grasp_plug.LINEAR_SPEED, 5.0)
    gripper_module.move_gripper_to(gripper, grasp_plug.MAX_OPEN_WIDTH_M)
    ur.move_linear_to_tcp_pose(above, linear_speed=0.05).wait()
    p.go_home(ur)


def plate_view_joints():
    with open(Path(grasp_plug.PLATE_VIEW_DIR) / "robot_pose.json") as f:
        return np.array(json.load(f)["joint_configuration"])


def camera_in_tcp():
    from airo_dataset_tools.data_parsers.pose import Pose

    with open(register_holes.CAMERA_POSE_PATH) as f:
        return Pose.model_validate_json(f.read()).as_homogeneous_matrix()


# ---------------------------------------------------------------- tray


def look_at_tray(station, avoid=None):
    """The type of a plug to insert next, or None (the reason is on the dashboard)."""
    ur, gripper = station.ur, station.gripper
    ur.move_to_joint_configuration(plate_view_joints(), joint_speed=grasp_plug.JOINT_SPEED).wait()
    gripper_module.move_gripper_to(gripper, grasp_plug.MAX_OPEN_WIDTH_M)  # closed fingers hang into the view
    camera = station.wrist()
    if camera is None:
        return None
    say("plate view", "looking at the tray (hands off the tray while I look)")
    to_camera = camera_in_tcp()
    looks, problem = [], None
    for _ in range(TRAY_PHOTOS):
        image, depth, camera_pose = grasp_plug.capture(camera, ur, to_camera)
        try:
            plugs, _, _ = grasp_plug.plan(image, depth, camera.intrinsics_matrix(), camera_pose,
                                          ur.get_tcp_pose()[:3, :3], grasp_plug.ANY_TYPE, None)  # fmt: skip
            looks.append(plugs)
        except grasp_plug.TrayProblem as tray:
            problem = tray
    if len(looks) * 2 <= TRAY_PHOTOS and problem is not None:
        if problem.problem.startswith("no usable plug"):
            say("attention", "The tray is empty: put a plug on the tray (big round, big oval or white)")
        else:
            say("attention", f"{problem.problem[0].upper()}{problem.problem[1:]}. {problem.request}")
        return None
    votes = Counter(t for plugs in looks for t in {q["type"] for q in plugs if q.get("type") in RECIPES
                                                   and "geometry" in q and q.get("type_sure", True)})  # fmt: skip
    print(f"[demo] tray types over {len(looks)} photos: {dict(votes)}")
    seen = [t for t, n in votes.most_common() if n * 2 > len(looks)]
    if seen:  # another type than the last one when the tray has one (variety; a stubborn plug does not trap us)
        return next((t for t in seen if t != avoid), seen[0])
    plugs = looks[-1]  # no type in most photos: a closer look at each plug
    for plug in [q for q in plugs if "geometry" in q and not q.get("type_sure", True)]:
        seen = grasp_plug.close_look_type(ur, camera, to_camera, plug, plate_view_joints())
        if seen in RECIPES:
            return seen
    names = sorted({q.get("type", "?").replace("_", " ") for q in plugs})
    say("attention", f"No plug for this demo on the tray ({', '.join(names)}): use a big round, big oval or white "
                     "plug, one of each at most")  # fmt: skip
    return None


# ---------------------------------------------------------------- one plug


class Output:
    """stdout that also feeds the hang watchdog (the time of the last line) and, during a run, the run's own log."""

    def __init__(self, stream):
        self.stream, self.file, self.last, self.tail = stream, None, time.time(), ""
        self.lock = threading.Lock()

    def write(self, text):
        self.stream.write(text)
        if text.strip() and threading.current_thread().name != "services":  # the run's threads count, not the services
            self.last = time.time()
            if threading.current_thread() is threading.main_thread():
                self.tail = text.strip().splitlines()[-1]
        with self.lock:
            if self.file is not None:
                self.file.write(text)
                self.file.flush()
        return len(text)

    def flush(self):
        self.stream.flush()

    def start_run(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.file = open(path, "w")
        self.last, self.tail = time.time(), ""

    def end_run(self):
        with self.lock:
            file, self.file = self.file, None
        if file is not None:
            file.close()
        return self.tail

    def __getattr__(self, name):
        return getattr(self.stream, name)


OUT = Output(sys.stdout)


def watchdog(station):
    """Thread: a run silent for WATCHDOG_S hangs (it cannot be killed apart from this process): stop the arm, exit 3."""
    while True:
        time.sleep(5.0)
        if IN_RUN.is_set() and time.time() - OUT.last > WATCHDOG_S:
            threading.Timer(5.0, os._exit, (3,)).start()  # exits even if the stop or the messages below block

            def stop():
                print(f"[demo] the run printed nothing for {WATCHDOG_S:.0f} s (hung): stopping the arm, demo.sh "
                      "restarts me")  # fmt: skip
                say("attention", "The run hung: I stop the arm and start the demo again")
                if station.ur is not None:
                    station.ur.rtde_control.stopScript()

            threading.Thread(target=stop, daemon=True).start()
            time.sleep(10.0)


def run_recipe(station, reader, plug_type, number):
    """plug_tool_insert.run with the type's locked recipe, in this process; returns (ok, reason, its log dict)."""
    args = p.parse_args([*RECIPES[plug_type], *RUN_ARGS])
    out_path = LOG_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{plug_type}.log"
    print(f"[demo] plug {number}: {plug_type} -> {' '.join(RECIPES[plug_type] + RUN_ARGS)}  (log {out_path})")
    camera = station.wrist()
    if camera is None:
        return False, "stopped by the operator", None
    log: dict = {}
    reason = None
    OUT.start_run(out_path)
    IN_RUN.set()
    try:
        gripper_module.prepare(station.gripper)  # as fast as a fresh connection (the supervisor's moves may slow it)
        p.run(args, station.ur, station.gripper, camera, reader, log)
    except SystemExit as error:
        if error.code not in (None, 0):
            reason = str(error.code)
            print(f"[demo] run stopped: {reason}")
    except Exception as error:  # noqa: BLE001  a crashed plug must not end the demo
        traceback.print_exc(file=sys.stdout)
        reason = f"{type(error).__name__}: {error}"
    finally:
        IN_RUN.clear()
        tail = OUT.end_run()
    ok = reason is None and ("drop" in log if "--drop-only" in RUN_ARGS else "push" in log and "tool_back" in log)
    return ok, None if ok else reason or tail or "the run ended early", log


def main():
    def on_sigint(*_):
        if STOP_NOW.is_set() or (STOP.is_set() and not IN_RUN.is_set()):
            raise KeyboardInterrupt  # no run to stop cleanly (or asked three times): out now
        if STOP.is_set():
            STOP_NOW.set()
            print("\n[demo] stopping now")
            raise SystemExit("stopped by the operator (Ctrl-C twice)")  # the run's finally still saves its log.json
        else:
            STOP.set()
            print("\n[demo] stopping after this plug (Ctrl-C again: now)")

    signal.signal(signal.SIGINT, on_sigint)
    def on_sigterm(*_):
        STOP.set()
        STOP_NOW.set()
        if IN_RUN.is_set():  # elsewhere the loop sees STOP (pause wakes on it)
            raise SystemExit("stopped (SIGTERM)")

    signal.signal(signal.SIGTERM, on_sigterm)
    os.chdir(REPO)
    if "--drop-only" in sys.argv[1:]:  # ./demo.sh --drop-only: pick and drop only, no stick (grip tests)
        RUN_ARGS.append("--drop-only")
        print("[demo] drop only: pick, check the hole, drop, next plug (no stick, no push)")
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY"):  # no window over the kiosk (the kiosk gets its own env)
        os.environ.pop(name, None)
    sys.stdout = OUT
    sys.stdin = open(os.devnull)  # a terminal question left in the shared code fails at once (EOFError), never waits
    # demo mode and the dashboard server, once; Rerun once its headless server runs (rr.spawn would open a viewer)
    p.setup_process(p.parse_args([*RECIPES["big_round_black"], *RUN_ARGS, "--no-rerun"]))
    services = Services()
    services.rerun_restarted = True
    services.start()
    print("[demo] loading SAM 3")
    grasp_plug.load_detector()
    station = Station()
    threading.Thread(target=watchdog, args=(station,), daemon=True, name="watchdog").start()
    hint, done, fails, last_reason, relooks, last_type = None, 0, 0, "", 0, None
    while not STOP.is_set():
        if fails >= FAILS_BEFORE_PAUSE:
            say("attention", f"{fails} plugs in a row did not finish (last: {last_reason}); trying again in "
                             f"{PAUSE_S / 60:.0f} min")  # fmt: skip
            pause(PAUSE_S)
            fails = 0
            continue
        try:
            if not wait_robot_ready():
                break
            if services.rerun_restarted and rerun_listening():  # a new Rerun server: connect to it
                dashboard.start()
                services.rerun_restarted = False
            station.robot()
            make_safe(station, hint)
            if not services.reader.fresh(2.0):  # waits where make_safe left the arm, the reason on the kiosk
                say("attention", "No fingertip data: plug the fingertip back in; I go on by myself after that")
                while not services.reader.fresh(2.0) and not STOP.is_set():
                    pause(1.0)
            hint = None
            if STOP.is_set():
                break
            plug_type = look_at_tray(station, avoid=last_type)  # the run starts where this leaves the arm: at the plate view
            if plug_type is None:
                pause(TRAY_LOOK_S)
                continue
            last_type = plug_type
            ok, reason, hint = run_recipe(station, services.reader, plug_type, done + 1)
            if hint and "drop" in hint and "push" not in hint:
                reason = f"{reason}; the plug lies unpushed on hole {hint.get('target_hole')}: put it back on the tray"
        except SystemExit as error:  # a supervisor move refused or stopped (protective stop): make safe again
            ok, reason = False, str(error)
        except Exception as error:  # noqa: BLE001  a crash here must not end the demo
            traceback.print_exc(file=sys.stdout)
            ok, reason = False, f"{type(error).__name__}: {error}"
        if STOP_NOW.is_set():
            break
        if not ok and RELOOK in (reason or "") and relooks < MAX_RELOOKS:
            relooks += 1  # the plug changed between our look and the run's: not a failure, look again
            say("plate view", "the plug on the tray changed: looking again")
            continue
        relooks = 0
        if not ok and p.pick_lube_hover.DEMO_OTHER_TYPE in (reason or ""):
            say("attention", f"{reason.split(':')[0]}; trying another plug type (a slippery plug: dry its edges)")
            pause(3.0)
            continue
        if ok:
            done, fails = done + 1, 0
            say("done", f"plug {done} in, stick back; next plug")
        else:
            fails += 1
            last_reason = reason
            print(f"[demo] not finished: {reason}")
            say("attention", f"That plug did not finish ({reason}); making the arm safe and going on")
            pause(3.0)
    station.close()
    say("stopped", f"demo stopped by the operator after {done} plugs")
    print(f"[demo] stopped after {done} plugs; the arm was not made safe after a stop-now: ./demo.sh does that first")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[demo] stopped (Ctrl-C)")
    except SystemExit:
        if not STOP_NOW.is_set():
            raise
        print("\n[demo] stopped")  # exit 0: demo.sh does not start it again
