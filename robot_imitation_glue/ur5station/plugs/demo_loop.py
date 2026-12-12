"""
The never-ending Volvo demo (started by demo.sh): look at the tray, run that plug type's locked recipe
(plug_tool_insert --demo, one subprocess per plug), stick back, again. Crash-only: every cycle starts by making the arm
safe (stick back in its holder, a plug in hand back on the tray, home), which is a no-op when home and empty.

    python -m robot_imitation_glue.ur5station.plugs.demo_loop     (Ctrl-C: stop after this plug; twice: stop now)

A services thread keeps the fingertip publisher (restarted after a re-plug), the dashboard server, the kiosk and the
headless Rerun server up. Every wait names its reason on the dashboard ("attention").
"""

import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time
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
LOG_DIR = REPO / "outputs" / "plugs" / "demo"

# the locked recipes (Raman 2026-12-12, tag recipes-locked-2026-12-12) and white run 30's; hole by type
RECIPES = {
    "big_round_black": ["--type", "big_round_black", "--hole", "4", "--seat-force", "60", "--fused-snap-only"],
    "big_oval_black": ["--type", "big_oval_black", "--hole", "1", "--seat-force", "70", "--fused-snap-only",
                       "--sides-mm", "2"],  # fmt: skip
    "white": ["--type", "white", "--hole", "5"],
}
RUN_ARGS = ["--dashboard", "--demo"]
WATCHDOG_S = 300.0  # a run that prints nothing for this long hangs: SIGTERM (its waits print every 30 s)
TERM_GRACE_S = 30.0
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


class Robot:
    """URrtde + gripper for the supervisor's own moves; released before a run (one RTDE control client at a time)."""

    def __enter__(self):
        from airo_robots.manipulators.hardware.ur_rtde import URrtde

        try:
            self.ur = URrtde(ip_address=ROBOT_IP)
        except Exception as error:  # noqa: BLE001  local mode on the pendant, or the controller busy
            raise SystemExit(f"cannot take control of the robot ({error}): is the pendant in remote control?")
        p.guard_joint_moves(self.ur)
        self.gripper = gripper_module.make_gripper()
        return self

    def __exit__(self, *exc):
        for close in (self.ur.rtde_control.stopScript, self.ur.rtde_control.disconnect, self.ur.rtde_receive.disconnect):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass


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
    """The stick's place from the newest run that grasped it (flap height, centre, angle)."""
    for path in sorted(glob.glob(str(REPO / p.LOG_DIR / "*/log.json")), reverse=True):
        try:
            tool = json.load(open(path)).get("tool", {})
        except (OSError, json.JSONDecodeError):
            continue
        if "flap_z_m" in tool:
            return tool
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


def open_camera():
    while not STOP.is_set():
        try:
            return register_holes.WristCamera(depth=True)
        except Exception as error:  # noqa: BLE001
            say("attention", f"wrist camera not found ({type(error).__name__}): check its USB cable; I go on once it is back")
            pause(3.0)
    return None


def close_camera(camera):
    try:
        camera.camera.pipeline.stop()
    except Exception:  # noqa: BLE001
        pass


def look_at_tray(robot, avoid=None):
    """The type of a plug to insert next, or None (the reason is on the dashboard)."""
    ur, gripper = robot.ur, robot.gripper
    ur.move_to_joint_configuration(plate_view_joints(), joint_speed=grasp_plug.JOINT_SPEED).wait()
    gripper_module.move_gripper_to(gripper, grasp_plug.MAX_OPEN_WIDTH_M)  # closed fingers hang into the view
    camera = open_camera()
    if camera is None:
        return None
    try:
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
    finally:
        close_camera(camera)


# ---------------------------------------------------------------- one plug


def run_recipe(plug_type, number):
    """plug_tool_insert with the type's locked recipe; returns (ok, reason, log.json dict or None)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOG_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{plug_type}.log"
    cmd = [PY, "-u", "-m", "robot_imitation_glue.ur5station.plugs.plug_tool_insert", *RECIPES[plug_type], *RUN_ARGS]
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY")}
    print(f"[demo] plug {number}: {plug_type} -> {' '.join(cmd[3:])}  (log {out_path})")
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            text=True, bufsize=1, start_new_session=True, env=env)  # fmt: skip
    state = {"last": time.time(), "tail": ""}
    logs: list[str] = []  # the run's "log: <dir>/log.json" line

    def pump():
        with open(out_path, "w") as out:
            for line in proc.stdout or ():
                out.write(line)
                out.flush()
                state["last"] = time.time()
                if line.startswith("log: "):
                    logs.append(line[5:].strip())
                elif line.strip():
                    state["tail"] = line.strip()

    threading.Thread(target=pump, daemon=True).start()
    IN_RUN.set()
    why = None
    while proc.poll() is None:
        if STOP_NOW.is_set() and why is None:
            why = "stopped by the operator (Ctrl-C twice)"
        elif time.time() - state["last"] > WATCHDOG_S and why is None:
            why = f"the run printed nothing for {WATCHDOG_S:.0f} s (hung)"
        if why and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)  # its finally writes log.json
            try:
                proc.wait(TERM_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.kill()
            break
        time.sleep(0.5)
    proc.wait()
    IN_RUN.clear()
    time.sleep(0.5)  # the pump's last lines
    log = None
    if logs:
        try:
            log = json.load(open(REPO / logs[-1]))
        except (OSError, json.JSONDecodeError):
            log = None
    ok = proc.returncode == 0 and why is None and log is not None and "push" in log and "tool_back" in log
    return ok, why or (None if ok else state["tail"] or f"exit code {proc.returncode}"), log


def main():
    def on_sigint(*_):
        if STOP_NOW.is_set() or (STOP.is_set() and not IN_RUN.is_set()):
            raise KeyboardInterrupt  # no run to stop cleanly (or asked three times): out now
        if STOP.is_set():
            STOP_NOW.set()
            print("\n[demo] stopping now")
        else:
            STOP.set()
            print("\n[demo] stopping after this plug (Ctrl-C again: now)")

    signal.signal(signal.SIGINT, on_sigint)
    signal.signal(signal.SIGTERM, lambda *_: (STOP.set(), STOP_NOW.set()))
    os.chdir(REPO)
    services = Services()
    services.start()
    print("[demo] loading SAM 3")
    grasp_plug.load_detector()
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
            with Robot() as robot:
                make_safe(robot, hint)
                if not services.reader.fresh(2.0):  # waits where make_safe left the arm, the reason on the kiosk
                    say("attention", "No fingertip data: plug the fingertip back in; I go on by myself after that")
                    while not services.reader.fresh(2.0) and not STOP.is_set():
                        pause(1.0)
                hint = None
                if STOP.is_set():
                    break
                plug_type = look_at_tray(robot, avoid=last_type)  # the run starts where this leaves the arm: at the plate view
            if plug_type is None:
                pause(TRAY_LOOK_S)
                continue
            last_type = plug_type
            ok, reason, hint = run_recipe(plug_type, done + 1)
            if hint and "drop" in hint and "push" not in hint:
                reason = f"{reason}; the plug lies unpushed on hole {hint.get('target_hole')}: put it back on the tray"
        except SystemExit as error:  # a supervisor move refused or stopped (protective stop): make safe again
            ok, reason = False, str(error)
        except Exception as error:  # noqa: BLE001  a crash here must not end the demo
            ok, reason = False, f"{type(error).__name__}: {error}"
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
    say("stopped", f"demo stopped by the operator after {done} plugs")
    print(f"[demo] stopped after {done} plugs; the arm was not made safe after a stop-now: ./demo.sh does that first")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[demo] stopped (Ctrl-C)")
