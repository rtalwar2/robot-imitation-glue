"""Agent-in-the-loop push (plug_tool_insert --manual-push): the tool waits above the plug and runs one small
force-guarded step per command. Commands come from `cmd` in MANUAL_DIR ("<id> <verb> [args]", hole frame, mm/deg):
  down D [N]  tip D mm along -normal, stop at N (default MAX_N)     up D        tip D mm along +normal
  axis D [N]  tip D mm along the tool axis (+ = toward the tip), stop at N
  align D [N] [H]  servo push of D mm along the tool axis that turns the tool about its tip onto the reaction force
              (follows the plug's axis) and, as it goes in, back toward the hole normal (weight H, default 1)
  shift X Y   tip sideways (refused above SHIFT_MAX_LOAD_N)           tilt AX AY  turn the tool about its tip (about hole x, y)
  level       tool axis back along -normal, tip kept                 zero        zero the F/T (only out of contact)
  status      report only                                           done        end, back to the start pose
Each reply: out_<id>.json (force in the hole frame, tip height and offset, tool tilt, taxels vs the start, mic peak vs
the start), img_<id>.jpg (wrist camera) and spec_<id>.png (mic spectrogram over |F| during the step)."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robot_imitation_glue.ur5station.plugs import dashboard, sheet_holes, tcp

MANUAL_DIR = Path.home() / "volvo_scratch" / "manual_push"
STEP_SPEED = 0.002  # m/s
MAX_N = 70.0  # hard cap of every step (the UR protective-stopped at 69-76 N on straight pushes)
MAX_STEP_M, MAX_SHIFT_M, MAX_TILT_DEG = 0.010, 0.004, 6.0
SHIFT_MAX_LOAD_N = 25.0
ALIGN_SPEED, ALIGN_DT = 0.001, 0.008  # m/s along the tool axis; servo period
ALIGN_KP, ALIGN_KH = 1.0, 0.5  # 1/s: turn rate per rad of force misalignment; per rad from the hole normal (x weight)
ALIGN_MAX_RATE, ALIGN_MAX_TILT = np.radians(3.0), np.radians(25.0)  # = plug_pose.MAX_TILT_DEG
ALIGN_HOME_RAMP_M = 0.006  # the pull back to the hole normal is full after this travel (the white plug moves ~9 mm;
# ramped over the 20 mm limit it stayed weak and the tool ended at 7.7 deg, one side unseated, 2026-12-10)
ALIGN_CONTACT_N, ALIGN_FILTER = 5.0, 0.05  # follow the force only above this; EMA weight per sample (~0.16 s)


def _guarded(ur_left, flange_target, max_n, trace, away=False):
    """moveL at STEP_SPEED, stopped when |F| > max_n twice in a row (no grace distance, no re-zero); `away` (backing
    off the plug) never stops on force: it only lowers it (2026-12-10: a 70 N hold blocked every lift). Returns (why, peak)."""
    control, receive = ur_left.rtde_control, ur_left.rtde_receive
    control.moveL([float(v) for v in ur_left._convert_homegeneous_pose_to_rotvec_pose(flange_target)], STEP_SPEED, 0.1,
                  True)  # fmt: skip
    peak, why, over = 0.0, None, 0
    try:
        while control.getAsyncOperationProgress() >= 0:
            if not control.isProgramRunning():
                raise SystemExit("robot stopped during the manual push (emergency or protective stop): not moving")
            wrench = list(receive.getActualTCPForce())
            f = float(np.linalg.norm(wrench[:3]))
            trace.append((time.time(), f, *ur_left.get_tcp_pose()[:3, 3], *wrench))
            peak = max(peak, f)
            over = over + 1 if f > max_n and not away else 0
            if over >= 2:
                why = f"force {f:.1f} N"
                control.stopL(0.5)
                break
            time.sleep(0.004)
    except BaseException:
        control.stopL(0.5)
        raise
    return why, peak


def _align(ur_left, tips, lever, n, travel, max_n, home, trace, speed=ALIGN_SPEED, stop=None, kp=ALIGN_KP):
    """The `align` servo push; `stop(f)` may return a reason to stop. Returns (why, peak, note)."""
    control, receive = ur_left.rtde_control, ur_left.rtde_receive
    rot, tip = Rotation.from_matrix(tips[:3, :3]).as_matrix(), tips[:3, 3] + tips[:3, :3] @ lever
    down = -n
    filt, peak, why, over, done_m = None, 0.0, None, 0, 0.0
    try:
        while done_m < travel:
            loop = control.initPeriod()
            w = np.array(receive.getActualTCPForce(), float)
            f = float(np.linalg.norm(w[:3]))
            filt = w[:3] if filt is None else (1 - ALIGN_FILTER) * filt + ALIGN_FILTER * w[:3]
            peak = max(peak, f)
            over = over + 1 if f > max_n else 0
            if over >= 3:
                why = f"force {f:.1f} N"
                break
            if stop is not None and (why := stop(f)):
                break
            a = rot[:, 2]
            omega = np.zeros(3)
            if np.linalg.norm(filt) > ALIGN_CONTACT_N:
                omega += kp * np.cross(a, -filt / np.linalg.norm(filt))  # tool axis onto the push reaction
            omega += ALIGN_KH * home * min(1.0, done_m / min(travel, ALIGN_HOME_RAMP_M)) * np.cross(a, down)  # and, deeper in, back to the hole normal
            rate = np.linalg.norm(omega)
            if rate > ALIGN_MAX_RATE:
                omega *= ALIGN_MAX_RATE / rate
            # re-orthonormalised every step: airo SE3 refuses a rotation drifted by the products (20 steps)
            turned = Rotation.from_matrix(Rotation.from_rotvec(omega * ALIGN_DT).as_matrix() @ rot).as_matrix()
            # within the limit, or at least back toward the normal (2026-12-10: started 16.5 deg along the plug_pose
            # normal, every step toward the hole was refused and the tool pushed locked at 16.5 deg)
            new_tilt = np.arccos(np.clip(turned[:, 2] @ down, -1, 1))
            if new_tilt <= ALIGN_MAX_TILT or new_tilt < np.arccos(np.clip(rot[:, 2] @ down, -1, 1)):
                rot = turned
            tip = tip + rot[:, 2] * speed * ALIGN_DT
            done_m += speed * ALIGN_DT
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rot, tip - rot @ lever
            ok = control.servoL([float(v) for v in ur_left._convert_homegeneous_pose_to_rotvec_pose(tcp.flange(pose))],
                                0.0, 0.0, ALIGN_DT, 0.1, 300)  # fmt: skip
            if not ok or not control.isProgramRunning():
                raise SystemExit("robot stopped during the align push (emergency or protective stop): not moving")
            trace.append((time.time(), f, *ur_left.get_tcp_pose()[:3, 3], *w))
            control.waitPeriod(loop)
    finally:
        control.servoStop(0.5)
    tilt = np.degrees(np.arccos(np.clip(rot[:, 2] @ down, -1, 1)))
    return why, peak, f"travelled {done_m * 1000:.1f} mm, tool tilt {tilt:.1f} deg"


LEVEL_HOLD_N, LEVEL_KF, LEVEL_MAX_V = 50.0, 1e-4, 0.002  # force held while levelling; m/s per N; m/s
LEVEL_DONE_DEG, LEVEL_MAX_S = 1.0, 20.0


def _level(ur_left, tips, lever, n, hold_n, max_n, trace):
    """Turn about the tip to the hole normal at ALIGN_MAX_RATE while a force loop holds ~`hold_n` along the tool
    (advance when below, back off when above). Raman 2026-12-10: the plug-axis approach was perfect; at the force
    cap, move to the hole normal. Returns (why, peak, note)."""
    control, receive = ur_left.rtde_control, ur_left.rtde_receive
    rot, tip = Rotation.from_matrix(tips[:3, :3]).as_matrix(), tips[:3, 3] + tips[:3, :3] @ lever
    down = -n
    filt, peak, why, over, t0 = None, 0.0, None, 0, time.time()
    try:
        while True:
            loop = control.initPeriod()
            w = np.array(receive.getActualTCPForce(), float)
            f = float(np.linalg.norm(w[:3]))
            filt = f if filt is None else (1 - ALIGN_FILTER) * filt + ALIGN_FILTER * f
            peak = max(peak, f)
            over = over + 1 if f > max_n else 0
            if over >= 3:
                why = f"force {f:.1f} N"
                break
            tilt = np.arccos(np.clip(rot[:, 2] @ down, -1, 1))
            if np.degrees(tilt) <= LEVEL_DONE_DEG:
                why = "level"
                break
            if time.time() - t0 > LEVEL_MAX_S:
                why = "level timeout"
                break
            axis = np.cross(rot[:, 2], down)
            omega = axis / np.linalg.norm(axis) * min(ALIGN_MAX_RATE, tilt / ALIGN_DT)
            rot = Rotation.from_matrix(Rotation.from_rotvec(omega * ALIGN_DT).as_matrix() @ rot).as_matrix()
            v = float(np.clip(LEVEL_KF * (hold_n - filt), -LEVEL_MAX_V, LEVEL_MAX_V))
            tip = tip + rot[:, 2] * v * ALIGN_DT
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rot, tip - rot @ lever
            ok = control.servoL([float(v) for v in ur_left._convert_homegeneous_pose_to_rotvec_pose(tcp.flange(pose))],
                                0.0, 0.0, ALIGN_DT, 0.1, 300)  # fmt: skip
            if not ok or not control.isProgramRunning():
                raise SystemExit("robot stopped while levelling (emergency or protective stop): not moving")
            trace.append((time.time(), f, *ur_left.get_tcp_pose()[:3, 3], *w))
            control.waitPeriod(loop)
    finally:
        control.servoStop(0.5)
    tilt = np.degrees(np.arccos(np.clip(rot[:, 2] @ down, -1, 1)))
    return why, peak, f"levelled to {tilt:.1f} deg at ~{filt:.0f} N"


def _taxels(recorder, ref):
    frames = recorder.matrix[-3:]
    if not frames or ref is None:
        return None
    now = np.mean(frames, axis=0).astype(float) - ref  # (base, 4, 4)
    rows, cols = np.mgrid[0:4, 0:4]
    w = np.clip(now[:2].mean(0), 0, None)
    centre = [float((w * rows).sum() / w.sum()), float((w * cols).sum() / w.sum())] if w.sum() > 50 else None
    return {"sensitive_pair_change": float(now[:2].mean()), "coarse_pair_change": float(now[2:].mean()),
            "sensitive_centre_row_col": centre, "sensitive_map": np.round(now[:2].mean(0)).astype(int).tolist()}


def _spectrogram(path, audio, rate, trace, t0):
    """Log spectrogram (channel mean) above |F| of one step, on the same time axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram

    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    if audio.shape[1] > 512:
        f, t, sxx = spectrogram(audio.astype(float).mean(0), fs=rate, nperseg=512, noverlap=384)
        a.pcolormesh(t, f / 1000, 10 * np.log10(sxx + 1e-6), shading="auto", cmap="viridis", vmin=0, vmax=60)
    a.set_ylabel("kHz")
    tr = np.array(trace) if trace else np.zeros((0, 2))
    if len(tr):
        b.plot(tr[:, 0] - t0, tr[:, 1])
    b.set_ylabel("|F| N")
    b.set_xlabel("s")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def _next_command(last):
    """(id, verb, args) of a new command in MANUAL_DIR/cmd, or (None, None, None) after a short wait."""
    cmd_file = MANUAL_DIR / "cmd"
    parts = cmd_file.read_text().split() if cmd_file.exists() else []
    if len(parts) < 2 or parts[0] == last:
        time.sleep(0.1)
        return None, None, None
    return parts[0], parts[1], [float(a) for a in parts[2:]]


def run(ur_left, camera, hole_pose, start, lever, recorder, trace, log, script=None):
    """`start`: fingertip pose with the tip above the plug; `lever`: fingertips -> tip in the fingertip frame.
    `script`: a list of commands run in order (then done) instead of waiting for them in MANUAL_DIR."""
    MANUAL_DIR.mkdir(parents=True, exist_ok=True)
    for old in MANUAL_DIR.glob("*"):
        old.unlink()
    n = hole_pose[:3, 2] / np.linalg.norm(hole_pose[:3, 2])
    hx, hy = hole_pose[:3, 0], hole_pose[:3, 1]
    lever = np.asarray(lever, float)
    ur_left.rtde_control.zeroFtSensor()
    time.sleep(1.0)
    ref = np.mean(recorder.matrix[-10:], axis=0).astype(float) if recorder.matrix else None
    tips = np.array(start, float)  # commanded fingertip pose
    steps = log.setdefault("manual_push", [])

    def tip_of(pose):
        return pose[:3, 3] + pose[:3, :3] @ lever

    base_rms = float(np.median(recorder.rms_history[-50:])) if recorder.rms_history else None

    def report(cid, verb, why=None, peak=None, note=None, a0=0, k0=0, t0=0.0, r0=0):
        actual = tcp.fingertips(ur_left.get_tcp_pose())
        tip = tip_of(actual)
        w = np.array(ur_left.rtde_receive.getActualTCPForce())
        axis = actual[:3, 2]
        tilt = np.degrees(np.arccos(np.clip(axis @ -n, -1, 1)))
        lean = axis - (axis @ n) * n
        out = {"id": cid, "cmd": verb, "stop": why, "peak_n": peak, "note": note,
               "push_n": float(w[:3] @ n), "lateral_n_hole_xy": [float(w[:3] @ hx), float(w[:3] @ hy)],
               "torque_nm": float(np.linalg.norm(w[3:])),
               "force_angle_to_tool_deg": float(np.degrees(np.arccos(np.clip(-w[:3] @ axis / max(np.linalg.norm(w[:3]), 1e-6), -1, 1))))
               if np.linalg.norm(w[:3]) > 3 else None,
               "tip_above_hole_plane_mm": 1000 * sheet_holes.height_above_hole(hole_pose, tip),
               "tip_offset_from_hole_centre_mm_hole_xy": [1000 * float((tip - hole_pose[:3, 3]) @ hx),
                                                          1000 * float((tip - hole_pose[:3, 3]) @ hy)],
               "tool_tilt_deg": float(tilt), "tool_lean_dir_hole_xy": [float(lean @ hx), float(lean @ hy)],
               "taxels": _taxels(recorder, ref),
               "mic_peak_x_start": (max(recorder.rms_history[r0:], default=0.0) / base_rms) if base_rms else None}  # fmt: skip
        steps.append(out)
        (MANUAL_DIR / f"out_{cid}.json").write_text(json.dumps(out, indent=1))
        cv2.imwrite(str(MANUAL_DIR / f"img_{cid}.jpg"), camera.get_bgr(), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if recorder.audio[a0:]:
            _spectrogram(MANUAL_DIR / f"spec_{cid}.png", np.concatenate(recorder.audio[a0:], axis=1), 16000, trace[k0:], t0)

    report("ready", "ready", note="tool above the plug; send commands")
    done, last = False, None
    queue = None if script is None else [*script, "done"]
    while not done:
        if queue is not None:
            parts = [f"s{len(steps)}", *queue.pop(0).split()]
            cid, verb, args = parts[0], parts[1], [float(a) for a in parts[2:]]
            dashboard.phase("seat", f"finish: {' '.join(parts[1:])}")
        else:
            cid, verb, args = _next_command(last)
            if cid is None:
                continue
        last = cid
        a0, k0, t0, r0 = len(recorder.audio), len(trace), time.time(), len(recorder.rms_history)
        time.sleep(0.3)  # a little audio before the motion
        why, peak, note = None, None, None
        try:
            here = tcp.fingertips(ur_left.get_tcp_pose())
            if verb in ("down", "up"):
                d = min(abs(args[0]) / 1000, MAX_STEP_M) * (-1 if verb == "down" else 1)
                tips = np.array(here)
                tips[:3, 3] += n * d
                why, peak = _guarded(ur_left, tcp.flange(tips), min(args[1], MAX_N) if len(args) > 1 else MAX_N, trace,
                                     away=verb == "up")
            elif verb == "axis":  # along the (tilted) tool: the fingertip frame's z points from the flange to the tip
                d = float(np.clip(args[0] / 1000, -MAX_STEP_M, MAX_STEP_M))
                tips = np.array(here)
                tips[:3, 3] += here[:3, 2] * d
                why, peak = _guarded(ur_left, tcp.flange(tips), min(args[1], MAX_N) if len(args) > 1 else MAX_N, trace,
                                     away=d < 0)
            elif verb == "align":
                why, peak, note = _align(ur_left, here, lever, n, min(abs(args[0]) / 1000, MAX_STEP_M),
                                         min(args[1], MAX_N) if len(args) > 1 else MAX_N,
                                         args[2] if len(args) > 2 else 1.0, trace)  # fmt: skip
            elif verb == "shift":
                if float(np.array(ur_left.rtde_receive.getActualTCPForce())[:3] @ n) > SHIFT_MAX_LOAD_N:
                    note = f"refused: load above {SHIFT_MAX_LOAD_N:.0f} N, go up first"
                else:
                    dx, dy = (float(np.clip(a / 1000, -MAX_SHIFT_M, MAX_SHIFT_M)) for a in args[:2])
                    tips = np.array(here)
                    tips[:3, 3] += hx * dx + hy * dy
                    why, peak = _guarded(ur_left, tcp.flange(tips), MAX_N, trace)
            elif verb in ("tilt", "level"):
                tip = tip_of(here)
                if verb == "tilt":
                    ax, ay = (float(np.clip(a, -MAX_TILT_DEG, MAX_TILT_DEG)) for a in args[:2])
                    rot = Rotation.from_rotvec(np.radians(ax) * hx + np.radians(ay) * hy).as_matrix() @ here[:3, :3]
                else:
                    rot = np.array(start)[:3, :3]
                tips = np.eye(4)
                tips[:3, :3] = rot
                tips[:3, 3] = tip - rot @ lever
                why, peak = _guarded(ur_left, tcp.flange(tips), MAX_N, trace)
            elif verb == "zero":
                if float(np.linalg.norm(ur_left.rtde_receive.getActualTCPForce()[:3])) > 8.0:
                    note = "refused: in contact"
                else:
                    ur_left.rtde_control.zeroFtSensor()
                    time.sleep(0.3)
            elif verb == "done":
                done = True
            elif verb != "status":
                note = f"unknown command {verb}"
        except (IndexError, ValueError) as error:
            note = f"error: {error!r}"
        time.sleep(0.3)
        report(cid, verb, why, peak, note, a0, k0, t0, r0)
