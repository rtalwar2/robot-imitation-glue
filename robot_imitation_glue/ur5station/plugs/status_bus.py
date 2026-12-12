"""
The web dashboard bridge (--dashboard): forwards what the Rerun dashboard already broadcasts (phases, images, hold
votes, TCP/force) as HTTP POSTs to the local demo_dashboard server.

Everything runs through one queue + daemon sender thread with a short timeout and a drop-when-full policy: a
stopped or slow dashboard can never slow the control loop down or take a run over an e-stop.

    status_bus.attach(port=8088)   # spawns the server if needed, then registers the dashboard listeners
    status_bus.emit("meta", ...)   # run identity once the stamp exists
    status_bus.finish()            # in main()'s finally
"""

import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

import cv2
import requests

from robot_imitation_glue.ur5station.plugs import dashboard

TIMEOUT_S = 1.0  # per POST: slow dashboard -> drop, never block
STATE_HZ = 4.0  # TCP/force throttle (the server also uses these as the run's heartbeat)
IMAGE_JPEG = [cv2.IMWRITE_JPEG_QUALITY, 82]

_port = None
_q: queue.Queue | None = None
_last_state = 0.0
_errors = {"consecutive": 0}


def health(port):
    try:
        return requests.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200
    except requests.RequestException:
        return False


def _repo_root():
    return Path(__file__).resolve().parents[3]  # <repo>/robot_imitation_glue/ur5station/plugs/this file


def _spawn(port):
    """Start the dashboard server from THIS checkout, detached (same pattern as rerun's spawn)."""
    repo = _repo_root()
    log = repo / "outputs" / "plugs" / "demo_dashboard.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as handle:
        subprocess.Popen(
            [sys.executable, "-m", "robot_imitation_glue.demo_dashboard.serve", "--port", str(port)],
            stdout=handle,
            stderr=subprocess.STDOUT,
            cwd=repo,
            start_new_session=True,
        )


def _send_loop():
    session = requests.Session()
    url = f"http://127.0.0.1:{_port}"
    while True:
        kind, payload = _q.get()
        try:
            if kind == "event":
                session.post(url + "/bus/event", json=payload, timeout=TIMEOUT_S)
            else:
                session.post(url + f"/bus/image?entity={quote(payload[0])}", data=payload[1], timeout=TIMEOUT_S)
            _errors["consecutive"] = 0
        except Exception:  # noqa: BLE001  the dashboard is never a reason to disturb the run
            _errors["consecutive"] += 1
            if _errors["consecutive"] in (1, 30):
                print(f"[dashboard] not reachable ({_errors['consecutive']} POSTs dropped), continuing without it")


def attach(port=8088, spawn=True, wait_s=25.0):
    """Make the demo talk to the dashboard: server up (spawned if needed), then every dashboard hook POSTs there."""
    global _port, _q
    if _port is not None:
        return True
    if spawn and not health(port):
        _spawn(port)
        t0 = time.time()
        while time.time() - t0 < wait_s and not health(port):
            time.sleep(0.3)
    if not health(port):
        print(f"[dashboard] no server on port {port}, run continues without it")
        return False
    _port, _q = port, queue.Queue(maxsize=512)
    threading.Thread(target=_send_loop, daemon=True, name="dashboard bridge").start()
    dashboard.phase_listeners.append(lambda t, name, detail: emit({"kind": "phase", "t": t, "name": name, "detail": detail}))
    dashboard.image_listeners.append(_image)
    dashboard.vote_listeners.append(_vote)
    dashboard.state_listeners.append(_state)
    print(f"[dashboard] http://localhost:{port}")
    return True


def emit(ev):
    """Fire-and-forget: drop on a full queue (a 512-deep backlog of 0.2 s POSTs is already a broken dashboard)."""
    if _q is not None:
        ev.setdefault("t", time.time())
        try:
            _q.put_nowait(("event", ev))
        except queue.Full:
            pass


def active():
    return _port is not None


def finish():
    """Marks the run over (main()'s finally); ok only on a clean return, and gives the queue a moment to drain."""
    if _q is not None:
        kind, error, _ = sys.exc_info()
        ok = kind is None or (kind is SystemExit and getattr(error, "code", 1) in (None, 0))
        ev = {"kind": "run_end", "ok": ok}
        if not ok and kind is not None:  # the SystemExit text is written for the operator; anything else is a crash
            ev["reason"] = (str(error) if kind is SystemExit else f"crashed: {kind.__name__}: {error}") or kind.__name__
        emit(ev)
        for _ in range(20):
            time.sleep(0.1)
            if _q.empty():
                break


def _image(entity, bgr):
    if _q is None:
        return
    ok, buf = cv2.imencode(".jpg", bgr, IMAGE_JPEG)
    if not ok:
        return
    try:
        _q.put_nowait(("image", (entity, buf.tobytes())))
    except queue.Full:
        pass


def _vote(held, votes, taxel_change, mic_rms, crop, taxel_thr, mic_thr):
    emit(
        {
            "kind": "votes",
            "held": None if held is None else bool(held),
            "votes": {k: bool(v) for k, v in votes.items()},
            "taxel_change": None if taxel_change is None else float(taxel_change),
            "mic_rms": None if mic_rms is None else float(mic_rms),
            "taxel_threshold": float(taxel_thr),
            "mic_threshold": float(mic_thr),
        }
    )
    if crop is not None:
        _image("hold/crop", crop)


def _state(t, tcp_xyz, force_xyz):
    global _last_state
    if t - _last_state < 1 / STATE_HZ:
        return
    _last_state = t
    emit({"kind": "state", "t": t, "tcp": [round(float(v), 4) for v in tcp_xyz],
          "force": [round(float(v), 2) for v in force_xyz]})  # fmt: skip
