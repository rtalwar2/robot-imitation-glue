"""
Public demo dashboard: one web page with everything a visitor needs: the wrist camera, the fingertip sensors
(taxels, ToF, camera, two microphone spectrograms), the step tracker and the sensor votes that drive decisions.

    python -m robot_imitation_glue.demo_dashboard.serve [--port 8088] [--host 127.0.0.1] [--mock]

The fingertip comes from the running `finger_ipc publish` (read-only airo-ipc subscription, exactly what
`finger_ipc rerun` does). The run itself arrives as HTTP POSTs from the demo's status_bus (--dashboard).
Nothing here talks to the robot; Rerun stays the engineering view. `--mock` rehearses the page without hardware.
"""

import argparse
import asyncio
import json
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from robot_imitation_glue.demo_dashboard import spectrogram

HERE = Path(__file__).parent
TICK_S = 0.1  # sensor numbers to the page
RENDER_S = 0.25  # fingertip images and spectrograms
SPEC_WIN = 1.0  # seconds of audio in a spectrogram strip
TOF_FULL_SCALE_M = 0.30  # fixed depth colour scale so the 8x8 grid does not flicker
STALE_S = 1.0  # older than this and a panel says "no signal" (same rule as hold_fusion)
RUN_LOST_S = 20.0  # a "running" demo that stopped posting state events for this long is gone
POLL_S = 0.005  # the feed loop's nap: without it the thread spins a whole core on an unchanged frame
REATTACH_S = 3.0  # no new fingertip frame for this long: "no signal" (the FingerReader re-subscribes by itself)


class Store:
    """The single shared state: named JPEGs, the run state machine, the latest votes, and the SSE fan-out."""

    def __init__(self):
        self.lock = threading.Lock()
        self.images: dict[str, tuple[bytes, float]] = {}
        self.log: deque[dict] = deque(maxlen=400)
        self.states: deque[dict] = deque(maxlen=300)  # the last ~75 s of 4 Hz force samples: the chart after a reload
        self.run = {"status": "standby"}
        self.votes = None
        self.sensors = {"alive": False}
        self.last_bus = 0.0
        self.subs: list[asyncio.Queue] = []
        self.loop = None  # the uvicorn loop, captured at startup (threads publish through it)

    def publish(self, msg):
        if self.loop is None:
            return
        data = json.dumps(msg, default=float)
        asyncio.run_coroutine_threadsafe(self._fanout(data), self.loop)

    async def _fanout(self, data):
        for q in list(self.subs):
            try:
                q.put_nowait(data)  # a stalled viewer drops messages, it must not block the others
            except asyncio.QueueFull:
                pass

    def image(self, name, jpeg, ts=None):
        ts = time.time() if ts is None else ts
        with self.lock:
            self.images[name] = (jpeg, ts)
        self.publish({"kind": "img", "name": name, "ts": ts})

    def bus_event(self, ev):
        kind = ev.get("kind")
        now = time.time()
        snaps = []
        with self.lock:
            self.last_bus = now
            if kind == "heartbeat":  # demo_loop between runs: alive, nothing to show
                return
            if kind == "state":  # 4 Hz force samples are chart fodder, not demo history
                self.states.append(ev)
            else:
                self.log.append(ev)
            if kind == "meta":
                self.run = {"status": "running", "since": ev.get("t", now), **{k: v for k, v in ev.items() if k != "kind"}}
            elif kind == "run_end":
                self.run = {**self.run, "status": "done" if ev.get("ok", True) else "stopped", "until": ev.get("t", now)}
            elif kind == "run_lost":
                self.run = {**self.run, "status": "stopped", "until": now}
            elif self.run.get("status") == "standby":
                self.run = {"status": "running", "since": ev.get("t", now)}  # events without meta (another entry point)
            if kind == "votes":
                self.votes = ev
                # freeze the live touch and hearing pictures the instant the hold vote comes in
                for name, snap in (("pressure", "hold_taxels"), ("spec_left", "hold_spec_left"), ("spec_right", "hold_spec_right")):
                    if name in self.images:
                        self.images[snap] = (self.images[name][0], now)
                        snaps.append(snap)
        self.publish({"kind": "bus", "ev": ev})
        for snap in snaps:
            self.publish({"kind": "img", "name": snap, "ts": now})

    def watch(self):
        """Serve-side heartbeat check for the running state (called from the finger feed loop)."""
        with self.lock:
            running = self.run.get("status") == "running" and self.last_bus > 0 and time.time() - self.last_bus > RUN_LOST_S
        if running:
            self.bus_event({"kind": "run_lost", "t": time.time()})

    def snapshot(self):
        with self.lock:
            return {
                "run": self.run,
                "votes": self.votes,
                "sensors": self.sensors,
                "images": {name: round(ts, 1) for name, (_, ts) in self.images.items()},
                "log": list(self.log)[-80:],
                "states": list(self.states),
            }


STORE = Store()


def _jpeg(bgr, quality=82):
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


BASES = ("100k", "10k", "1k", "100")  # taxel ranges, same order as finger_ipc.BASES


def pressure_row(matrix, low, high, tile=128, gap=8):
    """The four bases side by side in ONE row (the kiosk panel is wide; Rerun keeps its 2x2 grid).

    Tile maths identical to finger_ipc.pressure_grid, only the layout differs."""
    tiles = []
    for base, values, lo, hi in zip(BASES, matrix, low, high):
        scaled = np.clip((values.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
        img = cv2.applyColorMap(cv2.resize(scaled, (tile, tile), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_VIRIDIS)
        cv2.putText(img, base, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(img)
    sep = np.full((tile, gap, 3), (34, 25, 23), np.uint8)  # panel-coloured divider between the bases
    return np.hstack([t for tile_img in tiles for t in (tile_img, sep)][:-1])


def tof_image(tof_mm):
    """The 8x8 depth grid as a fixed-scale colour image (invalid pixels stay dark)."""
    d = np.where(np.isfinite(tof_mm), tof_mm, 0.0).astype(np.float32)
    img = cv2.applyColorMap((np.clip(d / (TOF_FULL_SCALE_M * 1000.0), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[d <= 0] = (24, 20, 20)
    return cv2.resize(img, (240, 240), interpolation=cv2.INTER_NEAREST)


class FingerFeed(threading.Thread):
    """Reads the fingertip stream and renders the kiosk images + the 10 Hz sensor tick (mock data with --mock)."""

    def __init__(self, store):
        super().__init__(daemon=True, name="finger feed")
        self.store = store

    def run(self):
        import os

        os.environ.setdefault("CRAP_FINGER_TOOLS", "~/crap_finger/tools")
        try:
            self._loop(os.environ.get("DEMO_DASHBOARD_MOCK") == "1")
        except Exception as error:  # noqa: BLE001  the page must say why the sensor tiles froze
            self.store.publish({"kind": "feed_error", "error": f"{type(error).__name__}: {error}"})
            raise

    def _loop(self, mock_mode):
        from robot_imitation_glue.ur5station.plugs import finger_ipc

        if mock_mode:
            from robot_imitation_glue.demo_dashboard import mock

            reader = mock.MockFinger()
        else:
            reader = finger_ipc.FingerReader()  # ONCE: None until the publisher's first frame, re-subscribes itself
        mic_since = finger_ipc.mic_since
        to_rgb = finger_ipc.debayer()  # None with older finger tools: the camera tile stays grayscale
        ring_n = finger_ipc.MIC_RING
        low, high = np.full(len(finger_ipc.BASES), np.inf), np.full(len(finger_ipc.BASES), -np.inf)
        seen = {"matrix": np.zeros(len(finger_ipc.BASES)), "tof": 0.0, "camera": 0.0}
        ring = np.zeros((2, finger_ipc.MIC_RING), np.float64)
        count = None
        cap = spectrogram.Rolling(decay=0.35)
        rms_hist: deque[tuple[float, float]] = deque(maxlen=125)  # 5 s of ~25 Hz renders: the mic "quiet" baseline
        last = {"render": 0.0, "spec": 0.0, "tick": 0.0}
        newest, fresh, told = 0.0, time.time(), 0.0  # newest frame stamp, when it last advanced, last "no signal"
        while True:
            time.sleep(POLL_S)
            self.store.watch()
            frame = reader.latest()
            now = time.time()
            if frame is not None and float(frame.time[0]) != newest:
                if float(frame.time[0]) < newest or now - fresh > REATTACH_S:
                    # a new publisher run (its stamps went back) or the stream resumed after a gap: the audio count
                    # restarts with it. The reader stays: it re-subscribed by itself.
                    count = None
                    seen = {"matrix": np.zeros(len(finger_ipc.BASES)), "tof": 0.0, "camera": 0.0}
                newest, fresh = float(frame.time[0]), now
            elif not mock_mode and now - fresh > REATTACH_S:
                # the publisher died or was restarted (fingertip re-plugged): say "no signal" every REATTACH_S. Never a
                # new FingerReader here: one per stall piled up blocked attaches whose fd exhaustion unlinked the
                # publisher's shared memory (2026-12-14).
                if now - told > REATTACH_S:
                    note = "waiting for fingertip publisher"
                    self.store.sensors = {**self.store.sensors, "alive": False, "t": now, "note": note}
                    self.store.publish({"kind": "sensor", "s": self.store.sensors})
                    told = now
                continue
            if frame is None:
                continue
            # newest audio -> the float ring (mic_since never loses samples: ring + running count, as in finger_ipc)
            if count is None:
                count = max(0, int(frame.mic_count[0]) - ring_n)
            new, count = mic_since(frame, count)
            if new.shape[1]:
                n = new.shape[1]
                idx = (count - n + np.arange(n)) % ring_n
                ring[:, idx] = new
            if (frame.matrix_time > seen["matrix"]).any() and now - last["render"] > RENDER_S:
                seen["matrix"] = frame.matrix_time.copy()
                low = np.minimum(low, frame.matrix.reshape(len(low), -1).min(1))
                high = np.maximum(high, frame.matrix.reshape(len(high), -1).max(1))  # same running scale as finger_ipc rerun
                self.store.image("pressure", _jpeg(pressure_row(frame.matrix, low, high)))  # fmt: skip
                last["render"] = now
            if frame.tof_time[0] > seen["tof"]:
                seen["tof"] = float(frame.tof_time[0])
                self.store.image("tof", _jpeg(tof_image(frame.tof_mm)))
            if frame.camera_time[0] > seen["camera"]:
                seen["camera"] = float(frame.camera_time[0])
                img = to_rgb(frame.camera) if to_rgb is not None else frame.camera
                self.store.image("finger_cam", _jpeg(img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)))
            if now - last["spec"] > RENDER_S:
                last["spec"] = now
                win = int(SPEC_WIN * int(frame.mic_rate[0] or 16000))
                cols = np.arange(count - win, count) % ring_n
                for name, channel in (("spec_left", 0), ("spec_right", 1)):
                    db = spectrogram.power_db(ring[channel, cols])
                    if db is not None:
                        self.store.image(name, _jpeg(spectrogram.image(db, max_db=cap.update(float(db.max()) if db.size else 0.0))))
            if now - last["tick"] > TICK_S:
                last["tick"] = now
                rate = int(frame.mic_rate[0] or 16000)
                w = max(1, rate // 50)
                cols = np.arange(count - w, count) % ring_n
                audio = ring[:, cols]
                rms = float(np.sqrt(np.mean(audio**2))) if audio.shape[1] else 0.0
                rms_hist.append((now, rms))
                baseline = float(np.median([r for _, r in rms_hist])) if len(rms_hist) > 20 else None
                centre = frame.tof_mm[3:5, 3:5]
                self.store.sensors = {
                    "alive": now - float(frame.time[0]) < STALE_S,
                    "t": now,
                    "age": {
                        "matrix": [round(now - float(t), 2) for t in frame.matrix_time],
                        "tof": round(now - float(frame.tof_time[0]), 2),
                        "camera": round(now - float(frame.camera_time[0]), 2),
                        "mic": round(now - float(frame.mic_time[0]), 2),
                    },
                    "mic_rms": round(rms, 1),
                    "mic_baseline": None if baseline is None else round(baseline, 1),
                    "mic_ratio": None if not baseline else round(rms / baseline, 2),
                    "taxel_mean": [round(float(m.mean()), 1) for m in frame.matrix],
                    "taxel_base0_max": int(frame.matrix[0].max()),
                    "tof_mm": None if not np.isfinite(centre).any() else round(float(np.nanmean(centre)), 1),
                    "mock": mock_mode,
                }
                self.store.publish({"kind": "sensor", "s": self.store.sensors})


@asynccontextmanager
async def _lifespan(_app):
    STORE.loop = asyncio.get_running_loop()  # threads publish to the SSE clients through it
    yield


app = FastAPI(title="volvo demo dashboard", lifespan=_lifespan)


class StaticNoCache(StaticFiles):
    """The kiosk firefox caches heuristically when Cache-Control is missing, so a deployed layout stayed stale on
    screen (2026-12-15). no-cache lets it serve its copy but forces a revalidation every load."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["cache-control"] = "no-cache"
        return response


@app.get("/")
async def index():
    return FileResponse(HERE / "static" / "index.html", headers={"cache-control": "no-cache"})


app.mount("/static", StaticNoCache(directory=HERE / "static"), name="static")


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/api/snapshot")
async def snapshot():
    return Response(json.dumps(STORE.snapshot(), default=float), media_type="application/json")


@app.get("/img/{name}")
async def img(name: str):
    with STORE.lock:
        found = STORE.images.get(name)
    if found is None:
        return Response(status_code=404)
    return Response(found[0], media_type="image/jpeg", headers={"cache-control": "no-store"})


@app.post("/bus/event")
async def bus_event(request: Request):
    try:
        ev = await request.json()
    except Exception:  # noqa: BLE001  a malformed event must never hurt the sender
        return JSONResponse({"ok": False}, status_code=400)
    ev.setdefault("t", time.time())
    STORE.bus_event(ev)
    return {"ok": True}


@app.post("/bus/image")
async def bus_image(request: Request, entity: str = "misc"):
    data = await request.body()
    if data:
        STORE.image(entity.replace("/", "_"), data)
    return {"ok": True}


async def _sse(q: asyncio.Queue):
    snap = json.dumps({"kind": "snapshot", "state": STORE.snapshot()}, default=float)
    yield f"data: {snap}\n\n"
    try:
        while True:
            try:
                data = await asyncio.wait_for(q.get(), timeout=15.0)
            except asyncio.TimeoutError:
                data = json.dumps({"kind": "ping", "t": time.time()})
            yield f"data: {data}\n\n"
    finally:
        if q in STORE.subs:
            STORE.subs.remove(q)


@app.get("/api/events")
async def events():
    q: asyncio.Queue = asyncio.Queue(maxsize=512)
    STORE.subs.append(q)
    return StreamingResponse(_sse(q), media_type="text/event-stream", headers={"cache-control": "no-cache"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 to open it to the LAN)")
    parser.add_argument("--mock", action="store_true", help="synthetic finger + scripted run (rehearse without hardware)")
    args = parser.parse_args()
    if args.mock:
        import os

        os.environ["DEMO_DASHBOARD_MOCK"] = "1"
        from robot_imitation_glue.demo_dashboard import mock

        mock.MockRun(STORE).start()
    FingerFeed(STORE).start()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
