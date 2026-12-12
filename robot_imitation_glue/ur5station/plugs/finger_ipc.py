"""
CRAP fingertip over airo-ipc: one process owns the serial port and publishes the latest FingerFrame on shared memory.

    python -m robot_imitation_glue.ur5station.plugs.finger_ipc publish [--source /dev/ttyACM0 | capture dir | raw dump]
    python -m robot_imitation_glue.ur5station.plugs.finger_ipc rerun

The board's reader (finger_source.iter_samples) lives in the CRAP firmware repo's tools/ (CRAP_FINGER_TOOLS). Its
camera path is IP-sensitive: use it, do not copy it here. Microphone audio is a ring buffer with a running sample count,
so a reader that polls slower than the blocks arrive loses nothing.
"""

import argparse
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from airo_ipc.cyclone_shm.idl_shared_memory.base_idl import BaseIdl
from airo_ipc.cyclone_shm.patterns.sm_reader import SMReader, WaitingForFirstMessageException
from airo_ipc.cyclone_shm.patterns.sm_writer import SMWriter
from cyclonedds.domain import DomainParticipant

FINGER_TOOLS = Path(os.environ.get("CRAP_FINGER_TOOLS", "~/crap_finger/tools")).expanduser()
TOPIC = "crap_finger"
BASES = ("100k", "10k", "1k", "100")
MIC_RING = 32000  # 2 s at 16 kHz
CAMERA_SHAPE = (320, 320)
PUBLISH_HZ = 60


@dataclass
class FingerFrame(BaseIdl):
    time: np.ndarray  # (1,) float64, host time of the newest sample
    matrix: np.ndarray  # (4, 4, 4) uint16 raw ADC, one 4x4 per base in BASES
    matrix_time: np.ndarray  # (4,) float64
    tof_mm: np.ndarray  # (8, 8) float32
    tof_time: np.ndarray  # (1,)
    camera: np.ndarray  # (320, 320) uint8
    camera_time: np.ndarray  # (1,)
    mic: np.ndarray  # (2, MIC_RING) int16, left/right; sample n is at n % MIC_RING
    mic_count: np.ndarray  # (1,) int64, samples written so far
    mic_rate: np.ndarray  # (1,) int64
    mic_time: np.ndarray  # (1,), host time of the newest mic block

    @staticmethod
    def empty():
        return FingerFrame(
            time=np.zeros(1), matrix=np.zeros((len(BASES), 4, 4), np.uint16), matrix_time=np.zeros(len(BASES)),
            tof_mm=np.full((8, 8), np.nan, np.float32), tof_time=np.zeros(1),
            camera=np.zeros(CAMERA_SHAPE, np.uint8), camera_time=np.zeros(1),
            mic=np.zeros((2, MIC_RING), np.int16), mic_count=np.zeros(1, np.int64), mic_rate=np.zeros(1, np.int64),
            mic_time=np.zeros(1),
        )  # fmt: skip

    def copy(self):
        return FingerFrame(**{name: getattr(self, name).copy() for name, *_ in self.get_fields()})

    def add(self, sample):
        """Fold one finger_source Sample into the frame."""
        t = sample.host_time
        if sample.kind == "matrix" and sample.base in BASES:
            i = BASES.index(sample.base)
            taxels = sample.taxels if hasattr(sample, "taxels") else sample.values  # MatrixSample.taxels since PR #4
            self.matrix[i], self.matrix_time[i] = taxels, t
        elif sample.kind == "mic":
            block = np.stack([sample.left, sample.right])
            start = int(self.mic_count[0])
            idx = (start + np.arange(block.shape[1])) % MIC_RING
            self.mic[:, idx] = block
            self.mic_count[0] = start + block.shape[1]
            self.mic_rate[0], self.mic_time[0] = sample.sample_rate, t
        elif sample.kind == "tof":
            self.tof_mm[:], self.tof_time[0] = sample.depth_mm, t
        elif sample.kind == "camera" and sample.image.shape == CAMERA_SHAPE:
            self.camera[:], self.camera_time[0] = sample.image, t
        else:
            return
        self.time[0] = max(self.time[0], t)


def mic_since(frame, count):
    """(new samples (2, n), new count): the audio written after sample `count` (at most one ring)."""
    end = int(frame.mic_count[0])
    start = max(count, end - MIC_RING)
    return frame.mic[:, np.arange(start, end) % MIC_RING], end


def iter_samples(source, **kwargs):
    sys.path.insert(0, str(FINGER_TOOLS))
    from finger_source import iter_samples as finger_samples  # ty: ignore[import-not-found]

    return finger_samples(source, **kwargs)


def debayer():
    """finger_source.debayer (raw (320, 320) uint8 -> (H, W, 3) RGB), or None with older finger tools."""
    sys.path.insert(0, str(FINGER_TOOLS))
    try:
        from finger_source import debayer as finger_debayer  # ty: ignore[import-not-found]
    except ImportError:
        return None
    return finger_debayer


def publish(source="/dev/ttyACM0", rate_hz=PUBLISH_HZ, stop=None, **kwargs):
    """Read the finger in a thread and publish the latest FingerFrame at `rate_hz` until `stop` is set."""
    stop = stop or threading.Event()
    frame, lock, errors = FingerFrame.empty(), threading.Lock(), []

    def read():
        try:
            for sample in iter_samples(source, stop=stop, **kwargs):
                with lock:
                    frame.add(sample)
        except Exception as error:  # noqa: BLE001  reported by the publish loop
            errors.append(error)
        stop.set()

    writer = SMWriter(DomainParticipant(), TOPIC, FingerFrame.empty())
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    while not stop.is_set():
        with lock:
            snapshot = frame.copy()
        writer(snapshot)
        time.sleep(1 / rate_hz)
    reader.join(timeout=2)
    if errors:
        raise errors[0]


class FingerReader:
    """Latest FingerFrame from a running publisher (None before its first frame). A restarted publisher (fingertip
    re-plugged) is never seen by the old subscription, so a stream that stops advancing for REATTACH_S subscribes
    again (tested 2026-12-12). SMReader() blocks until a publisher exists, so it is made in a thread: latest() is None
    until then and never blocks."""

    REATTACH_S = 3.0

    def __init__(self):
        self._participant = DomainParticipant()
        self._lock = threading.Lock()
        self._reader, self._attaching = None, False
        self._newest, self._advanced = 0.0, time.time()
        self._attach()

    def _attach(self):
        if self._attaching:
            return
        self._reader, self._attaching = None, True

        def make():
            try:
                reader = SMReader(self._participant, TOPIC, FingerFrame.empty())
            except Exception:  # noqa: BLE001  a publisher restarting under us (its shared memory gone): later again
                reader = None
            with self._lock:
                self._reader, self._attaching = reader, False
                self._newest, self._advanced = 0.0, time.time()

        threading.Thread(target=make, daemon=True, name="finger subscribe").start()

    def latest(self):
        with self._lock:
            if self._reader is None:
                if not self._attaching and time.time() - self._advanced > self.REATTACH_S:
                    self._attach()
                return None
            try:
                frame = FingerFrame.copy(self._reader())
            except WaitingForFirstMessageException:
                frame = None
            except Exception:  # noqa: BLE001  shared memory of a dead publisher: no data, subscribe again below
                frame = None
            now = time.time()
            if frame is not None and float(frame.time[0]) > self._newest:
                self._newest, self._advanced = float(frame.time[0]), now
            elif now - self._advanced > self.REATTACH_S:
                self._attach()
                return None
            return frame

    def fresh(self, max_age_s=1.0):
        """True when the newest frame is younger than max_age_s (the fingertip streams)."""
        frame = self.latest()
        return frame is not None and time.time() - float(frame.time[0]) < max_age_s


def pressure_grid(matrix, low, high, tile=96):
    """The bases as 2x2 labelled colour tiles, each scaled to the range seen so far for that base."""
    tiles = []
    for base, values, lo, hi in zip(BASES, matrix, low, high):
        scaled = np.clip((values.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
        image = cv2.applyColorMap(cv2.resize(scaled, (tile, tile), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_VIRIDIS)
        cv2.putText(image, base, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(image)
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def log_to_rerun(rate_hz=30):
    """Subscriber: the finger streams in the Rerun viewer, on the shared "time" timeline of the volvo_demo app."""
    from robot_imitation_glue.ur5station.plugs import dashboard

    rr = dashboard.start()
    rr.log("finger/pressure/mean", rr.SeriesLines(names=list(BASES)), static=True)
    rr.log("finger/mic/rms", rr.SeriesLines(names=["left", "right"]), static=True)
    reader = FingerReader()
    to_rgb = debayer()
    low, high = np.full(len(BASES), np.inf), np.full(len(BASES), -np.inf)
    seen = {"matrix": np.zeros(len(BASES)), "tof": 0.0, "camera": 0.0}
    mic_count = None
    while True:
        frame = reader.latest()
        if frame is None:
            time.sleep(0.1)
            continue
        if (frame.matrix_time > seen["matrix"]).any():
            for i, base in enumerate(BASES):
                if frame.matrix_time[i] > seen["matrix"][i]:
                    rr.set_time("time", timestamp=frame.matrix_time[i])
                    rr.log(f"finger/matrix/{base}/taxels", rr.Scalars(frame.matrix[i].ravel().astype(np.float64)))
            seen["matrix"] = frame.matrix_time.copy()
            low = np.minimum(low, frame.matrix.reshape(len(BASES), -1).min(1))
            high = np.maximum(high, frame.matrix.reshape(len(BASES), -1).max(1))
            rr.set_time("time", timestamp=frame.matrix_time.max())
            rr.log("finger/pressure/grid", rr.Image(pressure_grid(frame.matrix, low, high), color_model="BGR"))
            rr.log("finger/pressure/mean", rr.Scalars(frame.matrix.reshape(len(BASES), -1).mean(1).astype(np.float64)))
        if frame.tof_time[0] > seen["tof"]:
            seen["tof"] = frame.tof_time[0]
            rr.set_time("time", timestamp=seen["tof"])
            rr.log("finger/tof/depth", rr.DepthImage(np.nan_to_num(frame.tof_mm), meter=1000.0))
            centre = frame.tof_mm[3:5, 3:5]
            rr.log("finger/tof/distance", rr.Scalars([float(np.nanmean(centre)) if np.isfinite(centre).any() else 0.0]))
        if frame.camera_time[0] > seen["camera"]:
            seen["camera"] = frame.camera_time[0]
            rr.set_time("time", timestamp=seen["camera"])
            image = to_rgb(frame.camera) if to_rgb is not None else frame.camera
            rr.log("finger/camera/image", rr.Image(image))
        if mic_count is None:
            mic_count = int(frame.mic_count[0])
        audio, mic_count = mic_since(frame, mic_count)
        if audio.shape[1]:
            rr.set_time("time", timestamp=frame.mic_time[0])
            rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2, axis=1))
            rr.log("finger/mic/rms", rr.Scalars(rms))
        time.sleep(1 / rate_hz)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["publish", "rerun"])
    parser.add_argument("--source", default="/dev/ttyACM0", help="serial port, capture dir or raw dump")
    parser.add_argument("--loop", action="store_true", help="replay: loop the capture")
    parser.add_argument("--record", help="live: also dump the raw stream to this file")
    args = parser.parse_args()
    try:
        if args.command == "publish":
            replay = not args.source.startswith("/dev/")
            publish(args.source, loop=args.loop, **({} if replay else {"record": args.record}))
        else:
            log_to_rerun()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
