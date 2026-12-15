"""The 2026-12-14 fingertip outage, offline: readers that hit EMFILE must not unlink the writer's shared memory.

Everything runs on unique fake topics (fixtest_<pid>_<hex>), never on the live "crap_finger" topic, and every
RLIMIT_NOFILE change happens in a child process. Both read paths are tested: the stock airo-ipc SMReader and the fixed
copy the demo uses (plugs/airo_ipc_sm_reader.py, or $AIRO_IPC_FIX_FILE). The stock cases are strict
xfails: they reproduce the bug, and turn into failures (remove the mark) once the fix lands in the submodule.
"""

import atexit
import glob
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from multiprocessing import resource_tracker
from pathlib import Path

import numpy as np
import pytest
from airo_ipc.cyclone_shm.patterns import sm_reader as stock_sm_reader
from airo_ipc.cyclone_shm.patterns.sm_writer import SMBufferWriteField, SMWriter
from cyclonedds.domain import DomainParticipant

from robot_imitation_glue.ur5station.plugs import finger_ipc

SHM = Path("/dev/shm")
REPO = Path(__file__).resolve().parents[1]
FIX_FILE = Path(os.environ.get("AIRO_IPC_FIX_FILE", REPO / "robot_imitation_glue/ur5station/plugs/airo_ipc_sm_reader.py"))
PREFIX = f"fixtest_{os.getpid()}_"
STOCK_BUG = "stock airo-ipc: SharedMemory.__init__ unlinks on a failed mmap and partial attaches leak fds"

pytestmark = pytest.mark.skipif(not SHM.is_dir(), reason="needs POSIX shared memory in /dev/shm")
IMPLS = [
    pytest.param("stock", marks=pytest.mark.xfail(strict=True, reason=STOCK_BUG)),
    pytest.param("fix", marks=pytest.mark.skipif(not FIX_FILE.exists(), reason=f"no {FIX_FILE}")),
]


def _fix_module():
    spec = importlib.util.spec_from_file_location("airo_ipc_fix_sm_reader", FIX_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _topic():
    return PREFIX + uuid.uuid4().hex[:8]


def _names(topic):
    return [f"{topic}.{name}.buffer_{i}" for name, *_ in finger_ipc.FingerFrame.empty().get_fields() for i in range(3)]


def _fds():
    return len(os.listdir("/proc/self/fd"))


@pytest.fixture(scope="module", autouse=True)
def _sweep_shm():
    yield
    for path in glob.glob(str(SHM / (PREFIX + "*"))):  # only this run's fake topics
        os.unlink(path)


def _drop_fields(fields, forgotten=()):
    """Close a test writer's segments and unlink the ones still there, without atexit/resource_tracker noise."""
    for field in fields:
        atexit.unregister(field.stop)
        field.shared_array = np.empty(0)
        field.shm.close()
        if (SHM / field.shm.name).exists():
            field.shm.unlink()
        elif field.shm.name not in forgotten:
            resource_tracker.unregister("/" + field.shm.name, "shared_memory")


def _writer_fields(writer):
    return [field for buffer in writer.buffers for field in buffer.values()]


class Feeder:
    """An SMWriter on a fake topic publishing FingerFrames with an advancing stamp (pause() stalls it)."""

    def __init__(self, topic):
        self.writer = SMWriter(DomainParticipant(), topic, finger_ipc.FingerFrame.empty())
        self.running, self.done = threading.Event(), threading.Event()
        self.running.set()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        frame = finger_ipc.FingerFrame.empty()
        while not self.done.is_set():
            if self.running.is_set():
                frame.time[0] = time.time()
                self.writer(frame)
            time.sleep(0.02)

    def close(self, forgotten=()):
        self.done.set()
        self.thread.join(timeout=2)
        _drop_fields(_writer_fields(self.writer), forgotten)


def _wait(predicate, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


# ---------------------------------------------------------------- (a) + (b): EMFILE during an attach, in a child

LOAD_CHILD = r"""
import gc, importlib.util, json, os, resource, sys

args = json.loads(sys.argv[1])
if args["fix"]:
    spec = importlib.util.spec_from_file_location("airo_ipc_fix_sm_reader", args["fix"])
    smr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smr)
else:
    from airo_ipc.cyclone_shm.patterns import sm_reader as smr
from robot_imitation_glue.ur5station.plugs.finger_ipc import FingerFrame

from multiprocessing import resource_tracker

resource_tracker.ensure_running()  # its pipe is opened now, not in the middle of the fd arithmetic below
fds = lambda: len(os.listdir("/proc/self/fd"))
reader = smr.SMReader.__new__(smr.SMReader)  # the load path alone: no DDS
reader.topic_name, reader.buffer_template, reader.nr_of_buffers = args["topic"], FingerFrame.empty(), 3
gc.collect()
base = fds()
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (base + 64, hard))
fill = []
try:
    while True:
        fill.append(os.open("/dev/null", os.O_RDONLY))
except OSError:
    pass
for _ in range(args["free"]):
    os.close(fill.pop())  # exactly `free` fds left
error = None
try:
    reader._SMReader__load_shared_memory()
except OSError as e:
    error = [type(e).__name__, e.errno, e.filename]
for fd in fill:
    os.close(fd)
resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
gc.collect()
print(json.dumps({"base": base, "after": fds(), "error": error}))
"""


def _child(script, **args):
    out = subprocess.run([sys.executable, "-c", script, json.dumps(args)], cwd=REPO, capture_output=True, text=True,
                         timeout=120)  # fmt: skip
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.fixture
def segments():
    """A writer's 33 FingerFrame segments on a fake topic (no DDS needed for the load path)."""
    topic = _topic()
    fields = [
        SMBufferWriteField(f"{topic}.{name}.buffer_{i}", shape, dtype, nbytes)
        for name, shape, dtype, nbytes in finger_ipc.FingerFrame.empty().get_fields()
        for i in range(3)
    ]
    yield topic
    _drop_fields(fields)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("free", [1, 11])
def test_emfile_in_an_attach_never_unlinks_the_writers_segments(segments, impl, free):
    """(a) An odd number of free fds makes the reader's mmap (its fd dup) fail with EMFILE after the open succeeded:
    exactly the path that unlinked crap_finger.time.buffer_0 & co. With free=1 that is the very first segment."""
    result = _child(LOAD_CHILD, topic=segments, free=free, fix=str(FIX_FILE) if impl == "fix" else None)
    assert result["error"] is not None and result["error"][1] == 24, result  # EMFILE was really hit
    missing = finger_ipc.missing_shm(_names(segments))
    assert missing == [], f"{impl}: the failed attach unlinked the writer's {missing} ({result})"


@pytest.mark.parametrize("impl", IMPLS)
def test_failed_attach_leaks_no_fds(segments, impl):
    """(b) The fields attached before the failure are closed again: the fd count returns to where it was."""
    result = _child(LOAD_CHILD, topic=segments, free=11, fix=str(FIX_FILE) if impl == "fix" else None)
    assert result["error"] is not None and result["error"][1] == 24, result
    assert result["after"] == result["base"], f"{impl}: {result['after'] - result['base']} fds leaked ({result})"


STACKED_CHILD = r"""
import gc, importlib.util, json, os, resource, sys, threading, time

args = json.loads(sys.argv[1])
if args["fix"]:
    spec = importlib.util.spec_from_file_location("airo_ipc_fix_sm_reader", args["fix"])
    smr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smr)
else:
    from airo_ipc.cyclone_shm.patterns import sm_reader as smr
from cyclonedds.domain import DomainParticipant
from robot_imitation_glue.ur5station.plugs.finger_ipc import FingerFrame

from multiprocessing import resource_tracker

resource_tracker.ensure_running()  # its pipe is opened now, not in the middle of the fd arithmetic below
fds = lambda: len(os.listdir("/proc/self/fd"))
dp = DomainParticipant()
gc.collect()
base = fds()
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (base + args["headroom"], hard))
ok, errors, go = [], [], threading.Event()


def attach():
    go.wait()
    try:
        kwargs = {"writer_timeout": 30.0} if args["fix"] else {}
        ok.append(smr.SMReader(dp, args["topic"], FingerFrame.empty(), **kwargs))
    except Exception as e:
        errors.append([type(e).__name__, getattr(e, "errno", None), getattr(e, "filename", None)])


threads = [threading.Thread(target=attach, daemon=True) for _ in range(args["n"])]
for t in threads:
    t.start()
go.set()  # all at once, like the dashboard's pending readers when the writer appeared
for t in threads:
    t.join(timeout=60)
resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
attached = len(ok)
for reader in ok:
    if hasattr(reader, "close"):
        reader.close()
ok.clear()
gc.collect()
print(json.dumps({"base": base, "after": fds(), "attached": attached, "errors": errors,
                  "hung": sum(t.is_alive() for t in threads)}))
"""


@pytest.mark.parametrize("impl", IMPLS)
def test_stacked_readers_racing_a_live_writer(impl):
    """(a)+(b) end to end over DDS: a live writer, 12 SMReaders attaching at once in a child whose fd limit only fits
    a few of them. Every failure must be EMFILE, no writer name may disappear, and (fix) closing the readers that
    made it returns every fd."""
    topic = _topic()
    feeder = Feeder(topic)
    try:
        time.sleep(0.5)
        result = _child(STACKED_CHILD, topic=topic, n=12, headroom=141, fix=str(FIX_FILE) if impl == "fix" else None)
        missing = finger_ipc.missing_shm(_names(topic))
        assert result["hung"] == 0 and result["errors"], result
        assert all(e[1] == 24 for e in result["errors"]), result
        assert missing == [], f"{impl}: stacked attaches unlinked the writer's {missing} ({result})"
        assert result["after"] == result["base"], f"{impl}: {result['after'] - result['base']} fds leaked ({result})"
    finally:
        feeder.close()


# ---------------------------------------------------------------- (c): FingerReader


def _use(monkeypatch, impl):
    if impl == "fix":
        if not FIX_FILE.exists():
            pytest.skip(f"no {FIX_FILE}")
        monkeypatch.setattr(finger_ipc, "SMReader", _fix_module().SMReader)
    else:
        monkeypatch.setattr(finger_ipc, "SMReader", stock_sm_reader.SMReader)


@pytest.mark.parametrize("impl", ["stock", "fix"])
def test_finger_reader_prints_the_first_failure_of_a_streak_only(monkeypatch, capsys, impl):
    _use(monkeypatch, impl)
    monkeypatch.setattr(finger_ipc.FingerReader, "REATTACH_S", 0.2)
    topic = _topic()
    feeder = Feeder(topic)
    gone = f"{topic}.time.buffer_0"
    (SHM / gone).unlink()  # today's state: the writer lives on, one of its names does not
    reader = finger_ipc.FingerReader(topic)
    try:
        assert _wait(lambda: reader.latest() is None and reader._failures >= 3), reader._failures
        out = capsys.readouterr().out
        lines = [line for line in out.splitlines() if "subscribing to" in line]
        assert len(lines) == 1, out
        assert "FileNotFoundError" in lines[0] and gone in lines[0] and "(segment /" in lines[0], lines[0]
    finally:
        reader.close()
        feeder.close()


def test_failure_streak_rearms_after_a_success(capsys):
    reader = finger_ipc.FingerReader.__new__(finger_ipc.FingerReader)
    reader.topic, reader._failures = "fixtest_unit", 0
    error = FileNotFoundError(2, "No such file or directory", "/fixtest_unit.time.buffer_0")
    reader._note(error)
    reader._note(error)
    reader._note(None)
    reader._note(OSError(24, "Too many open files"))
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3, lines
    assert "FileNotFoundError" in lines[0] and "(segment /fixtest_unit.time.buffer_0)" in lines[0]
    assert "after 2 failed attempt(s)" in lines[1]
    assert "OSError" in lines[2] and "segment" not in lines[2]
    assert reader._failures == 1


@pytest.mark.parametrize("impl", ["stock", "fix"])
def test_finger_reader_close_unmaps_and_stops_resubscribing(monkeypatch, impl):
    _use(monkeypatch, impl)
    monkeypatch.setattr(finger_ipc.FingerReader, "REATTACH_S", 0.3)
    topic = _topic()
    feeder = Feeder(topic)
    reader = finger_ipc.FingerReader(topic)
    try:
        assert _wait(lambda: reader.latest() is not None)
        before = _fds()
        reader.close()
        assert before - _fds() >= 33  # >= one fd per segment unmapped (stock: 2 each)
        feeder.running.clear()  # a stall would normally re-subscribe
        time.sleep(1.0)
        assert reader.latest() is None and reader._reader is None and not reader._attaching
        assert finger_ipc.missing_shm(_names(topic)) == []  # close() never unlinks
    finally:
        reader.close()
        feeder.close()


@pytest.mark.parametrize("impl", ["stock", "fix"])
def test_resubscribing_does_not_pile_up_fds(monkeypatch, impl):
    """Every stall re-subscribes; the old subscription is unmapped first (it used to stay mapped via atexit)."""
    _use(monkeypatch, impl)
    monkeypatch.setattr(finger_ipc.FingerReader, "REATTACH_S", 0.3)
    made, real = [], finger_ipc.SMReader

    def counting(*args, **kwargs):
        made.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(finger_ipc, "SMReader", counting)
    topic = _topic()
    feeder = Feeder(topic)
    reader = finger_ipc.FingerReader(topic)

    def resubscribed(n):
        reader.latest()  # the stall is noticed inside latest()
        return len(made) > n

    try:
        assert _wait(lambda: reader.latest() is not None)
        start = _fds()
        for _ in range(4):
            feeder.running.clear()
            assert _wait(lambda n=len(made): resubscribed(n))
            feeder.running.set()
            assert _wait(lambda: reader.latest() is not None and reader._reader is not None)
        assert _fds() - start < 33, _fds() - start
    finally:
        reader.close()
        feeder.close()


# ---------------------------------------------------------------- (d): the publisher's self-check


def test_missing_shm_names_the_unlinked_segment():
    topic = _topic()
    feeder = Feeder(topic)
    try:
        names = finger_ipc.writer_shm_names(feeder.writer)
        assert sorted(names) == sorted(_names(topic)) and len(names) == 33
        assert finger_ipc.missing_shm(names) == []
        assert finger_ipc.expected_shm_names(object(), topic) == sorted(names)  # the /dev/shm fallback
        (SHM / f"{topic}.tof_mm.buffer_1").unlink()
        assert finger_ipc.missing_shm(names) == [f"{topic}.tof_mm.buffer_1"]
    finally:
        feeder.close()


def test_publisher_exits_when_its_segment_is_unlinked(monkeypatch, capsys):
    """F4 end to end: publish() on a fake topic and source; no exit in the startup window, exit 3 after an unlink."""
    topic, writers, stop = _topic(), [], threading.Event()

    def fake_samples(source, stop=None, **kwargs):
        while stop is not None and not stop.is_set():
            time.sleep(0.01)
        yield from ()

    def writer(*args, **kwargs):
        writers.append(SMWriter(*args, **kwargs))
        return writers[-1]

    monkeypatch.setattr(finger_ipc, "TOPIC", topic)
    monkeypatch.setattr(finger_ipc, "SMWriter", writer)
    monkeypatch.setattr(finger_ipc, "iter_samples", fake_samples)
    monkeypatch.setattr(finger_ipc, "SHM_CHECK_S", 0.5)
    outcome = {}

    def run():
        try:
            finger_ipc.publish("fake", stop=stop)
            outcome["exit"] = None
        except SystemExit as exit_:
            outcome["exit"] = exit_.code

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    gone = f"{topic}.camera.buffer_0"
    try:
        assert _wait(lambda: writers and (SHM / gone).exists())
        time.sleep(1.2)  # two checks pass while everything exists
        assert thread.is_alive()
        (SHM / gone).unlink()
        thread.join(timeout=5)
        assert outcome == {"exit": 3}
        assert f"my shared memory segment {gone} was unlinked under me" in capsys.readouterr().out
    finally:
        stop.set()
        thread.join(timeout=5)
        if writers:
            _drop_fields(_writer_fields(writers[0]), forgotten={gone})


# ---------------------------------------------------------------- F1: the dashboard feed keeps ONE FingerReader


def test_dashboard_feed_keeps_one_finger_reader_across_a_publisher_restart(monkeypatch):
    """Run 1 streams, the publisher vanishes (> REATTACH_S), run 2 starts with zero stamps then streams: the feed says
    "no signal" with the waiting note, never makes a second FingerReader, and renders run 2."""
    from robot_imitation_glue.demo_dashboard import serve

    made = []

    class Done(Exception):
        pass

    def frame(stamp, mic_count):
        f = finger_ipc.FingerFrame.empty()
        f.time[0] = f.matrix_time[:] = f.tof_time[0] = f.mic_time[0] = stamp
        f.mic_count[0], f.mic_rate[0] = mic_count, 16000
        return f

    class FakeReader:
        def __init__(self):
            made.append(self)
            self.t0 = time.time()

        def latest(self):
            age = time.time() - self.t0
            if age > 2.0:
                raise Done
            if age < 0.5:
                return frame(time.time(), 100_000 + int(age * 16000))  # run 1
            if age < 1.0:
                return None  # publisher gone
            if age < 1.2:
                return frame(0.0, 0)  # run 2 before its first sample: the stamp went back
            return frame(time.time(), int((age - 1.2) * 16000))  # run 2 streaming, audio count from 0

    monkeypatch.setattr(finger_ipc, "FingerReader", FakeReader)
    monkeypatch.setattr(finger_ipc, "debayer", lambda: None)  # never import the finger tools here
    monkeypatch.setattr(serve, "REATTACH_S", 0.2)
    store, published = serve.Store(), []
    monkeypatch.setattr(store, "publish", published.append)
    with pytest.raises(Done):
        serve.FingerFeed(store)._loop(False)
    assert len(made) == 1
    sensors = [m["s"] for m in published if m["kind"] == "sensor"]
    assert any(not s["alive"] and s.get("note") == "waiting for fingertip publisher" for s in sensors)
    assert sensors[-1]["alive"] and "note" not in sensors[-1]  # run 2 renders again


@pytest.mark.skipif(not FIX_FILE.exists(), reason=f"no {FIX_FILE}")
def test_fixed_reader_gives_up_on_a_missing_writer_with_one_warning():
    """F3: no writer -> WriterTimeoutError after writer_timeout (was: a thread blocked for ever), one warning only."""
    from loguru import logger

    fix, warnings = _fix_module(), []
    sink = logger.add(lambda message: warnings.append(message), level="WARNING")
    try:
        start = time.time()
        with pytest.raises(fix.WriterTimeoutError):
            fix.SMReader(DomainParticipant(), _topic(), finger_ipc.FingerFrame.empty(), writer_timeout=1.0)
        assert 1.0 <= time.time() - start < 3.0
        assert len(warnings) == 1, warnings
    finally:
        logger.remove(sink)


def test_finger_reader_uses_the_fixed_reader():
    from robot_imitation_glue.ur5station.plugs import airo_ipc_sm_reader

    assert finger_ipc.SMReader is airo_ipc_sm_reader.SMReader
    assert finger_ipc.WaitingForFirstMessageException is airo_ipc_sm_reader.WaitingForFirstMessageException
