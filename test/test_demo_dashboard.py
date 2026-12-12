"""CPU-only checks for the kiosk dashboard: the spectrogram maths and the store's run state machine (no DDS)."""

import numpy as np

from robot_imitation_glue.demo_dashboard import serve, spectrogram


def sine(seconds=1.0, freq=400.0, rate=16000, amp=1000.0):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float64)


def test_power_db_shape_and_peak():
    db = spectrogram.power_db(sine())
    assert db is not None and db.shape[0] == spectrogram.NFFT // 2 + 1 and db.shape[1] > 40  # ~59 columns per second
    peak_bin = int(np.argmax(db.max(axis=1)))  # the loudest row is the injected tone (row 0 = DC)
    assert abs(peak_bin * 16000 / spectrogram.NFFT - 400.0) < 20  # Hz
    assert np.isfinite(db).all()
    assert spectrogram.power_db(np.zeros(100)) is None  # shorter than one window


def test_spec_image():
    img = spectrogram.image(spectrogram.power_db(sine()), size=(480, 150))
    assert img.shape == (150, 480, 3) and img.dtype == np.uint8
    roll = spectrogram.Rolling(decay=5.0)
    assert roll.update(50.0) == 50.0 and roll.update(50.0) == 50.0  # the same peak holds
    v = roll.update(40.0)
    assert 40.0 <= v < 50.0  # silence drags the scale down gradually, never below the newest sample


def test_store_run_state_machine():
    st = serve.Store()
    st.bus_event({"kind": "phase", "t": 100.0, "name": "hover", "detail": "x"})  # events without meta: still running
    assert st.run["status"] == "running"
    st.bus_event({"kind": "meta", "t": 101.0, "plug_type": "white", "hole": 2, "seat_force_n": 65.0})
    assert st.run["status"] == "running" and st.run["plug_type"] == "white" and st.run["since"] == 101.0
    st.bus_event({"kind": "state", "t": 102.0, "tcp": [0, 0, 0], "force": [0, 0, 60]})
    st.bus_event({"kind": "votes", "t": 102.5, "held": True, "votes": {"camera": True}})
    st.bus_event({"kind": "run_end", "t": 103.0, "ok": False})
    assert st.run["status"] == "stopped"
    snap = st.snapshot()
    assert snap["votes"]["held"] is True
    kinds = [ev["kind"] for ev in snap["log"]]
    assert "state" not in kinds and kinds.count("phase") == 1 and kinds[-1] == "run_end"  # force samples skip the log
    assert [ev["t"] for ev in snap["states"]] == [102.0]  # ... but stay for the chart after a page reload
    assert snap["images"] == {}


def test_store_images_and_watchdog():
    st = serve.Store()
    st.image("robot_wrist", b"\xff\xd8fake", ts=5.0)  # bus_image flattens "robot/wrist" -> this name
    assert st.snapshot()["images"]["robot_wrist"] == 5.0
    st.bus_event({"kind": "meta", "t": 101.0})
    st.last_bus = 1.0  # pretend the demo went silent
    st.watch()
    assert st.run["status"] == "stopped"  # the watchdog flags a lost run


def test_tof_image():
    tof = np.full((8, 8), 150.0, np.float32)
    tof[0, 0] = np.nan
    img = serve.tof_image(tof)
    assert img.shape == (240, 240, 3) and (img[:30, :30] == (24, 20, 20)).all()  # invalid pixels stay dark


def test_run_end_says_why(monkeypatch):
    import queue

    from robot_imitation_glue.ur5station.plugs import status_bus

    sent = []
    monkeypatch.setattr(status_bus, "_q", queue.Queue())
    monkeypatch.setattr(status_bus, "emit", sent.append)
    cases = [(SystemExit("spread the plugs out a bit and rerun"), False, "spread the plugs out a bit and rerun"),
             (SystemExit(0), True, None), (ValueError("bad"), False, "crashed: ValueError: bad")]  # fmt: skip
    for error, ok, reason in cases:
        try:
            raise error
        except BaseException:
            status_bus.finish()
        assert sent[-1]["ok"] is ok and sent[-1].get("reason") == reason
    status_bus.finish()
    assert sent[-1] == {"kind": "run_end", "ok": True}
