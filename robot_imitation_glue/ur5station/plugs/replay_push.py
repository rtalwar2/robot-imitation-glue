"""
Replay a tool push in the Rerun viewer for labelling the seat moment: wrist video, wrist force, push travel, taxels,
mic and ToF on one timeline (`push_s`: seconds from the push start; `time`: unix time as recorded).

    python -m robot_imitation_glue.ur5station.plugs.replay_push outputs/plugs/tool_runs/<stamp> [more runs]

Each run becomes its own recording (`push-review-<stamp>`) on the headless server (rerun+http://127.0.0.1:9876/proxy);
pick it in the viewer's recording list.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import dashboard
from robot_imitation_glue.ur5station.plugs.finger_ipc import BASES

MARGIN_S = 3.0  # video and sensors before the push start and after its stop
MIC_RATE = 16000
RMS_WINDOW_S = 0.02
VIDEO_WIDTH = 640


def blueprint():
    import rerun.blueprint as rrb

    def plot(origin, name):
        return rrb.TimeSeriesView(origin=origin, name=name)

    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(rrb.Spatial2DView(origin="wrist", name="Wrist camera"),
                         rrb.TextLogView(origin="events", name="Events"), row_shares=[3, 1]),
            rrb.Vertical(plot("force", "Wrist force (N)"), plot("travel", "Push travel (mm)"),
                         plot("taxels", "Taxels 100k (ADC)"), plot("mic", "Mic RMS"), plot("tof", "ToF centre (mm)")),
            column_shares=[1, 1],
        ),
        collapse_panels=True,
    )  # fmt: skip


def mic_times(block_time, block_len, rate=MIC_RATE):
    """Host time per sample: a block's last sample at its stamp, the others spaced back from it."""
    out = np.empty(int(block_len.sum()))
    end = 0
    for t, n in zip(block_time, block_len):
        out[end : end + n] = t - (np.arange(n)[::-1] / rate)
        end += n
    return out


def replay(run: Path):
    import rerun as rr

    log = json.loads((run / "log.json").read_text())
    data = np.load(run / "push_sensors.npz")
    robot = data["robot"]  # t, |F|, x, y, z, Fx, Fy, Fz, Mx, My, Mz
    t0, t1 = float(robot[0, 0]), float(robot[-1, 0])
    rr.init(dashboard.APP_ID, recording_id=f"push-review-{run.name}")
    rr.connect_grpc("rerun+http://127.0.0.1:9876/proxy")
    rr.send_blueprint(blueprint())

    def columns(path, t, values, names=None):
        if names:
            rr.log(path, rr.SeriesLines(names=names), static=True)
        keep = (t >= t0 - MARGIN_S) & (t <= t1 + MARGIN_S)
        t, values = t[keep], np.asarray(values)[keep]
        rr.send_columns(path, indexes=[rr.TimeColumn("time", timestamp=t), rr.TimeColumn("push_s", duration=t - t0)],
                        columns=rr.Scalars.columns(scalars=values))  # fmt: skip

    columns("force", robot[:, 0], robot[:, [1, 7]], ["|F|", "Fz"])
    columns("travel", robot[:, 0], np.linalg.norm(robot[:, 2:5] - robot[0, 2:5], axis=1) * 1000, ["travel"])
    base = BASES.index("100k")
    mt, mats = data["matrix_time"][:, base], data["matrix"][:, base].reshape(len(data["matrix"]), 16).astype(float)
    _, first = np.unique(mt, return_index=True)
    columns("taxels", mt[first], mats[first], [f"t{i}" for i in range(16)])
    audio = data["audio"].astype(float)
    if audio.shape[1]:
        st = mic_times(data["audio_block_time"], data["audio_block_len"])
        w = int(RMS_WINDOW_S * MIC_RATE)
        n = audio.shape[1] // w
        rms = np.sqrt((audio[:, : n * w].reshape(2, n, w) ** 2).mean(axis=2)).T
        columns("mic", st[w - 1 : n * w : w], rms, ["left", "right"])
    if len(data["tof"]):
        columns("tof", data["tof_time"], np.nanmedian(data["tof"][:, 3:5, 3:5].reshape(-1, 4), axis=1), ["centre"])

    push = log.get("push", {})
    for t, text in ((t0, "push start"), (t1, f"push stop: {push.get('stop')} (peak {push.get('peak_n', 0):.1f} N)")):
        rr.set_time("time", timestamp=t)
        rr.set_time("push_s", duration=t - t0)
        rr.log("events", rr.TextLog(text))

    video, times = run / "wrist.mkv", run / "wrist.mkv.times.txt"
    if video.exists() and times.exists():
        stamps = np.loadtxt(times)
        capture = cv2.VideoCapture(str(video))
        for t in stamps:
            ok, frame = capture.read()
            if not ok:
                break
            if not t0 - MARGIN_S <= t <= t1 + MARGIN_S:
                continue
            frame = cv2.resize(frame, (VIDEO_WIDTH, VIDEO_WIDTH * frame.shape[0] // frame.shape[1]))
            rr.set_time("time", timestamp=float(t))
            rr.set_time("push_s", duration=float(t) - t0)
            rr.log("wrist", rr.EncodedImage(contents=cv2.imencode(".jpg", frame)[1].tobytes(), media_type="image/jpeg"))
        capture.release()
    rr.disconnect()
    print(f"{run.name}: push {t1 - t0:.1f} s, stop {push.get('stop')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    for run in parser.parse_args().runs:
        replay(run)


if __name__ == "__main__":
    main()
