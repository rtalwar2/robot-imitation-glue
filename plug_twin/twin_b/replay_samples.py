"""Several stochastic twin samples of one real demo's MOTION, side by side with the real wrist camera: the M1-S hazard
(snap="hazard") draws each push's outcome, so the same motion seats in some samples and not in others. Plain MuJoCo
raster (mj_render.WristRenderer, photo=False). Panels: REAL | sample seed 0 .. N-1 (2 x 3 grid for N = 5).

    ~/tools/splat_env (activated): python plug_twin/twin_b/replay_samples.py <episode> [fit|held-out] [n=5]
outputs: out/show/samples_ep<episode>_<tag>.mp4 (+ .json: per-sample pushes and seat frames)
"""

import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audio  # noqa: E402
import mj_physics  # noqa: E402
import mj_render  # noqa: E402

PANEL = (640, 480)
NAMES = {0: "on the hole", 1: "PARTLY IN", 2: "SEATED"}


def label(img, lines, colour):
    for i, s in enumerate(lines):
        cv2.putText(img, s, (10, 28 + 26 * i), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(img, s, (10, 28 + 26 * i), 0, 0.7, colour, 2)


def main(ep, tag="fit", n=5):
    z = np.load(f"{audio.CACHE}/ep{ep}.npz")
    pose, grip, fz_real = z["pose"].astype(float), z["grip"].astype(float), z["wrench"][:, 2]
    lab = json.load(open(audio.LABELS))[str(ep)]
    sims = [mj_physics.simulate(pose, grip, seed=s, snap_model="hazard") for s in range(n)]
    real_state = np.zeros(len(pose), int)
    if lab.get("partially_in_frame") is not None:
        real_state[lab["partially_in_frame"]:] = 1
    if lab.get("seated_frame") is not None:
        real_state[lab["seated_frame"]:] = 2
    rnd = mj_render.WristRenderer()
    out_dir = Path(__file__).resolve().parents[1] / "out/show"
    path = out_dir / f"samples_ep{ep}_{tag}.mp4"
    cont = av.open(str(path), "w")
    st = cont.add_stream("libx264", rate=10)
    cols = 3
    rows = int(np.ceil((n + 1) / cols))
    st.width, st.height, st.pix_fmt = PANEL[0] * cols, PANEL[1] * rows, "yuv420p"
    seats = [next((t for t, k in s["events"] if k == "seat_snap"), None) for s in sims]
    for t in range(len(pose)):
        panels = []
        real = cv2.resize(z["wrist"][t], PANEL)
        held = t < sims[0]["release"]
        label(real, [f"REAL ep{ep} ({tag})  t {t / 10:4.1f}s", f"{'in gripper' if held else NAMES[real_state[t]]}",
                     f"Fz {fz_real[t]:5.1f} N   seat @ {lab.get('seated_frame')}"], (255, 255, 0))  # fmt: skip
        panels.append(real)
        for s, sim in enumerate(sims):
            img = rnd.render(pose[t], grip[t], sim["plug_offset"][t], sim["plug_pose"][t][3:], held, sim["sheet_dz"][t])
            img = cv2.resize(img, PANEL)
            state = int(sim["plug_state"][t])
            col = (0, 255, 0) if state == 2 else ((255, 160, 0) if state == 1 else (255, 255, 255))
            label(img, [f"TWIN sample {s}", "in gripper" if held else NAMES[state],
                        f"Fz {sim['fz'][t]:5.1f} N   seat @ {seats[s]}"], col)  # fmt: skip
            panels.append(img)
        while len(panels) < rows * cols:
            panels.append(np.zeros_like(real))
        frame = np.vstack([np.hstack(panels[r * cols : (r + 1) * cols]) for r in range(rows)])
        for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
            cont.mux(p)
    for p in st.encode():
        cont.mux(p)
    cont.close()
    info = {"episode": ep, "tag": tag, "real_seat": lab.get("seated_frame"), "real_partial": lab.get("partially_in_frame"),
            "samples": [{"seed": s, "seat": seats[s], "end_state": int(sim["plug_state"][-1]), "pushes": sim["pushes"]}
                        for s, sim in enumerate(sims)]}  # fmt: skip
    json.dump(info, open(path.with_suffix(".json"), "w"), indent=1, default=float)
    print(path, json.dumps({"real_seat": info["real_seat"], "twin_seats": seats}))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), a[1] if len(a) > 1 else "fit", int(a[2]) if len(a) > 2 else 5)
