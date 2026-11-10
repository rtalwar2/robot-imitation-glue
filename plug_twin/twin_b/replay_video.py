"""A full twin B replay of a recorded demo's MOTION: the physics decides the plug's state, the renderer shows it,
the audio follows the twin's own snaps. Side by side with the real wrist camera and spectrogram.
usage (~/tools/splat_env, activated): python plug_twin/twin_b/replay_video.py <episode> [fit|held-out] [--mj]
  --mj: the MuJoCo physics (mj_physics.py) instead of the reduced model (physics.py)
  --posed (with --mj): the plug rendered where MuJoCo puts it (render_wrist_posed) instead of per-state splats
  --cell (with --mj): the B22 renderer (render_wrist_twin: one cell splat from all frames + the shape plug)
  --mesh (with --mj): three panels, real | MuJoCo mesh render (mj_render.WristRenderer, photo texture without this
    episode's frames) | cell splat (--cell's)
"""

import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio  # noqa: E402
import physics  # noqa: E402
import render  # noqa: E402

STATE_NAMES = {0: "on the hole", 1: "partly in", 2: "seated"}


def main(ep, tag, use_mj=False, posed=False, cell=False, mesh=False):
    z = np.load(f"{audio.CACHE}/ep{ep}.npz")
    pose, grip, fz_real = z["pose"].astype(float), z["grip"].astype(float), z["wrench"][:, 2]
    if use_mj:
        import mj_physics

        sim = mj_physics.simulate(pose, grip)
        tag += "_mj" + ("_posed" if posed else "") + ("_cell" if cell else "") + ("_mesh" if mesh else "")
    else:
        sim = physics.simulate(pose, grip)
    spec = audio.generate(sim["fz"], sim["plug_state"], sim["events"], grip, pose, release=sim["release"], exclude=ep)  # never its own audio
    labels = json.load(open(audio.LABELS))
    seat_real = labels[str(ep)]["seated_frame"]
    seat_twin = next((t for t, k in sim["events"] if k == "seat_snap"), None)
    path = Path(__file__).resolve().parents[1] / f"out/show/twin_replay_ep{ep}_{tag}.mp4"
    out = av.open(str(path), "w")
    s = out.add_stream("libx264", rate=10)
    W = 1920 if mesh else 1280
    s.width, s.height, s.pix_fmt = W, 512, "yuv420p"
    if mesh:
        import mj_render

        mesh_renderer = mj_render.WristRenderer(exclude_episodes=[ep])  # its own frames never texture it
    schedule = render.background_schedule(sim["plug_state"], pose) if posed else None
    for t in range(len(pose)):
        held = t < sim["release"]
        if mesh:
            img_mesh = mesh_renderer.render(pose[t], grip[t], sim["plug_offset"][t], sim["plug_pose"][t][3:], held,
                                            sim["sheet_dz"][t])  # fmt: skip
            img = render.render_wrist_twin(pose[t], grip[t], sim["plug_pose"][t], sim["plug_offset"][t], held)
            img = np.hstack([img_mesh, img])
        elif cell:
            img = render.render_wrist_twin(pose[t], grip[t], sim["plug_pose"][t], sim["plug_offset"][t], held)
        elif posed:
            img = render.render_wrist_posed(pose[t], grip[t], sim["plug_pose"][t], sim["plug_offset"][t], held,
                                            background=schedule[t])  # fmt: skip
        else:
            img = render.render_wrist(
                pose[t], grip[t], sim["plug_pose"][t], plug_in_gripper=held, plug_state=sim["plug_state"][t]
            )
        top = cv2.resize(np.hstack([z["wrist"][t], img]), (W, 360))
        specs = [
            cv2.applyColorMap(np.ascontiguousarray(w.T[::-1]), cv2.COLORMAP_VIRIDIS)[..., ::-1]
            for w in (z["spec"][t], spec[t])
        ]
        bottom = cv2.resize(np.hstack(specs), (W, 152))
        frame = np.vstack([top, bottom])
        state = "in gripper" if held else STATE_NAMES[int(sim["plug_state"][t])]
        cv2.putText(
            frame,
            f"REAL ep{ep} ({tag}) f{t}  Fz {fz_real[t]:.0f} N  seat@{seat_real}",
            (8, 22),
            0,
            0.55,
            (255, 255, 0),
            2,
        )
        cv2.putText(
            frame, ("MESH (MuJoCo)  " if mesh else "TWIN B  ") + f"{state}  Fz {sim['fz'][t]:.0f} N  seat@{seat_twin}", (648, 22), 0, 0.55, (0, 255, 255), 2
        )
        if mesh:
            cv2.putText(frame, "SPLAT (cell)", (1288, 22), 0, 0.55, (0, 255, 255), 2)
        for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
            out.mux(p)
    for p in s.encode():
        out.mux(p)
    out.close()
    print(path, "twin seat", seat_twin, "real seat", seat_real, "events", sim["events"][:12])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(int(args[0]), args[1] if len(args) > 1 else "fit", use_mj="--mj" in sys.argv, posed="--posed" in sys.argv,
         cell="--cell" in sys.argv, mesh="--mesh" in sys.argv)
