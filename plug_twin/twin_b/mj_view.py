"""Debug view of the MuJoCo twin (mj_physics.py): MuJoCo's own render of the sheet (ring of boxes around the
Ø20 hole), the plug (flange, dome, stem) and the two kinematic fingers at chosen frames of a replayed demo,
from an angled camera and from below.   MUJOCO_GL=egl python plug_twin/twin_b/mj_view.py <episode> <frame> ...
"""

import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mj_physics as mj  # noqa: E402

STATE = {0: "not in", 1: "partly in", 2: "seated"}


def main(ep_index, frames):
    import fit_mj_physics as F

    ep = F.EPISODES[ep_index]
    r = mj.simulate(ep.pose, ep.grip, seed=1000, snapshots=set(frames))
    m = r["model"]
    m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
    m.vis.headlight.ambient[:] = 0.45
    m.vis.headlight.diffuse[:] = 0.7
    sheet = m.body("sheet").id
    for g in range(m.ngeom):  # colours: sheet light metal, plug black rubber with a lighter dome, fingers blue-grey
        if m.geom_bodyid[g] == sheet:
            m.geom_rgba[g] = [0.75, 0.75, 0.78, 1]
    m.geom_rgba[m.geom("cap").id] = [0.12, 0.12, 0.12, 1]
    m.geom_rgba[m.geom("dome").id] = [0.25, 0.25, 0.27, 1]
    m.geom_rgba[m.geom("stem").id] = [0.35, 0.2, 0.2, 1]
    for name in ("finger_a", "finger_b"):
        m.geom_rgba[m.geom(name).id] = [0.45, 0.6, 0.8, 0.85]
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, 480, 640)
    rows = []
    for f in frames:
        qpos, mpos, mquat = r["snapshots"][f]
        d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = qpos, mpos, mquat
        mujoco.mj_forward(m, d)
        tiles = []
        for elev, azim in ((-35, 120), (35, 120)):  # angled from above, and from below (through the hole)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0, 0, 0.004]
            cam.distance, cam.elevation, cam.azimuth = 0.13, elev, azim
            renderer.update_scene(d, cam)
            img = renderer.render().copy()
            cv2.putText(img, f"ep{ep_index} f{f} {STATE[int(r['plug_state'][f])]} Fz {r['fz'][f]:.0f} N",
                        (10, 25), 0, 0.7, (255, 255, 0), 2)  # fmt: skip
            cv2.putText(img, "from above" if elev < 0 else "from below", (10, 470), 0, 0.6, (255, 255, 255), 1)
            tiles.append(img)
        rows.append(np.hstack(tiles))
    out = Path(__file__).resolve().parents[1] / f"out/show/mj_view_ep{ep_index}.png"
    cv2.imwrite(str(out), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print(out)


if __name__ == "__main__":
    main(int(sys.argv[1]), [int(a) for a in sys.argv[2:]])
