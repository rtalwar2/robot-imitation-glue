"""Figure: the sim wrist view (new plug hand-eye pose, 320 x 180) next to a real plug wrist image (PLAN §2a check).

    python report_figures/scripts/wrist_view_plot.py     (from wipe_force_sim/)

Sim: one Gate A scene (wood, seed 3000) with the expert at 7 N: the hover start and mid-wipe. Real: frames of the
first demo of datasets/plugs_light_umi_rel_seat (the plug policies' training set), hovering and at the hole.
Also shows the old wiping camera (160 x 120, x offset 3.4 cm) at the same mid-wipe pose for comparison.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

import imageio.v3 as iio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import wipe_env  # noqa: E402
from wipe_env import WipeEnv, sample_episode  # noqa: E402
from wipe_expert import WipeExpert  # noqa: E402

REAL_VIDEO = HERE.parent / "datasets/plugs_light_umi_rel_seat/videos/observation.images.wrist_image/chunk-000/file-000.mp4"
OUT = HERE / "report_figures/wrist_view_sim_vs_real_plug.png"


def main():
    env = WipeEnv(render=True)
    env.reset(sample_episode(3000, [3]))
    ex = WipeExpert(env, np.random.default_rng(3000), 7.0)
    hover = env.observe()["image"]
    mid = None
    for step in range(400):
        _, a, done = ex.act()
        obs = env.step(a)
        if ex.phase == "wipe" and ex.wp_i >= 4 and mid is None:
            mid = obs["image"]
            # the old wiping camera at the same pose
            old = mujoco.MjModel.from_xml_string(wipe_env.build_xml().replace(
                f'pos="{wipe_env.CAM_POS[0]} {wipe_env.CAM_POS[1]} {wipe_env.CAM_POS[2]}" xyaxes="{wipe_env.CAM_XYAXES}" {wipe_env.CAM_LENS}',
                'pos="0.0337 -0.0599 0.1253" xyaxes="-0.9999 -0.0034 -0.0097 0.0054 -0.9773 -0.2116" '
                'resolution="320 240" sensorsize="0.0032 0.0024" focalpixel="232.85 310.63"'))
            r = mujoco.Renderer(old, 120, 160)
            r.update_scene(env.data, "wrist")
            old_img = r.render().copy()
            r.close()
            break
    frames = iio.imread(REAL_VIDEO, plugin="pyav")
    real_a, real_b = frames[5], frames[min(len(frames) - 1, 250)]
    fig, ax = plt.subplots(2, 3, figsize=(14, 6))
    for a, img, title in zip(ax.ravel(), [hover, mid, old_img, real_a, real_b, None],
                             ["sim, new camera: hover start", "sim, new camera: mid-wipe (7 N)",
                              "sim, OLD wiping camera (160x120): same pose", "real plug wrist (plugs_light_umi_rel_seat ep 0, frame 5)",
                              "real plug wrist (frame 250)", ""]):
        if img is None:
            a.axis("off")
            continue
        a.imshow(img)
        a.set_title(title + f"  {img.shape[1]}x{img.shape[0]}", fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT, dpi=120)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
