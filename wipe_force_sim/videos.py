"""Side-by-side rollout videos with load traces (Gate B demos, step 7 policy rollouts).

A run is recorded with Recorder (scene view + wrist image + load per step); compose() lays runs out side by side,
each panel = scene view with the wrist image inset, a caption, and the load-cell trace so far with the setpoint
dashed. Shorter runs freeze on their last frame.
"""

from __future__ import annotations

import cv2
import av
import mujoco
import numpy as np

PANEL_W, SCENE_H, TRACE_H = 400, 300, 140
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Recorder:
    def __init__(self, env, label: str, setpoint: float):
        self.env, self.label, self.setpoint = env, label, setpoint
        self.renderer = mujoco.Renderer(env.model, 480, 640)
        self.scene, self.wrist, self.loads = [], [], []

    def __call__(self, obs: dict):
        self.renderer.update_scene(self.env.data, "scene")
        self.scene.append(cv2.resize(self.renderer.render(), (PANEL_W, SCENE_H), interpolation=cv2.INTER_AREA))
        self.wrist.append(cv2.resize(obs["image"], (PANEL_W * 2 // 5, PANEL_W * 2 // 5 * 9 // 16), interpolation=cv2.INTER_AREA))
        self.loads.append(float(self.env.load))

    def close(self):
        self.renderer.close()


def _panel(r: Recorder, t: int, y_max: float, n_max: int) -> np.ndarray:
    t = min(t, len(r.scene) - 1)
    img = r.scene[t].copy()
    w = r.wrist[t]
    img[:w.shape[0], -w.shape[1]:] = w
    cv2.rectangle(img, (0, SCENE_H - 26), (PANEL_W, SCENE_H), (0, 0, 0), -1)
    cv2.putText(img, f"{r.label}  load {r.loads[t]:5.1f} N", (6, SCENE_H - 8), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    tr = np.full((TRACE_H, PANEL_W, 3), 255, np.uint8)
    def y(v):
        return int(TRACE_H - 8 - (TRACE_H - 16) * np.clip(v / y_max, 0, 1))
    for g in range(0, int(y_max) + 1, 5):
        cv2.line(tr, (0, y(g)), (PANEL_W, y(g)), (225, 225, 225), 1)
        cv2.putText(tr, f"{g}", (2, y(g) - 2), FONT, 0.35, (150, 150, 150), 1, cv2.LINE_AA)
    for x0 in range(0, PANEL_W, 12):
        cv2.line(tr, (x0, y(r.setpoint)), (x0 + 6, y(r.setpoint)), (200, 60, 60), 1)
    xs = (np.arange(t + 1) * (PANEL_W - 1) / max(n_max - 1, 1)).astype(int)
    pts = np.stack([xs, [y(v) for v in r.loads[:t + 1]]], 1).astype(np.int32)
    cv2.polylines(tr, [pts], False, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(tr, f"load cell (N), setpoint {r.setpoint:g} N dashed", (30, 14), FONT, 0.4, (80, 80, 80), 1, cv2.LINE_AA)
    return np.vstack([img, tr])


def compose(runs: list[Recorder], out, fps: int = 10, cols: int | None = None, crf: int = 28) -> None:
    n = max(len(r.scene) for r in runs)
    y_max = max(5.0, 1.25 * max(max(max(r.loads), r.setpoint) for r in runs))
    cols = cols or len(runs)
    rows = -(-len(runs) // cols)
    blank = np.zeros((SCENE_H + TRACE_H, PANEL_W, 3), np.uint8)
    frames = []
    for t in range(n):
        panels = [_panel(r, t, y_max, n) for r in runs] + [blank] * (rows * cols - len(runs))
        frames.append(np.vstack([np.hstack(panels[i * cols:(i + 1) * cols]) for i in range(rows)]))
    h, w = frames[0].shape[:2]
    with av.open(str(out), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = w - w % 2, h - h % 2, "yuv420p"
        s.options = {"crf": str(crf)}
        for f in frames:
            c.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:s.height, :s.width]), format="rgb24")))
        c.mux(s.encode())
