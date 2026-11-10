"""Twin B as a closed-loop environment: a policy (or a scripted expert) sends EEF targets, the twin answers with the
observation dict the real PlugStation gives (same keys and formats), so eval_plug_policy.PolicyObservation and the
trained checkpoints run on it unchanged.

Per 10 Hz step:
- robot: the measured TCP pose / gripper width follow the targets with the UR's lag (LAG frames, tracking.py: rigid in
  contact, ~700 N/mm, so no compliance term)
- physics: mj_physics.TwinPhysics (plug on the hole), started at release by the gripper opening; snap="hazard"
  (default): the M1-S stochastic push hazard (stochastic_snap.py h1) decides each push's outcome, MuJoCo carries it
  out; snap="lip": the deterministic-threshold lip
- wrist image: mj_render.WristRenderer (renderer="mesh", default: real frames projected onto the sheet plane + the
  MuJoCo rubber plug where the physics puts it) or render.render_wrist_twin (renderer="splat": the cell splat + the
  plug Gaussians)
- scene image / spectrogram: retrieval of real frames (scene.SceneStream, audio.AudioStream) by the twin's context
- wrench_corrected: the twin's Fz; Fx, Fy and the torques retrieved from real contact frames by (Fz, TCP offset from the
  hole) -- the twin's rigid fingers give almost no lateral force (0.1 N vs ~5 N real)

    env = TwinEnv(start_episode=4, seed=0); obs = env.reset()
    obs = env.step(target_pose_4x4_or_euler6, target_gripper_m)   # obs["twin"]: plug state, events, ...
"""

import json
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import audio
import mj_physics
import render
import scene

ROOT = Path(__file__).resolve().parents[1]
CACHE = audio.CACHE
LAG = 3  # frames: the UR's target -> measured delay (tracking.py), also the gripper's (target_gripper -> width)
LATERAL_K = 5


@lru_cache(maxsize=1)
def lateral_library():
    """real contact frames: context (Fz, TCP xy offset from the hole) -> (Fx, Fy, Tx, Ty, Tz)."""
    hole_xy = mj_physics._hole_base()[:2]
    ctx, val = [], []
    for ep in audio.FIT:
        z = np.load(f"{CACHE}/ep{ep}.npz")
        w, pose = z["wrench"].astype(float), z["pose"].astype(float)
        ctx.append(np.column_stack([w[:, 2] / 10.0, (pose[:, :2] - hole_xy) * 1000 / 2.0]))
        val.append(w[:, [0, 1, 3, 4, 5]])
    return np.concatenate(ctx), np.concatenate(val)


def lateral_wrench(fz, tcp_xy, rng):
    ctx, val = lateral_library()
    q = np.r_[fz / 10.0, (np.asarray(tcp_xy) - mj_physics._hole_base()[:2]) * 1000 / 2.0]
    near = np.argsort(np.linalg.norm(ctx - q, axis=1))[:LATERAL_K]
    return val[rng.choice(near)]


@lru_cache(maxsize=1)
def _mesh_renderer():
    import mj_render

    return mj_render.WristRenderer()


def pose_to_euler6(target):
    target = np.asarray(target, float)
    if target.shape == (4, 4):
        return np.r_[target[:3, 3], Rotation.from_matrix(target[:3, :3]).as_euler("xyz")]
    return target.astype(float)


class TwinEnv:
    def __init__(self, start_episode=4, seed=0, params=None, exclude_audio=None, render_wrist=True, renderer="mesh",
                 snap="hazard"):
        self.start_episode, self.seed, self.params, self.snap = start_episode, seed, params, snap
        self.exclude_audio, self.render_wrist, self.renderer = exclude_audio, render_wrist, renderer

    def reset(self, start_pose=None, start_width=None):
        z = np.load(f"{CACHE}/ep{self.start_episode}.npz")
        self.pose = pose_to_euler6(start_pose) if start_pose is not None else z["pose"][0].astype(float)
        self.width = float(z["grip"][0] if start_width is None else start_width)
        h = z["hole"][0].astype(float)  # the hole as the real station registered it (xyz + normal)
        self.hole_pose = np.eye(4)
        n = h[3:] / np.linalg.norm(h[3:])
        x = np.cross([0, 1, 0], n)
        x /= np.linalg.norm(x)
        self.hole_pose[:3, :3] = np.column_stack([x, np.cross(n, x), n])
        self.hole_pose[:3, 3] = h[:3]
        self.rng = np.random.default_rng(self.seed)
        self.physics = mj_physics.TwinPhysics(self.params, self.seed, snap=self.snap)
        self.scene = scene.SceneStream(self.seed)
        self.audio = audio.AudioStream(self.seed, self.exclude_audio)
        self.targets = deque([(self.pose.copy(), self.width)] * LAG, maxlen=LAG)
        self.history = {"fz": [], "grip": [], "pose": [], "stage": []}
        self.t = -1
        self.events = []
        return self._observe(self.physics.step(self.pose, self.width))

    def step(self, target_pose, target_gripper):
        self.pose, self.width = self.targets[0]
        self.targets.append((pose_to_euler6(target_pose), float(np.asarray(target_gripper).ravel()[0])))
        return self._observe(self.physics.step(self.pose, self.width))

    def _observe(self, ph):
        self.t += 1
        released = self.physics.sim.released
        stage_audio = 0 if not released else (2 if ph["plug_state"] == 2 else 1)
        h = self.history
        h["fz"].append(ph["fz"])
        h["grip"].append(self.width)
        h["pose"].append(self.pose)
        h["stage"].append(stage_audio)
        self.events += [(self.t, e) for e in ph["events"]]
        if self.t == 0:
            spec = self.audio.window
        else:
            q = audio.context(np.array(h["fz"]), np.array(h["grip"]), np.array(h["pose"]), np.array(h["stage"]), 0.0)
            spec = self.audio.step(q[-1], audio.event_kinds([(0, e) for e in ph["events"]]).get(0, []))
        stage_scene = 0 if not released else int(ph["plug_state"]) + 1
        scene_image = self.scene.step(stage_scene, ph["fz"], self.pose)
        wrist = None
        if self.render_wrist and self.renderer == "mesh":
            wrist = _mesh_renderer().render(self.pose, self.width, ph["plug_offset"], ph["plug_pose"][3:],
                                            held=not released, sheet_dz=ph["sheet_dz"])  # fmt: skip
        elif self.render_wrist:
            wrist = render.render_wrist_twin(self.pose, np.array([self.width]), ph["plug_pose"], ph["plug_offset"],
                                              plug_in_gripper=not released)  # fmt: skip
        wrench = np.zeros(6, np.float32)
        wrench[2] = ph["fz"]
        wrench[[0, 1, 3, 4, 5]] = lateral_wrench(ph["fz"], self.pose[:2], self.rng)
        spec_f = np.repeat((spec.astype(np.float32) / 255.0)[:, :, None], 3, axis=2)
        return {
            "wrist_image": wrist,
            "scene_image": scene_image,
            "spectogram_values": spec_f,
            "robot_pose": self.pose.astype(np.float32),
            "gripper_state": np.array([self.width], np.float32),
            "wrench_corrected": wrench,
            "twin": {"plug_state": int(ph["plug_state"]), "released": released, "events": ph["events"],
                     "plug_pose": ph["plug_pose"], "fz": ph["fz"], "t": self.t,
                     "pushes": self.physics.hazard.pushes if self.physics.hazard else []},  # fmt: skip
        }
