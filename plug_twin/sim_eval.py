"""Closed-loop evaluation of a trained plug policy in twin B: eval_plug_policy's rollout (same observation builder,
action conversion, stop rules and gripper deadband), with the twin instead of the robot.

The twin runs in ~/tools/splat_env as a server (twin_b/twin_server.py, started here); the policy runs in this (uv)
environment. Each rollout starts at a real demo's start pose (cycled over START_EPISODES) with a random offset as the
sim demos (sim_demos.perturbation), a random lip seed and one of the physics ensemble's parameter sets. Outcome from
the twin's plug: seated / partially in / not in at the stop, the seat time, the stop reason.

    uv run --frozen python plug_twin/sim_eval.py --checkpoint <dir>/pretrained_model [--policy dit] [--n 20]
outputs: outputs/plugs/sim_eval/<name>.json (+ --video: an mp4 per rollout)
"""

import argparse
import json
import subprocess
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

from robot_imitation_glue.ur5station.plugs import eval_plug_policy as E

ROOT = Path(__file__).resolve().parent
SPLAT_PY = Path.home() / "tools/splat_env/bin/python"
START_EPISODES = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11]
MAX_STEPS = 900  # 90 s (the real eval's MAX_ROLLOUT_S is checked too)
N_PARAMS = 7  # the physics ensemble (sim_demos.params_ensemble: 6 leave-one-out fits + the full fit)


def perturbation(rng, xy_mm=8.0, z_mm=5.0, deg=3.0):
    from scipy.spatial.transform import Rotation

    d = np.eye(4)
    d[:3, 3] = [rng.uniform(-1, 1) * xy_mm / 1000, rng.uniform(-1, 1) * xy_mm / 1000, rng.uniform(-1, 1) * z_mm / 1000]
    d[:3, :3] = Rotation.from_euler("xyz", rng.uniform(-1, 1, 3) * deg, degrees=True).as_matrix()
    return d


def rollout(conn, agent, pobs, seed, video=None, offset=True):
    from robot_imitation_glue.preprocessing import policy_action_to_abs_se3_converter

    rng = np.random.default_rng(10_000 + seed)
    start_ep = START_EPISODES[seed % len(START_EPISODES)]
    conn.send(("reset", {"start_episode": start_ep, "seed": 10_000 + seed, "params_index": int(rng.integers(N_PARAMS)),
                         "start_offset": perturbation(rng) if offset else None}))  # fmt: skip
    obs = conn.recv()
    hole_pose = obs["hole_pose"]
    agent.reset()
    pobs.reset()
    last_gripper = float(obs["gripper_state"][0])
    from robot_imitation_glue.preprocessing import euler_state_to_se3

    target_pose = euler_state_to_se3(obs["robot_pose"])
    seated_steps, states, reason, seat_t, trace = 0, [], "max steps", None, []
    for t in range(MAX_STEPS):
        if video is not None:
            video(obs)
        inputs = pobs.step(obs, hole_pose)
        action = np.asarray(agent.get_action(inputs), dtype=np.float32)
        seated = float(action[10]) if len(action) > 10 else float("nan")
        seated_steps = seated_steps + 1 if seated > E.SEATED_THRESHOLD else 0
        if E.STOP_ON_SEATED and seated_steps >= E.SEATED_STEPS:
            reason = "policy: seated"
            break
        new_pose, new_gripper = policy_action_to_abs_se3_converter(None, None, action)
        r = E.rollout_stop_reason(obs, new_pose, target_pose, hole_pose, t / E.FREQUENCY)
        if r is not None:
            reason = r
            break
        if abs(new_gripper - last_gripper) < E.GRIPPER_DEADBAND_M:
            new_gripper = last_gripper
        last_gripper = float(new_gripper)
        target_pose = new_pose
        trace.append([*(new_pose[:3, 3] - hole_pose[:3, 3]) * 1000, new_gripper * 1000, seated,
                      float(obs["gripper_state"][0]) * 1000, float(obs["wrench_corrected"][2])])
        conn.send(("step", (new_pose, new_gripper)))
        obs = conn.recv()
        states.append(obs["twin"]["plug_state"])
        if obs["twin"]["plug_state"] == 2 and seat_t is None:
            seat_t = t + 1
    final = states[-1] if states else 0
    outcome = {2: "seated", 1: "partially in", 0: "not in"}[final]
    if not (obs["twin"]["released"]):
        outcome = "not released"
    return {"seed": seed, "start_episode": start_ep, "outcome": outcome, "steps": len(states), "stop": reason,
            "seat_step": seat_t, "events": obs["twin"]["events"],
            "trace [dx dy dz mm, target grip mm, seated, grip mm, fz]": np.round(trace, 2).tolist()}  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--policy", default="lerobot", choices=["lerobot", "dit"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--name", default=None)
    ap.add_argument("--port", type=int, default=6011)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--no-offset", action="store_true", help="start exactly at the demo start poses")
    a = ap.parse_args()
    name = a.name or Path(a.checkpoint).parent.parent.parent.name + "_" + Path(a.checkpoint).parent.name
    agent, inputs, state_dim = E.load_policy(a.policy, a.checkpoint)
    pobs = E.PolicyObservation(include_scene=E.SCENE_KEY in inputs)
    if pobs.state_dim != state_dim:
        raise SystemExit(f"policy state dim {state_dim} != observation {pobs.state_dim}")
    server = subprocess.Popen([str(SPLAT_PY), str(ROOT / "twin_b/twin_server.py"), str(a.port)], cwd=ROOT.parent)
    time.sleep(5)
    conn = Client(("localhost", a.port), authkey=b"plug-twin")
    out_dir = ROOT.parent / "outputs/plugs/sim_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for seed in range(a.n):
            writer = None
            if a.video:
                import av
                import cv2

                container = av.open(str(out_dir / f"{name}_seed{seed}.mp4"), "w")
                stream = container.add_stream("libx264", rate=10)
                stream.width, stream.height, stream.pix_fmt = 1280, 512, "yuv420p"
                frame_no = [0]

                def writer(o, stream=stream, container=container, frame_no=frame_no):
                    top = cv2.resize(np.hstack([o["wrist_image"], o["scene_image"]]), (1280, 360))
                    spec = (o["spectogram_values"][:, :, 0] * 255).astype(np.uint8)
                    spec = cv2.applyColorMap(np.ascontiguousarray(spec.T[::-1]), cv2.COLORMAP_VIRIDIS)[..., ::-1]
                    frame = np.vstack([top, cv2.resize(spec, (1280, 152))])
                    tw = o["twin"]
                    state = "in gripper" if not tw["released"] else ["on the hole", "partly in", "SEATED"][tw["plug_state"]]
                    txt = (f"t {frame_no[0] / 10:5.1f}s  plug: {state}  Fz {o['wrench_corrected'][2]:5.1f} N  "
                           f"gripper {o['gripper_state'][0] * 1000:4.1f} mm")  # fmt: skip
                    cv2.putText(frame, "TWIN wrist (policy input)", (8, 22), 0, 0.6, (255, 255, 0), 2)
                    cv2.putText(frame, "TWIN scene camera", (648, 22), 0, 0.6, (255, 255, 0), 2)
                    cv2.putText(frame, txt, (8, 350), 0, 0.6, (0, 255, 255), 2)
                    cv2.putText(frame, "TWIN spectrogram (policy input)", (8, 380), 0, 0.5, (255, 255, 255), 1)
                    frame_no[0] += 1
                    for p in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
                        container.mux(p)

            row = rollout(conn, agent, pobs, seed, writer, offset=not a.no_offset)
            if a.video:
                for p in stream.encode():
                    container.mux(p)
                container.close()
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "events" and not k.startswith("trace")}), flush=True)
    finally:
        conn.send(("close", None))
        server.wait(timeout=30)
    summary = {o: sum(r["outcome"] == o for r in rows) for o in ("seated", "partially in", "not in", "not released")}
    print(name, summary)
    json.dump({"checkpoint": a.checkpoint, "summary": summary, "rollouts": rows}, open(out_dir / f"{name}.json", "w"),
              indent=1, default=str)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
