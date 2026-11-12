"""Sim demos from twin B: the real demos' motions, perturbed and adapted to the twin's plug, run closed-loop in
TwinEnv, so every frame (wrist / scene image, spectrogram, wrench, plug state) is the twin's answer to the motion.

The scripted expert ("demo-tracking with recovery"), per sim episode:
- source: one real demo's target trajectory (target_pose, target_gripper of the raw dataset)
- start offset: the targets before the release are shifted by a random offset (xy +-START_XY_MM, z +-START_Z_MM,
  yaw/tilt +-START_DEG) that decays to zero RECOVER_BEFORE_RELEASE frames before the release -> recovery data
- pushes: the demo's push cycles (Fz > 5 N runs, each with the retract before it) are played in order; after each cycle
  the expert checks the twin: seated -> on to the demo's ending (retract, lift); not seated and no cycles left ->
  replay the demo's last cycle (up to MAX_EXTRA times). Jumps in the source are blended over BLEND frames.
- the operator's technique (README, M1-S data: every partly-in -> seated push landed 15-19 mm off-centre): once the
  plug is PARTLY IN, every following cycle is shifted in xy so its deepest point lands OPPOSITE_MM from the plug centre
  on the side opposite the one that went in (the hazard twin records the side of the push that made it partly in).
- physics: one of the leave-one-out fits' parameter sets (fit_mj_physics_warp: the parameters are not identifiable
  from 6 demos, so the twin samples the fits as an ensemble) or the full fit, and a random lip seed
The episode's seat label is the twin's own seat frame.

    ~/tools/splat_env: python plug_twin/twin_b/sim_demos.py <n_episodes> [first_seed=0] [out_dir=out/sim_demos]
outputs: <out_dir>/ep{seed:05d}.npz
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "datasets/plugs_big_round_black_2026-11-06_sensors_light"
OUT = ROOT / "out/sim_demos"
SOURCE_EPISODES = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11]  # the real training set (ep7, the stress case, is not in it)
START_XY_MM, START_Z_MM, START_DEG = 8.0, 5.0, 3.0
RECOVER_BEFORE_RELEASE = 15
BLEND = 8
MAX_EXTRA = 6
DEEPER_MM = 1.0  # each repeated push goes this much deeper than the previous one (a human pushes harder) ...
OPPOSITE_MM = 16.0
MAX_PUSH_N = 95.0  # ... until a push reached this model force (k (z_c - TCP z), the hazard's force; demos peak
# at 64-97 N on the pushes that got the plug partly in)
PUSH_N = 5.0


def load_demo(ep):
    files = sorted(glob.glob(f"{RAW}/data/*/*.parquet"))
    d = pd.concat(pd.read_parquet(f, columns=["episode_index", "frame_index", "target_pose", "target_gripper",
                                              "wrench_corrected", "gripper_state"]) for f in files)  # fmt: skip
    e = d[d.episode_index == ep].sort_values("frame_index")
    tp = np.stack(e.target_pose).astype(float)
    T = np.zeros((len(tp), 4, 4))
    for i, v in enumerate(tp):
        x = v[3:6] / np.linalg.norm(v[3:6])
        y = v[6:9] - x * (x @ v[6:9])
        y /= np.linalg.norm(y)
        T[i] = np.eye(4)
        T[i, :3, :3] = np.column_stack([x, y, np.cross(x, y)])
        T[i, :3, 3] = v[:3]
    grip = np.stack(e.target_gripper).ravel().astype(float)
    fz = np.stack(e.wrench_corrected)[:, 2]
    width = np.stack(e.gripper_state).ravel()
    release = int(np.argmax(width * 1000 > np.median(width[:40] * 1000) + 3))
    c = fz > PUSH_N
    on = np.flatnonzero(c[1:] & ~c[:-1]) + 1
    off = np.flatnonzero(~c[1:] & c[:-1]) + 1
    on = on[on > release]
    off = np.array([next((f for f in off if f > o), len(fz) - 1) for o in on])
    starts = np.r_[release, off[:-1]]
    cycles = [(int(a), int(b)) for a, b in zip(starts, off)]
    return {"T": T, "grip": grip, "release": release, "cycles": cycles, "end": len(fz)}


def frame_plan(demo):
    """the source frame indices as a list of segments [(a, b)]: before the release, the cycles, the ending."""
    return [(0, demo["release"])], demo["cycles"], (demo["cycles"][-1][1] if demo["cycles"] else demo["release"])


def blend(prev_T, target_T, k):
    """target pose with the jump from prev_T faded out over BLEND frames (k = frames since the jump)."""
    if prev_T is None or k >= BLEND:
        return target_T
    w = (k + 1) / (BLEND + 1)
    out = np.eye(4)
    out[:3, 3] = (1 - w) * prev_T[:3, 3] + w * target_T[:3, 3]
    r = Slerp([0, 1], Rotation.from_matrix(np.stack([prev_T[:3, :3], target_T[:3, :3]])))(w)
    out[:3, :3] = r.as_matrix()
    return out


def perturbation(rng):
    d = np.eye(4)
    d[:3, 3] = [rng.uniform(-1, 1) * START_XY_MM / 1000, rng.uniform(-1, 1) * START_XY_MM / 1000,
                rng.uniform(-1, 1) * START_Z_MM / 1000]  # fmt: skip
    d[:3, :3] = Rotation.from_euler("xyz", rng.uniform(-1, 1, 3) * START_DEG, degrees=True).as_matrix()
    return d


def params_ensemble():
    sets = []
    loo = ROOT / "out/mj_physics_loo.json"
    if loo.exists():
        sets += [r["params"] for r in json.load(open(loo))["loo"]]
    full = ROOT / "out/mj_physics.json"
    if full.exists():
        sets.append(json.load(open(full))["params"])
    return sets or [None]


def run_episode(seed, render_wrist=True):
    rng = np.random.default_rng(seed)
    src = SOURCE_EPISODES[seed % len(SOURCE_EPISODES)]
    demo = load_demo(src)
    ensemble = params_ensemble()
    p_index = int(rng.integers(len(ensemble)))
    env = twin_env.TwinEnv(src, seed=seed, params=ensemble[p_index], exclude_audio=None, render_wrist=render_wrist)
    D = perturbation(rng)
    rel = demo["release"]
    fade_end = max(rel - RECOVER_BEFORE_RELEASE, 1)
    T0 = demo["T"][0].copy()
    T0[:3, 3] += D[:3, 3]
    T0[:3, :3] = D[:3, :3] @ T0[:3, :3]
    obs = env.reset(start_pose=T0, start_width=demo["grip"][0])
    rec = {k: [] for k in ("wrist_image", "scene_image", "spectogram_values", "robot_pose", "gripper_state",
                           "wrench_corrected", "plug_state", "target_T", "target_gripper")}  # fmt: skip

    def record(o, T, g):
        for k in ("wrist_image", "scene_image", "robot_pose", "gripper_state", "wrench_corrected"):
            rec[k].append(o[k])
        rec["spectogram_values"].append((o["spectogram_values"][:, :, 0] * 255).round().astype(np.uint8))
        rec["plug_state"].append(o["twin"]["plug_state"])
        rec["target_T"].append(T)
        rec["target_gripper"].append(g)

    last_T, jump_from, since_jump = None, None, BLEND

    def emit(T, g):
        nonlocal obs, last_T, since_jump
        T = blend(jump_from, T, since_jump)
        since_jump += 1
        record(obs, T, g)  # the observation this target was chosen at, then the twin's answer
        obs = env.step(T, g)
        last_T = T

    # 1. approach + release, the start offset fading out
    for f in range(1, rel + 1):
        w = max(0.0, 1.0 - f / fade_end)
        T = demo["T"][f].copy()
        T[:3, 3] += w * D[:3, 3]
        T[:3, :3] = Rotation.from_rotvec(w * Rotation.from_matrix(D[:3, :3]).as_rotvec()).as_matrix() @ T[:3, :3]
        emit(T, demo["grip"][f])
    # 2. push cycles, adapted to the twin's plug
    cycles, extra, i = list(demo["cycles"]), 0, 0
    depth, cycle_peak = 0.0, 0.0
    while True:
        if i >= len(cycles):
            if extra >= MAX_EXTRA or not cycles:
                break
            cycles.append(cycles[-1])
            extra += 1
        a, b = cycles[i]
        if i > 0 and cycles[i - 1][1] != a:  # a jump in the source (a repeated cycle): blend
            jump_from, since_jump = last_T, 0
        if i >= len(demo["cycles"]) and cycle_peak < MAX_PUSH_N:
            depth += DEEPER_MM / 1000
        cycle_peak = 0.0
        z_top = demo["T"][a, 2, 3]
        shift = np.zeros(2)
        if obs["twin"]["plug_state"] == 1:  # half in: push the side that is still out
            went_in = next((q for q in reversed(obs["twin"]["pushes"]) if q["to"] == 1), None)
            if went_in is not None:
                ang = np.radians(went_in["side_deg"]) + np.pi
                plug_xy = obs["twin"]["plug_pose"][:2]
                deepest = a + 1 + int(np.argmin(demo["T"][a + 1 : b + 1, 2, 3]))
                shift = plug_xy + OPPOSITE_MM / 1000 * np.array([np.cos(ang), np.sin(ang)]) - demo["T"][deepest, :2, 3]
                jump_from, since_jump = last_T, 0
        for f in range(a + 1, b + 1):
            T = demo["T"][f].copy()
            T[:2, 3] += shift
            T[2, 3] -= depth * np.clip((z_top - T[2, 3]) / 0.004, 0.0, 1.0)  # deeper only where it pushes
            emit(T, demo["grip"][f])
        pushes = obs["twin"]["pushes"]
        cycle_peak = pushes[-1]["peak_model_N"] if pushes else 0.0
        i += 1
        if obs["twin"]["plug_state"] == 2:
            break
    # 3. the ending: the demo's frames after its last push (retract, lift)
    end_from = demo["cycles"][-1][1] if demo["cycles"] else rel
    if cycles and cycles[i - 1][1] != end_from:
        jump_from, since_jump = last_T, 0
    for f in range(end_from + 1, demo["end"]):
        emit(demo["T"][f], demo["grip"][f])
    record(obs, last_T, demo["grip"][-1])
    states = np.array(rec["plug_state"])
    seat = int(np.argmax(states == 2)) if (states == 2).any() else None
    info = {"seed": seed, "source_episode": src, "params_index": p_index, "offset_mm": (D[:3, 3] * 1000).round(2).tolist(),
            "extra_cycles": extra, "seated_frame": seat, "seated_end": bool(states[-1] == 2), "frames": len(states),
            "events": env.events, "hole": np.r_[env.hole_pose[:3, 3], env.hole_pose[:3, 2]].tolist(),
            "pushes": env.physics.hazard.pushes if env.physics.hazard else []}  # fmt: skip
    return rec, info


def save(rec, info, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    T = np.stack(rec["target_T"])
    target_pose = np.column_stack([T[:, :3, 3], T[:, :3, 0], T[:, :3, 1]]).astype(np.float32)
    np.savez_compressed(
        out / f"ep{info['seed']:05d}.npz",
        wrist_image=np.stack(rec["wrist_image"]), scene_image=np.stack(rec["scene_image"]),
        spectogram_values=np.stack(rec["spectogram_values"]), robot_pose=np.stack(rec["robot_pose"]),
        gripper_state=np.stack(rec["gripper_state"]), wrench_corrected=np.stack(rec["wrench_corrected"]),
        plug_state=np.array(rec["plug_state"]), target_pose=target_pose,
        target_gripper=np.array(rec["target_gripper"], np.float32), info=json.dumps(info, default=str),
    )  # fmt: skip


def main():
    n = int(sys.argv[1])
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else OUT
    for seed in range(first, first + n):
        if (out / f"ep{seed:05d}.npz").exists():
            continue
        rec, info = run_episode(seed)
        save(rec, info, out)
        print(json.dumps({k: v for k, v in info.items() if k != "events"}), flush=True)


if __name__ == "__main__":
    main()
