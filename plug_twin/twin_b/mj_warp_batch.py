"""The MuJoCo twin physics (mj_physics.py) batched on the GPU with MuJoCo Warp: many rollouts (candidate parameters x
episodes x seeds) as parallel worlds of ONE model. Used for the fits (fit_mj_physics_warp.py); mj_physics.simulate
stays the CPU reference (equivalence: check_equivalence() below).

Per world: the recorded TCP trajectory (shifted by the world's hole bias), gripper width, release frame, and the
lip / finger parameters (k_lip, f_out, d_pop, rest_h, d_tip, per-segment thresholds). k_dome / k_sheet / friction
are model constants (stage 1). The lip forces and the finger placement are Warp kernels; each 10 Hz frame
(SUBSTEPS physics steps) is one captured CUDA graph.
Differences from the CPU version, by construction equivalent: the plug is parked out of reach until its release
frame (CPU: not simulated), and the fingers are parked out of reach from the release until they have opened (CPU:
finger contacts switched off); no free-air frame skipping (CPU: an optimisation only).

    run_batch(worlds) -> dict of arrays: fz (W, T), partial (W,), seat_start (W,), seated_end (W,), pops (W,),
                         overflow (W,) bitmask (mjw.OverflowType)
    worlds: list of dict(pose (T,6), grip (T,), params dict, seed)
"""

import sys
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mj_physics as mj  # noqa: E402

N_SEG = mj.N_SEG
OUT, TRANSIT, IN = 0, 1, 2
PARK = 0.5  # m above the hole: out of reach


@wp.kernel
def set_fingers(
    frame: wp.array(dtype=int),
    sub: wp.array(dtype=int),
    substeps: int,
    tcp: wp.array2d(dtype=wp.vec3),
    xax: wp.array2d(dtype=wp.vec3),
    zax: wp.array2d(dtype=wp.vec3),
    quat: wp.array2d(dtype=wp.vec4),
    width: wp.array2d(dtype=float),
    release: wp.array(dtype=int),
    d_tip: wp.array(dtype=float),
    free_width: float,
    finger_half_x: float,
    finger_half_z: float,
    fingers_free: wp.array(dtype=int),
    mocap_pos: wp.array2d(dtype=wp.vec3),
    mocap_quat: wp.array2d(dtype=wp.quatf),
):
    w = wp.tid()
    f = frame[0]
    a = wp.max(f - 1, 0)
    u = float(sub[0] + 1) / float(substeps)
    p = (1.0 - u) * tcp[w, a] + u * tcp[w, f]
    x = wp.normalize((1.0 - u) * xax[w, a] + u * xax[w, f])
    z = wp.normalize((1.0 - u) * zax[w, a] + u * zax[w, f])
    q = wp.normalize((1.0 - u) * quat[w, a] + u * quat[w, f])
    wd = (1.0 - u) * width[w, a] + u * width[w, f]
    if f >= release[w] and fingers_free[w] == 0 and wd > free_width:
        fingers_free[w] = 1
    centre = p - (d_tip[w] + finger_half_z) * z
    off = (wp.max(wd, 0.0) / 2.0 + finger_half_x) * x
    pa = centre + off
    pb = centre - off
    if f >= release[w] and fingers_free[w] == 0:  # released, fingers not yet opened: out of reach
        pa = pa + wp.vec3(0.0, 0.0, 3.0 * PARK)
        pb = pb + wp.vec3(0.0, 0.0, 3.0 * PARK)
    mocap_pos[w, 0] = pa
    mocap_pos[w, 1] = pb
    qq = wp.quatf(q[0], q[1], q[2], q[3])  # raw (w, x, y, z), MuJoCo's order (mujoco_warp keeps it)
    mocap_quat[w, 0] = qq
    mocap_quat[w, 1] = qq


@wp.kernel
def place_plugs(
    frame: wp.array(dtype=int),
    release: wp.array(dtype=int),
    place_xy: wp.array(dtype=wp.vec2),
    rest_h: wp.array(dtype=float),
    plug_q: int,
    plug_v: int,
    sheet_q: int,
    released: wp.array(dtype=int),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
):
    w = wp.tid()
    if released[w] == 0 and frame[0] >= release[w]:
        released[w] = 1
        qpos[w, plug_q + 0] = place_xy[w][0]
        qpos[w, plug_q + 1] = place_xy[w][1]
        qpos[w, plug_q + 2] = rest_h[w] + qpos[w, sheet_q]
        qpos[w, plug_q + 3] = 1.0
        qpos[w, plug_q + 4] = 0.0
        qpos[w, plug_q + 5] = 0.0
        qpos[w, plug_q + 6] = 0.0
        for k in range(6):
            qvel[w, plug_v + k] = 0.0


@wp.kernel
def lip_forces(
    frame: wp.array(dtype=int),
    plug: int,
    sheet_q: int,
    sheet_v: int,
    r_lip: float,
    released: wp.array(dtype=int),
    rest_h: wp.array(dtype=float),
    k_lip: wp.array(dtype=float),
    f_out: wp.array(dtype=float),
    d_pop: wp.array(dtype=float),
    thresholds: wp.array2d(dtype=float),
    seg: wp.array2d(dtype=int),
    seated: wp.array(dtype=int),
    partial: wp.array(dtype=int),
    seat_start: wp.array(dtype=int),
    pops: wp.array(dtype=int),
    xpos: wp.array2d(dtype=wp.vec3),
    xmat: wp.array2d(dtype=wp.mat33),
    xipos: wp.array2d(dtype=wp.vec3),
    qpos: wp.array2d(dtype=float),
    xfrc: wp.array2d(dtype=wp.spatial_vectorf),
    qfrc: wp.array2d(dtype=float),
):
    w = wp.tid()
    xfrc[w, plug] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    qfrc[w, sheet_v] = 0.0
    if released[w] == 0:
        return
    R = xmat[w, plug]
    pos = xpos[w, plug]
    com = xipos[w, plug]
    sheet_z = qpos[w, sheet_q]
    any_in_before = int(0)
    for i in range(N_SEG):
        if seg[w, i] != OUT:
            any_in_before = 1
    fsum = float(0.0)
    tx = float(0.0)
    ty = float(0.0)
    popped = int(0)
    snapped = int(0)
    for i in range(N_SEG):
        ang = float(i) * 2.0 * wp.pi / float(N_SEG)
        pt = pos + R @ wp.vec3(r_lip * wp.cos(ang), r_lip * wp.sin(ang), -rest_h[w])
        s = pt[2] - sheet_z
        lifted = s + rest_h[w]
        st = seg[w, i]
        f = float(0.0)
        if st == OUT:
            f = k_lip[w] * wp.max(-s, 0.0)
        elif st == TRANSIT:
            f = -f_out[w]
        else:
            f = -wp.min(k_lip[w] * wp.max(lifted, 0.0), f_out[w])
        # state updates (same order as mj_physics.PlugSim._lip_forces)
        if st == TRANSIT and lifted <= 0.0002:
            seg[w, i] = IN
        if st == TRANSIT and s > 0.0005:
            seg[w, i] = OUT
        if st == IN and lifted > d_pop[w]:
            seg[w, i] = OUT
            popped = 1
        if st == OUT and f > thresholds[w, i]:
            seg[w, i] = TRANSIT
            snapped = 1
        fsum += f
        tx += (pt[1] - com[1]) * f
        ty += -(pt[0] - com[0]) * f
    if popped == 1:
        pops[w] = pops[w] + 1
    if snapped == 1 and any_in_before == 0 and partial[w] < 0:
        partial[w] = frame[0]
    all_through = int(1)
    any_out = int(0)
    for i in range(N_SEG):
        if seg[w, i] == OUT:
            all_through = 0
            any_out = 1
    if all_through == 1 and seated[w] == 0:
        seated[w] = 1
        seat_start[w] = frame[0]
    elif seated[w] == 1 and any_out == 1:
        seated[w] = 0
    xfrc[w, plug] = wp.spatial_vectorf(0.0, 0.0, fsum, tx, ty, 0.0)
    qfrc[w, sheet_v] = -fsum


@wp.kernel
def finger_fz(
    nacon: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    worldid: wp.array(dtype=int),
    force: wp.array(dtype=wp.spatial_vectorf),
    finger_a: int,
    finger_b: int,
    frame: wp.array(dtype=int),
    sub: wp.array(dtype=int),
    acc_from: int,
    acc_n: float,
    fz: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i >= nacon[0] or sub[0] < acc_from:
        return
    g = geom[i]
    on2 = force[i][2]  # world z of the force geom[0] exerts on geom[1] (contact_force, to_world_frame)
    v = float(0.0)
    if g[1] == finger_a or g[1] == finger_b:
        v = on2
    elif g[0] == finger_a or g[0] == finger_b:
        v = -on2
    else:
        return
    wp.atomic_add(fz, worldid[i], frame[0], v / acc_n)


@wp.kernel
def tick(sub: wp.array(dtype=int), frame: wp.array(dtype=int), substeps: int):
    s = sub[0] + 1
    if s >= substeps:
        sub[0] = 0
        frame[0] = frame[0] + 1
    else:
        sub[0] = s


def _frames_arrays(pose, grip, bias_mm, T):
    """per-frame TCP position (hole frame), tool x / z axes, quaternion (w,x,y,z; sign-continuous), width; padded."""
    centre = mj._hole_base() + np.array([bias_mm[0], bias_mm[1], 0.0]) / 1000
    n = len(pose)
    rots = Rotation.from_euler("xyz", pose[:, 3:6])
    mats = rots.as_matrix()
    q = rots.as_quat()[:, [3, 0, 1, 2]]
    for t in range(1, n):
        if q[t] @ q[t - 1] < 0:
            q[t] = -q[t]
    pad = lambda a: np.concatenate([a, np.repeat(a[-1:], T - n, axis=0)]) if T > n else a  # noqa: E731
    return (pad(pose[:, :3] - centre), pad(mats[:, :, 0]), pad(mats[:, :, 2]), pad(q),
            pad(np.asarray(grip, float).ravel()))  # fmt: skip


def run_batch(worlds, substeps=mj.SUBSTEPS_PER_FRAME, base_params=None, naconmax_per_world=96, njmax=1500, trace=False):
    """worlds: list of dict(pose, grip, params, seed). Model constants (k_dome, k_sheet, friction) from base_params
    (default: the worlds' first params)."""
    W = len(worlds)
    T = max(len(w["pose"]) for w in worlds)
    P = [mj._params(w["params"]) for w in worlds]
    base = mj._params(base_params) if base_params is not None else P[0]
    for p in P:
        for k in ("k_dome", "k_sheet", "friction"):
            assert abs(p[k] - base[k]) < 1e-9, f"{k} must be the same in every world (model constant)"
    m = mj.build_model(base)
    m.opt.timestep = mj.DT
    d = mujoco.MjData(m)
    plug_q = m.joint("plug").qposadr[0]
    d.qpos[plug_q : plug_q + 3] = [0.0, 0.0, PARK]  # the plug is parked until its release
    for i in range(2):  # fingers parked too until the first set_fingers
        d.mocap_pos[i] = [0.1 * (i + 1), 0.0, PARK]
    mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    damping = np.repeat(m.dof_damping[None], W, axis=0)  # per world: the plug's damping depends on k_lip
    a = m.joint("plug").dofadr[0]
    damping[:, a : a + 6] = np.stack([mj.plug_damping(p) for p in P])
    mw.dof_damping = wp.array(damping, dtype=float, device="cuda:0")
    dw = mjw.put_data(m, d, nworld=W, nconmax=naconmax_per_world, njmax=njmax)

    tcp, xax, zax, quat, width = (np.stack(a) for a in zip(*[_frames_arrays(w["pose"], w["grip"], (p["bias_x"], p["bias_y"]), T)
                                                              for w, p in zip(worlds, P)]))  # fmt: skip
    release = np.array([mj.release_frame(w["grip"]) for w in worlds])
    place = np.array([tcp[i, release[i], :2] for i in range(W)])
    lim = mj.R_HOLE - mj.R_STEM - 1e-4
    n = np.linalg.norm(place, axis=1, keepdims=True)
    place = np.where(n > lim, place / np.maximum(n, 1e-12) * lim, place)
    thresholds = np.stack([np.exp(np.random.default_rng(w["seed"]).normal(p["mu_in"], p["sigma_in"], N_SEG))
                           for w, p in zip(worlds, P)])  # fmt: skip
    dev = "cuda:0"
    A = lambda a, dt=float: wp.array(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa: E731
    g = dict(
        tcp=A(tcp, wp.vec3), xax=A(xax, wp.vec3), zax=A(zax, wp.vec3), quat=A(quat, wp.vec4), width=A(width),
        release=A(release, int), place=A(place, wp.vec2), rest_h=A([p["rest_h"] / 1000 for p in P]),
        d_tip=A([p["d_tip"] / 1000 for p in P]), k_lip=A([p["k_lip"] * 1000 for p in P]),
        f_out=A([p["f_out"] for p in P]), d_pop=A([p["d_pop"] / 1000 for p in P]), thresholds=A(thresholds),
        seg=wp.zeros((W, N_SEG), dtype=int, device=dev), seated=wp.zeros(W, dtype=int, device=dev),
        partial=A(-np.ones(W), int), seat_start=A(-np.ones(W), int), pops=wp.zeros(W, dtype=int, device=dev),
        released=wp.zeros(W, dtype=int, device=dev), fingers_free=wp.zeros(W, dtype=int, device=dev),
        fz=wp.zeros((W, T), dtype=float, device=dev), frame=wp.zeros(1, dtype=int, device=dev),
        sub=wp.zeros(1, dtype=int, device=dev),
    )  # fmt: skip
    contact_ids = wp.array(np.arange(dw.naconmax, dtype=np.int32), dtype=wp.int32, device=dev)
    cforce = wp.zeros(dw.naconmax, dtype=wp.spatial_vectorf, device=dev)
    plug = m.body("plug").id
    sheet_q, sheet_v = m.joint("sheet_z").qposadr[0], m.joint("sheet_z").dofadr[0]
    plug_v = m.joint("plug").dofadr[0]
    fa, fb = m.geom("finger_a").id, m.geom("finger_b").id
    acc_n = 10

    def one_frame():
        wp.launch(place_plugs, W, inputs=[g["frame"], g["release"], g["place"], g["rest_h"], plug_q, plug_v, sheet_q,
                                          g["released"], dw.qpos, dw.qvel], device=dev)  # fmt: skip
        for _ in range(substeps):
            wp.launch(set_fingers, W, inputs=[g["frame"], g["sub"], substeps, g["tcp"], g["xax"], g["zax"], g["quat"],
                                              g["width"], g["release"], g["d_tip"], 2 * mj.R_DOME + 0.004,
                                              mj.FINGER_HALF[0], mj.FINGER_HALF[2], g["fingers_free"], dw.mocap_pos,
                                              dw.mocap_quat], device=dev)  # fmt: skip
            wp.launch(lip_forces, W, inputs=[g["frame"], plug, sheet_q, sheet_v, mj.R_LIP, g["released"], g["rest_h"],
                                              g["k_lip"], g["f_out"], g["d_pop"], g["thresholds"], g["seg"],
                                              g["seated"], g["partial"], g["seat_start"], g["pops"], dw.xpos, dw.xmat,
                                              dw.xipos, dw.qpos, dw.xfrc_applied, dw.qfrc_applied], device=dev)  # fmt: skip
            mjw.step(mw, dw)
            mjw.contact_force(mw, dw, contact_ids, True, cforce)
            wp.launch(finger_fz, dw.naconmax, inputs=[dw.nacon, dw.contact.geom, dw.contact.worldid, cforce, fa, fb,
                                                      g["frame"], g["sub"], substeps - acc_n, float(acc_n), g["fz"]],
                      device=dev)  # fmt: skip
            wp.launch(tick, 1, inputs=[g["sub"], g["frame"], substeps], device=dev)

    one_frame()  # frame 0 directly (also compiles the kernels), then the frame is captured as a graph (capturing
    with wp.ScopedCapture(device=dev) as cap:  # records the launches without running them) and replayed
        one_frame()
    tr = []
    for _ in range(T - 1):
        wp.capture_launch(cap.graph)
        if trace:  # debugging: per-frame plug / finger height and contact count of world 0
            tr.append((float(dw.xpos.numpy()[0, plug, 2]), float(dw.mocap_pos.numpy()[0, 0, 2]), int(dw.nacon.numpy()[0]),
                       float(dw.qpos.numpy()[0, sheet_q])))  # fmt: skip
    wp.synchronize_device(dev)
    seated = g["seated"].numpy()
    return {
        "fz": g["fz"].numpy(), "partial": g["partial"].numpy(), "seat_start": g["seat_start"].numpy(),
        "seated_end": seated, "pops": g["pops"].numpy(), "release": release, "T": T,
        "released": g["released"].numpy(), "fingers_free": g["fingers_free"].numpy(),
        "frame": int(g["frame"].numpy()[0]), "naconmax": dw.naconmax, "trace": np.array(tr),
        # per-world overflow bitmask (mjw.OverflowType: e.g. EPA_HORIZON = a contact computed less accurately in one
        # step, NEFC = constraints dropped). EPA is ~1 in 1e9 collision calls here; NEFC must stay 0
        "overflow": dw.overflow.numpy().copy(),
    }  # fmt: skip


def check_equivalence(episode=4, seeds=(1000,), params=None):
    """GPU batch vs the CPU reference on one episode: Fz RMSE between them, partial / seat frames."""
    import json

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import fit_mj_physics as F

    p = params or json.load(open(mj.ROOT / "out/mj_physics.json"))["params"]
    ep = F.EPISODES[episode]
    worlds = [dict(pose=ep.pose, grip=ep.grip, params=p, seed=s) for s in seeds]
    import time

    t0 = time.time()
    gpu = run_batch(worlds)
    t_gpu = time.time() - t0
    for i, s in enumerate(seeds):
        r = mj.simulate(ep.pose, ep.grip, seed=s, params=p)
        n = len(ep.pose)
        a = slice(ep.release, n)
        cpu_partial = next((t for t, k in r["events"] if k == "partial_snap"), None)
        st = r["plug_state"]
        cpu_seat = int(n - np.argmax(st[::-1] != 2)) if st[-1] == 2 else None
        print(f"ep{episode} seed {s}: Fz |gpu-cpu| rmse {np.sqrt(np.mean((gpu['fz'][i, a] - r['fz'][a]) ** 2)):.2f} N "
              f"(peak cpu {r['fz'].max():.0f} gpu {gpu['fz'][i].max():.0f}); partial cpu {cpu_partial} gpu "
              f"{gpu['partial'][i]}; seat cpu {cpu_seat} gpu {gpu['seat_start'][i] if gpu['seated_end'][i] else None}; "
              f"pops cpu {sum(k == 'pop' for _, k in r['events'])} gpu {gpu['pops'][i]}")  # fmt: skip
    print(f"gpu batch time {t_gpu:.1f}s for {len(worlds)} worlds x {gpu['T']} frames")
