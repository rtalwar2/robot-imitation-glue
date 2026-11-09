"""TwinEnv as a local server, so a policy in the repo's uv environment (lerobot, torch 2.11) can drive the twin that
runs in ~/tools/splat_env (gsplat, MuJoCo, torch 2.15). Requests over multiprocessing.connection (localhost):
    ("reset", {start_episode, seed, params_index, start_offset (4x4 or None)}) -> observation
    ("step", (target 4x4, target gripper m)) -> observation
    ("close", None)
Observations are TwinEnv's dicts (numpy arrays, plus "twin" info and "hole_pose").

    ~/tools/splat_env: python plug_twin/twin_b/twin_server.py [port=6011]
"""

import sys
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_demos  # noqa: E402
import twin_env  # noqa: E402

AUTHKEY = b"plug-twin"


def serve(port):
    ensemble = sim_demos.params_ensemble()
    with Listener(("localhost", port), authkey=AUTHKEY) as listener:
        print(f"twin server on {port}", flush=True)
        with listener.accept() as conn:
            env = None
            while True:
                cmd, arg = conn.recv()
                if cmd == "close":
                    break
                if cmd == "reset":
                    p = arg.get("params_index")
                    env = twin_env.TwinEnv(arg["start_episode"], seed=arg["seed"],
                                           params=None if p is None else ensemble[p])  # fmt: skip
                    z = np.load(f"{twin_env.CACHE}/ep{arg['start_episode']}.npz")
                    start = np.eye(4)
                    from scipy.spatial.transform import Rotation

                    pose0 = z["pose"][0].astype(float)
                    start[:3, :3] = Rotation.from_euler("xyz", pose0[3:6]).as_matrix()
                    start[:3, 3] = pose0[:3]
                    D = arg.get("start_offset")
                    if D is not None:
                        start[:3, 3] += np.asarray(D)[:3, 3]
                        start[:3, :3] = np.asarray(D)[:3, :3] @ start[:3, :3]
                    obs = env.reset(start_pose=start)
                elif cmd == "step":
                    obs = env.step(*arg)
                else:
                    raise ValueError(cmd)
                obs["hole_pose"] = env.hole_pose
                conn.send(obs)


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 6011)
