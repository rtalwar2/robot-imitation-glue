"""Input check (PLAN §7 step 4): how well does each policy input predict the load cell, on contact frames?

    python input_check.py --dataset ../datasets/wipe_force_sim/wipe_force_100 --out results/input_check

Frames with load > 0.5 N (metrics.CONTACT_N). Inputs, each with the previous frame as well (n_obs_steps = 2):
  pose + goal        relative_eef (9) + area corners (12): proprioception and the goal, no force, no command
  command            the commanded force (1)
  perfect F/T        the sim wrench (6)
  imperfect F/T      the same + the real-sensor error model (the `ft_imperfect` column)
  image              frozen ImageNet ResNet-18 features of the wrist image (512, global average pool)
  state (perfect)    pose + goal + perfect F/T + command: the perfect-F/T arms' observation.state
  state (imperfect)  the same with imperfect F/T
  state (imp.) + image  everything the imperfect-F/T policies see
Two targets: the load (N), and its deviation from the command (load - command), which is what the command alone
cannot tell. Models: ridge and a small MLP, fit on 80% of the EPISODES, R^2 on the other 20%.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import CONTACT_N
from policy_obs import COMMAND, CORNERS, FT, REL, WRIST_KEY


def load_frames(root: Path) -> dict:
    tables = [pq.read_table(f) for f in sorted((root / "data").glob("*/*.parquet"))]
    col = lambda name: np.concatenate([np.stack(t[name].to_numpy(zero_copy_only=False)) for t in tables])  # noqa: E731
    d = {"state": col("observation.state"), "ft_imp": col("ft_imperfect"), "inst": col("instrumentation"),
         "ep": np.concatenate([t["episode_index"].to_numpy() for t in tables]),
         "frame": np.concatenate([t["frame_index"].to_numpy() for t in tables]),
         "index": np.concatenate([t["index"].to_numpy() for t in tables])}
    order = np.argsort(d["index"])
    return {k: v[order] for k, v in d.items()}


def decode_all(root: Path) -> np.ndarray:
    """every frame of the wrist videos, in dataset index order (episodes are appended to the files in order)."""
    out = []
    for f in sorted((root / "videos" / WRIST_KEY).glob("*/*.mp4")):
        with av.open(str(f)) as c:
            out += [fr.to_ndarray(format="rgb24") for fr in c.decode(video=0)]
    return np.stack(out)


def image_features(images: np.ndarray, device: str) -> np.ndarray:
    import torchvision
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
    out = []
    for i in range(0, len(images), 256):
        x = torch.from_numpy(images[i:i + 256]).permute(0, 3, 1, 2).float().to(device)
        with torch.no_grad():
            out.append(net((x / 255.0 - mean) / std).cpu().numpy())
    return np.concatenate(out)


def with_previous(x: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """[x_t, x_{t-1}] (x_{t-1} = x_t on an episode's first frame, as lerobot pads)."""
    prev = np.roll(x, 1, axis=0)
    prev[frame == 0] = x[frame == 0]
    return np.concatenate([x, prev], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = load_frames(args.dataset)
    images = decode_all(args.dataset)
    assert len(images) == len(d["index"]), (len(images), len(d["index"]))
    load, s, fr = d["inst"][:, 0], d["state"], d["frame"]
    contact = np.flatnonzero(load > CONTACT_N)
    rng = np.random.default_rng(0)
    eps = np.unique(d["ep"])
    test_eps = rng.choice(eps, len(eps) // 5, replace=False)
    test = np.isin(d["ep"][contact], test_eps)
    print(f"{len(eps)} episodes, {len(contact)} contact frames ({test.sum()} held out)", flush=True)

    pose_goal = with_previous(s[:, np.r_[REL, CORNERS]], fr)[contact]
    command = s[contact][:, [COMMAND]]
    ft_p = with_previous(s[:, FT], fr)[contact]
    ft_i = with_previous(d["ft_imp"], fr)[contact]
    feats = image_features(images, args.device)
    image = with_previous(feats, fr)[contact]
    groups = {"pose + goal": pose_goal, "command": command, "perfect F/T": ft_p, "imperfect F/T": ft_i, "image": image,
              "state (perfect F/T)": np.c_[pose_goal, ft_p, command],
              "state (imperfect F/T)": np.c_[pose_goal, ft_i, command],
              "state (imperfect F/T) + image": np.c_[pose_goal, ft_i, command, image]}
    targets = {"load": load[contact], "load - command": load[contact] - command[:, 0]}
    rows = {}
    for tname, y in targets.items():
        rows[tname] = {}
        for name, x in groups.items():
            r = {}
            for mname, model in (
                    ("ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15)))),
                    ("mlp", make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256), alpha=1e-3,
                                                                         max_iter=300, early_stopping=True,
                                                                         random_state=0)))):
                model.fit(x[~test], y[~test])
                pred = model.predict(x[test])
                r[mname] = {"r2": round(float(r2_score(y[test], pred)), 3),
                            "mae_N": round(float(np.abs(pred - y[test]).mean()), 3)}
            rows[tname][name] = r
            print(f"{tname:15s} {name:30s} ridge R2 {r['ridge']['r2']:6.3f} (MAE {r['ridge']['mae_N']:5.2f} N)   "
                  f"MLP R2 {r['mlp']['r2']:6.3f} (MAE {r['mlp']['mae_N']:5.2f} N)", flush=True)
    imp_err = d["ft_imp"][contact] - s[contact][:, FT]
    (args.out / "input_check.json").write_text(json.dumps(
        {"dataset": str(args.dataset), "contact_frames": int(len(contact)), "contact_threshold_N": CONTACT_N,
         "held_out_episodes": int(len(test_eps)), "load_sd_N": round(float(load[contact].std()), 3),
         "load_minus_command_sd_N": round(float(targets["load - command"].std()), 3),
         "imperfect_ft_error_sd_contact_frames": np.round(imp_err.std(0), 3).tolist(),
         "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
