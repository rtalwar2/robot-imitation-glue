"""The protocol's privilege test, wiping version: how well does each policy input predict the load cell?

    python input_check.py --dataset ../datasets/wipe_sim/wipe_train_200 --out ../outputs/wipe_sim/input_check

Target: the load-cell force, on frames in contact (load > 1 N, where the band matters). Inputs, each with the
previous frame as well (the policy's n_obs_steps = 2):
  pose + goal      tcp pose (6) + area corners (12): proprioception and the goal, no force
  F/T              the wrist wrench (6)
  pose + goal + F/T   the full observation.state the policy gets
  image            frozen ImageNet ResNet-18 features of the wrist image (512, global average pool)
  state + image    everything the policy sees
Models: ridge (linear) and a small MLP, fit on 80% of the EPISODES, R^2 on the other 20%. Since 2026-10-26 F/T is
an input in both arms (the user's hypothesis: the load cell as an auxiliary target teaches the policy to USE its
F/T), so "F/T predicts the load" is expected; the rows without F/T say whether the force is privileged w.r.t.
the rest of the observation.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

POSE_GOAL = np.r_[0:6, 12:24]
FT = np.r_[6:12]


def load_frames(root: Path) -> dict:
    tables = [pq.read_table(f) for f in sorted((root / "data").glob("*/*.parquet"))]
    col = lambda name: np.concatenate([np.stack(t[name].to_numpy(zero_copy_only=False)) for t in tables])  # noqa: E731
    img = [x for t in tables for x in t["observation.images.wrist_image"].to_pylist()]
    return {"state": col("observation.state"), "inst": col("instrumentation"),
            "ep": np.concatenate([t["episode_index"].to_numpy() for t in tables]),
            "frame": np.concatenate([t["frame_index"].to_numpy() for t in tables]), "img": img}


def image_features(items: list, root: Path, device: str) -> np.ndarray:
    import torchvision
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
    out = []
    for i in range(0, len(items), 256):
        batch = []
        for it in items[i:i + 256]:
            im = Image.open(io.BytesIO(it["bytes"])) if it.get("bytes") else Image.open(root / it["path"])
            batch.append(torch.from_numpy(np.asarray(im.convert("RGB"))).permute(2, 0, 1))
        x = (torch.stack(batch).float().to(device) / 255.0 - mean) / std
        with torch.no_grad():
            out.append(net(x).cpu().numpy())
    return np.concatenate(out)


def with_previous(x: np.ndarray, ep: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """[x_t, x_{t-1}] (x_{t-1} = x_t on an episode's first frame, as lerobot pads)."""
    prev = np.roll(x, 1, axis=0)
    first = frame == 0
    prev[first] = x[first]
    return np.concatenate([x, prev], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, default=20000, help="contact frames used (random subset)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = load_frames(args.dataset)
    order = np.lexsort((d["frame"], d["ep"]))
    for k in ("state", "inst", "ep", "frame"):
        d[k] = d[k][order]
    d["img"] = [d["img"][i] for i in order]
    load = d["inst"][:, 0]

    rng = np.random.default_rng(0)
    eps = np.unique(d["ep"])
    test_eps = rng.choice(eps, max(1, len(eps) // 5), replace=False)
    contact = np.nonzero(load > 1.0)[0]
    if len(contact) > args.max_frames:
        contact = np.sort(rng.choice(contact, args.max_frames, replace=False))
    test = np.isin(d["ep"][contact], test_eps)
    print(f"{len(eps)} episodes, {len(contact)} contact frames ({test.sum()} held out); load mean {load[contact].mean():.1f} N, "
          f"std {load[contact].std():.1f} N", flush=True)

    s = d["state"]
    pose_goal = with_previous(s[:, POSE_GOAL], d["ep"], d["frame"])[contact]
    ft = with_previous(s[:, FT], d["ep"], d["frame"])[contact]
    feats = image_features([d["img"][i] for i in contact], args.dataset, args.device)
    prev_idx = np.maximum(contact - 1, 0)
    prev_idx[d["frame"][contact] == 0] = contact[d["frame"][contact] == 0]
    feats_prev = image_features([d["img"][i] for i in prev_idx], args.dataset, args.device)
    image = np.concatenate([feats, feats_prev], 1)
    groups = {"pose + goal": pose_goal, "F/T": ft, "pose + goal + F/T (state)": np.concatenate([pose_goal, ft], 1),
              "image": image, "state + image": np.concatenate([pose_goal, ft, image], 1)}
    y = load[contact]
    rows = {}
    for name, x in groups.items():
        r = {}
        for model_name, model in (("ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15)))),
                                  ("mlp", make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256), alpha=1e-3, max_iter=300,
                                                                                       early_stopping=True, random_state=0)))):
            model.fit(x[~test], y[~test])
            pred = model.predict(x[test])
            r[model_name] = {"r2": round(float(r2_score(y[test], pred)), 3),
                             "mae_N": round(float(np.abs(pred - y[test]).mean()), 2)}
        rows[name] = r
        print(f"{name:28s} ridge R2 {r['ridge']['r2']:6.3f} (MAE {r['ridge']['mae_N']:5.2f} N)   "
              f"MLP R2 {r['mlp']['r2']:6.3f} (MAE {r['mlp']['mae_N']:5.2f} N)", flush=True)
    (args.out / "input_check.json").write_text(json.dumps(
        {"dataset": str(args.dataset), "contact_frames": int(len(contact)), "held_out_episodes": int(len(test_eps)),
         "load_std_N": round(float(y.std()), 2), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
