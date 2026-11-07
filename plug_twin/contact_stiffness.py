"""M1 ingredient: the contact stiffness seen by the TCP during pushes (Fz vs TCP z), per push, raw demos only."""

import glob
import json
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "datasets/plugs_big_round_black_2026-11-06_sensors_light"
CONTACT_N = 5.0


def pushes(fz):
    """(start, end) frame ranges where Fz > CONTACT_N."""
    on = fz > CONTACT_N
    edges = np.flatnonzero(np.diff(on.astype(int)))
    starts, ends = list(edges[~on[edges]] + 1), list(edges[on[edges]] + 1)
    if on[0]:
        starts = [0] + starts
    if on[-1]:
        ends = ends + [len(fz)]
    return [(s, e) for s, e in zip(starts, ends) if e - s >= 4]


def main():
    frames = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{ROOT}/data/*/*.parquet")).sort_values("index")
    out = []
    for episode, ep in frames.groupby("episode_index"):
        z = np.stack(ep.robot_pose)[:, 2] * 1000
        fz = np.stack(ep.wrench_corrected)[:, 2]
        gripper = np.stack(ep.gripper_state).reshape(len(ep), -1)[:, 0] * 1000
        for s, e in pushes(fz):
            k = np.argmax(fz[s:e]) + s
            # loading branch: from contact onset to the force peak
            zs, fs = z[s : k + 1], fz[s : k + 1]
            stiffness = np.polyfit(zs, fs, 1)[0] if k - s >= 3 and np.ptp(zs) > 0.2 else float("nan")
            out.append({"episode": int(episode), "start": int(s), "peak_frame": int(k), "peak_fz": float(fz[k]),
                        "z_contact_mm": float(z[s]), "z_peak_mm": float(z[k]), "travel_mm": float(z[s] - z[k]),
                        "stiffness_N_per_mm": float(-stiffness), "gripper_mm": float(gripper[k])})  # fmt: skip
    df = pd.DataFrame(out)
    df.to_csv("plug_twin/out/pushes.csv", index=False)
    pd.set_option("display.width", 160)
    print(df.round(2).to_string(index=False))
    held = df[df.gripper_mm > 15]  # pushing while still holding the plug vs with closed empty fingers
    print("\npushes:", len(df), " with closed fingers:", int((df.gripper_mm < 15).sum()))
    print(
        "stiffness N/mm median (closed fingers):",
        round(df[df.gripper_mm < 15].stiffness_N_per_mm.median(), 1),
        " IQR",
        df[df.gripper_mm < 15].stiffness_N_per_mm.quantile([0.25, 0.75]).round(1).tolist(),
    )
    print(
        "travel mm median:",
        round(df.travel_mm.median(), 2),
        " peak Fz median:",
        round(df.peak_fz.median(), 1),
        " max:",
        round(df.peak_fz.max(), 1),
        " held-plug pushes:",
        len(held),
    )
    json.dump(df.describe().to_dict(), open("plug_twin/out/pushes_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
