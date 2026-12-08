"""Real + sim co-training data for lerobot-train (which samples frames uniformly and has no dataset mixing): one
aggregated dataset with K copies of the real episodes plus all sim episodes, K chosen so that a fraction ~mix_ratio of
the frames is sim. The real dataset's normalization (meta/stats.json, incl. the relative-action statistics),
audio_stats.json and action_representation.json are copied over, as train_dit --mix-dataset-root uses real-data
normalization.

    uv run --frozen python plug_twin/mix_for_lerobot.py <real prepared> <sim prepared> <mix_ratio> <out>
"""

import json
import shutil
import sys
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets


def main():
    real, sim, ratio, out = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
    n_real = json.load(open(real / "meta/info.json"))["total_frames"]
    n_sim = json.load(open(sim / "meta/info.json"))["total_frames"]
    k = max(1, round(n_sim * (1 - ratio) / (ratio * n_real)))
    print(f"real {n_real} frames x {k} + sim {n_sim}: sim fraction {n_sim / (n_sim + k * n_real):.3f}")
    roots = [real] * k + [sim]
    aggregate_datasets(repo_ids=[r.name for r in roots], aggr_repo_id=out.name, roots=roots, aggr_root=out)
    shutil.copy(real / "meta/stats.json", out / "meta/stats.json")
    for f in ("audio_stats.json", "action_representation.json"):
        if (real / f).exists():
            shutil.copy(real / f, out / f)
    json.dump({"real": str(real), "sim": str(sim), "real_copies": k, "target_mix_ratio": ratio,
               "sim_fraction": n_sim / (n_sim + k * n_real)}, open(out / "mix.json", "w"), indent=1)  # fmt: skip


if __name__ == "__main__":
    main()
