import numpy as np
import pytest

pd = pytest.importorskip("pandas")
curves_module = pytest.importorskip("robot_imitation_glue.lerobot_dataset.plot_episode_curves")


def fake_episode(n=50):
    force = np.zeros(n)
    force[10:20] = 30.0  # one push
    force[30:35] = 50.0  # a second
    rows = []
    for i in range(n):
        rows.append({
            "episode_index": 0, "timestamp": np.array([0.1 * i + 5.0], np.float32),
            "wrench_corrected": np.array([0, 0, -force[i], 0, 0, 0], np.float32),
            "hole_in_tcp": np.array([0.003, 0.004, 0.1 - 0.002 * i, 0, 0, 1], np.float32),
            "robot_pose": np.array([0, 0, 0.2, 0, 0, 0], np.float32),
            "target_pose": np.array([0, 0, 0.199, 1, 0, 0, 0, 1, 0], np.float32),
            "gripper_state": np.array([0.002], np.float32), "target_gripper": np.array([0.001], np.float32),
        })  # fmt: skip
    return pd.DataFrame(rows)


def test_episode_curves_units_and_summary():
    curves = curves_module.episode_curves(fake_episode())
    assert curves["t"][0] == 0 and curves["t"][-1] == pytest.approx(4.9, abs=1e-4)
    assert curves["force"].max() == pytest.approx(50)
    assert curves["height"][0] == pytest.approx(100) and curves["offset"][0] == pytest.approx(5)
    assert curves["push_mm"][0] == pytest.approx(1, abs=1e-3)
    assert curves["gripper"][0] == pytest.approx(2) and curves["gripper_target"][0] == pytest.approx(1)
    assert np.isnan(curves["seated"]).all()  # not a seat policy
    assert curves_module.summary(curves) == "peak 50 N, contact 1 s, 2 pushes > 20 N, 5 s"


def test_plot_episode_and_overview(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    curves = curves_module.episode_curves(fake_episode())
    label = {"label": "p", "stopped": "time limit 105 s", "comment": "kept pressing"}
    curves_module.plot_episode("fake", 0, curves, label).savefig(tmp_path / "episode.png")
    curves_module.plot_overview("fake", {0: curves}, {0: label}).savefig(tmp_path / "overview.png")
    assert (tmp_path / "episode.png").stat().st_size > 0 and (tmp_path / "overview.png").stat().st_size > 0
