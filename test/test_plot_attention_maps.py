import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
attention = pytest.importorskip("robot_imitation_glue.lerobot_dataset.plot_attention_maps")


def test_token_grid_and_frame_figure():
    import matplotlib

    matplotlib.use("Agg")
    from robot_imitation_glue.baseline.dit_policy import make_dit_policy

    policy = make_dit_policy(
        architecture="tokens", camera_keys=["wrist"], proprio_dim=3, action_dim=3, prediction_horizon=4,
        hidden_dim=32, n_layers=2, n_heads=2, ff_dim=64, pooling="attention", pool_queries=3,
    ).eval()  # fmt: skip
    images = {"wrist": torch.rand(1, 3, 90, 160)}
    maps, layout = policy.attention_maps(images, torch.zeros(1, 3))
    assert attention.token_grid(policy.encoders[0], 15, 90, 160) == (0, 3, 5)
    assert attention.token_grid(policy.encoders[0], 10, 90, 160) is None  # fewer tokens than the grid: not a grid
    fig = attention.plot_frame(
        "test", {"wrist": images["wrist"][0]}, maps[-1][0].mean(0), layout, {"wrist": (0, 3, 5)}, ["wrist"]
    )
    assert len(fig.axes) == 1 + 3  # the input + one panel per query
