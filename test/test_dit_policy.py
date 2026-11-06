import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from robot_imitation_glue.baseline.dit_agent import DiTAgent  # noqa: E402
from robot_imitation_glue.baseline.dit_policy import DiTPolicy  # noqa: E402
from robot_imitation_glue.baseline.policy import Normalizer, load_checkpoint, save_checkpoint  # noqa: E402

CAMERA_KEYS = ["observation.images.scene_image", "observation.images.wrist_image"]
PROPRIO_DIM = 7
ACTION_DIM = 7
IMAGE_SIZE = 64
HORIZON = 4


def make_policy():
    # tiny model so the tests run on cpu in seconds
    return DiTPolicy(
        camera_keys=CAMERA_KEYS,
        proprio_dim=PROPRIO_DIM,
        action_dim=ACTION_DIM,
        prediction_horizon=HORIZON,
        hidden_dim=32,
        n_layers=2,
        n_heads=2,
    )


def make_batch(batch_size=2):
    images = {key: torch.rand(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE) for key in CAMERA_KEYS}
    proprio = torch.randn(batch_size, PROPRIO_DIM)
    actions = torch.randn(batch_size, HORIZON, ACTION_DIM)
    return images, proprio, actions


def make_observation():
    return {
        # images are HWC uint8 and of a different resolution than the policy input, as in the real environments
        "img1": np.random.randint(0, 255, (96, 128, 3), dtype=np.uint8),
        "img2": np.random.randint(0, 255, (96, 128, 3), dtype=np.uint8),
        "state": np.random.randn(PROPRIO_DIM).astype(np.float32),
    }


def make_agent(tmp_path, **kwargs):
    checkpoint_path = tmp_path / "policy.ckpt"
    save_checkpoint(
        checkpoint_path,
        make_policy(),
        Normalizer(torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)),
        Normalizer(torch.zeros(ACTION_DIM), torch.ones(ACTION_DIM)),
        IMAGE_SIZE,
    )
    loaded_policy, _, _, image_size, _ = load_checkpoint(checkpoint_path, policy_class=DiTPolicy)
    assert image_size == IMAGE_SIZE
    assert loaded_policy.camera_keys == CAMERA_KEYS
    return DiTAgent(
        checkpoint_path,
        camera_key_mapping={"img1": CAMERA_KEYS[0], "img2": CAMERA_KEYS[1]},
        state_key="state",
        n_sampling_steps=2,
        **kwargs,
    )


def test_policy_forward_pass():
    policy = make_policy()
    images, proprio, actions = make_batch()
    t = torch.rand(actions.shape[0])

    velocity = policy(actions, t, images, proprio)
    assert velocity.shape == actions.shape
    assert torch.all(torch.isfinite(velocity))


def test_adaln_zero_initialization_makes_the_blocks_identity():
    """the zero-initialized modulation projections are what makes it adaLN-*Zero*."""
    policy = make_policy()
    for block in policy.blocks:
        modulation = block.adaln_modulation[1]
        assert torch.all(modulation.weight == 0) and torch.all(modulation.bias == 0)
        hidden_dim = policy.config["hidden_dim"]
        x = torch.randn(2, HORIZON, hidden_dim)
        assert torch.allclose(block(x, torch.randn(2, hidden_dim)), x)
    # the output head is zero-initialized as well, so the predicted velocity starts at zero
    images, proprio, actions = make_batch()
    assert torch.all(policy(actions, torch.rand(2), images, proprio) == 0)


def test_flow_matching_loss_is_a_finite_scalar_with_gradients():
    policy = make_policy()
    images, proprio, actions = make_batch()

    loss = policy.compute_loss(images, proprio, actions)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() >= 0.0

    loss.backward()
    gradients = [p.grad for p in policy.parameters() if p.grad is not None]
    assert gradients, "the loss did not produce any gradient"
    assert any(torch.any(g != 0) for g in gradients)
    assert all(torch.all(torch.isfinite(g)) for g in gradients)


def test_loss_only_averages_over_the_in_episode_timesteps():
    policy = make_policy()
    images, proprio, actions = make_batch(batch_size=2)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])

    torch.manual_seed(0)
    masked_loss = policy.compute_loss(images, proprio, actions, mask)

    # replay the same flow time and noise and check the masked mean by hand
    torch.manual_seed(0)
    t = torch.rand(actions.shape[0])
    noise = torch.randn_like(actions)
    x_t = (1 - t[:, None, None]) * noise + t[:, None, None] * actions
    error = (policy(x_t, t, images, proprio) - (actions - noise)) ** 2
    expected = error[mask.bool()].mean()
    assert torch.allclose(masked_loss, expected, atol=1e-6)

    # an all-ones mask must be identical to no mask at all (same scale, not summed over the horizon)
    torch.manual_seed(0)
    unmasked_loss = policy.compute_loss(images, proprio, actions)
    torch.manual_seed(0)
    assert torch.allclose(unmasked_loss, policy.compute_loss(images, proprio, actions, torch.ones_like(mask)))


def test_sampler_returns_an_action_chunk():
    policy = make_policy()
    images, proprio, _ = make_batch(batch_size=3)

    actions = policy.sample(images, proprio, n_steps=3)
    assert actions.shape == (3, HORIZON, ACTION_DIM)
    assert torch.all(torch.isfinite(actions))


def test_agent_returns_one_action_per_call_and_replans(tmp_path):
    chunk_size = 2
    agent = make_agent(tmp_path, action_chunk_size=chunk_size)

    actions = [agent.get_action(make_observation()) for _ in range(chunk_size)]
    for action in actions:
        assert isinstance(action, np.ndarray)
        assert action.shape == (ACTION_DIM,)
        assert np.all(np.isfinite(action))

    # the whole chunk was consumed, so the next call has to sample a new one
    first_chunk = agent._action_chunk
    agent.get_action(make_observation())
    assert agent._action_chunk is not first_chunk
    assert agent._chunk_index == 1


def test_agent_caches_the_chunk_and_reset_clears_it(tmp_path):
    agent = make_agent(tmp_path, action_chunk_size=3)

    first_action = agent.get_action(make_observation())
    cached_chunk = agent._action_chunk
    second_action = agent.get_action(make_observation())
    # the second action comes from the cached chunk, not from a new sample
    assert agent._action_chunk is cached_chunk
    assert np.allclose(first_action, cached_chunk[0]) and np.allclose(second_action, cached_chunk[1])

    agent.reset()
    assert agent._action_chunk is None and agent._chunk_index == 0
    agent.get_action(make_observation())
    assert agent._action_chunk is not cached_chunk


def test_agent_defaults_to_executing_half_of_the_horizon(tmp_path):
    assert make_agent(tmp_path).action_chunk_size == HORIZON // 2


def _pose_state_and_relative_chunk():
    """a state [xyz, euler, gripper] and a relative [xyz, rot6d, gripper] chunk: identity, then 1 cm along tool z."""
    state = np.array([0.3, -0.2, 0.25, np.pi, 0.2, -0.4, 0.05], dtype=np.float32)
    identity = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0.04]
    forward = [0, 0, 0.01, 1, 0, 0, 0, 1, 0, 0.0]
    return state, torch.tensor([identity, forward] * (HORIZON // 2), dtype=torch.float32)


def test_relative_dit_dataset_and_agent_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("lerobot.processor.se3_relative_action_processor")
    from scipy.spatial.transform import Rotation

    from robot_imitation_glue.baseline.train_dit import DiTDataset

    state, relative = _pose_state_and_relative_chunk()
    rotation = Rotation.from_euler("xyz", state[3:6]).as_matrix()
    absolute = relative.clone().numpy()
    absolute[:, :3] = state[:3] + (rotation @ relative[:, :3].numpy().T).T
    absolute[:, 3:6], absolute[:, 6:9] = rotation[:, 0], rotation[:, 1]

    class FakeLeRobotDataset:
        features = {"img": None, "observation.state": None, "action": None}

        def __getitem__(self, idx):
            return {
                "img": torch.rand(3, 16, 16),
                "observation.state": torch.from_numpy(state),
                "action": torch.from_numpy(absolute),
                "action_is_pad": torch.zeros(HORIZON, dtype=torch.bool),
            }

    dataset = DiTDataset(FakeLeRobotDataset(), ["img"], "observation.state", "action", 8, HORIZON, 1.0, True)
    _, _, actions, _ = dataset[0]
    np.testing.assert_allclose(actions.numpy(), relative.numpy(), atol=1e-5)

    policy = DiTPolicy(["img"], len(state), relative.shape[1], HORIZON, hidden_dim=32, n_layers=2, n_heads=2)
    checkpoint_path = tmp_path / "policy.ckpt"
    save_checkpoint(
        checkpoint_path,
        policy,
        Normalizer(torch.zeros(len(state)), torch.ones(len(state))),
        Normalizer(torch.zeros(relative.shape[1]), torch.ones(relative.shape[1])),
        8,
        extra={"relative_actions": True},
    )
    agent = DiTAgent(checkpoint_path, camera_key_mapping={"img": "img"}, state_key="state")
    assert agent.relative_actions
    monkeypatch.setattr(agent.policy, "sample", lambda *args, **kwargs: relative.unsqueeze(0))
    observation = {"img": np.zeros((16, 16, 3), dtype=np.uint8), "state": state}
    np.testing.assert_allclose(agent._predict_chunk(observation), absolute, atol=1e-5)


def test_absolute_checkpoints_stay_absolute(tmp_path):
    assert not make_agent(tmp_path).relative_actions


def test_relative_dit_with_a_rot6d_reference_key(tmp_path, monkeypatch):
    pytest.importorskip("lerobot.processor.se3_relative_action_processor")
    from robot_imitation_glue.baseline.train_dit import DiTDataset
    from robot_imitation_glue.preprocessing import euler_state_to_rot6d_pose, rot6d_pose_to_se3

    state, relative = _pose_state_and_relative_chunk()
    pose = euler_state_to_rot6d_pose(state)
    se3 = rot6d_pose_to_se3(pose)
    absolute = relative.clone().numpy()
    absolute[:, :3] = se3[:3, 3] + (se3[:3, :3] @ relative[:, :3].numpy().T).T
    absolute[:, 3:6], absolute[:, 6:9] = se3[:3, 0], se3[:3, 1]

    class FakeLeRobotDataset:
        features = {"img": None, "observation.state": None, "action": None, "observation.eef_pose": None}

        def __getitem__(self, idx):
            return {
                "img": torch.rand(3, 16, 16),
                "observation.state": torch.zeros(10),  # relative proprioception: no pose in it
                "observation.eef_pose": torch.from_numpy(pose),
                "action": torch.from_numpy(absolute),
                "action_is_pad": torch.zeros(HORIZON, dtype=torch.bool),
            }

    dataset = DiTDataset(
        FakeLeRobotDataset(), ["img"], "observation.state", "action", 8, HORIZON, 1.0, True, "observation.eef_pose"
    )
    np.testing.assert_allclose(dataset[0][2].numpy(), relative.numpy(), atol=1e-5)

    policy = DiTPolicy(["img"], 10, relative.shape[1], HORIZON, hidden_dim=32, n_layers=2, n_heads=2)
    checkpoint_path = tmp_path / "policy.ckpt"
    save_checkpoint(
        checkpoint_path,
        policy,
        Normalizer(torch.zeros(10), torch.ones(10)),
        Normalizer(torch.zeros(relative.shape[1]), torch.ones(relative.shape[1])),
        8,
        extra={"relative_actions": True, "reference_key": "observation.eef_pose"},
    )
    with pytest.raises(ValueError, match="reference_key"):
        DiTAgent(checkpoint_path, camera_key_mapping={"img": "img"}, state_key="state")
    agent = DiTAgent(checkpoint_path, camera_key_mapping={"img": "img"}, state_key="state", reference_key="eef_pose")
    monkeypatch.setattr(agent.policy, "sample", lambda *args, **kwargs: relative.unsqueeze(0))
    observation = {"img": np.zeros((16, 16, 3), dtype=np.uint8), "state": np.zeros(10, np.float32), "eef_pose": pose}
    np.testing.assert_allclose(agent._predict_chunk(observation), absolute, atol=1e-5)


def _token_policy(camera_keys=("wrist", "audio")):
    from robot_imitation_glue.baseline.dit_policy import make_dit_policy

    return make_dit_policy(
        architecture="tokens", camera_keys=list(camera_keys), proprio_dim=PROPRIO_DIM, action_dim=ACTION_DIM,
        prediction_horizon=HORIZON, hidden_dim=32, n_layers=2, n_heads=2, ff_dim=64, dropout=0.0,
    )  # fmt: skip


def _token_batch(batch_size=2):
    # a 16:9 camera and a spectrogram-shaped input: images of different sizes, each at its own resolution
    images = {"wrist": torch.rand(batch_size, 3, 90, 160), "audio": torch.rand(batch_size, 3, 149, 64)}
    return images, torch.randn(batch_size, PROPRIO_DIM), torch.randn(batch_size, HORIZON, ACTION_DIM)


def test_token_policy_encodes_spatial_tokens_and_samples():
    policy = _token_policy()
    images, proprio, actions = _token_batch()
    tokens = policy.encoders[0](images["wrist"])
    assert tokens.shape == (2, 3 * 5, 512)  # ceil(90/32) x ceil(160/32) spatial tokens of the resnet
    encoded = policy.encode_observation(images, proprio)
    assert len(encoded) == 2 and encoded[0].shape == (2, 32)  # one conditioning vector per encoder layer
    velocity = policy(actions, torch.rand(2), images, proprio)
    assert velocity.shape == actions.shape
    loss = policy.compute_loss(images, proprio, actions)
    loss.backward()
    assert torch.isfinite(loss) and policy.encoders[0].trunk[0].weight.grad is not None
    assert policy.sample(images, proprio, n_steps=2).shape == (2, HORIZON, ACTION_DIM)


def test_token_policy_starts_as_zero_velocity_and_uses_groupnorm():
    policy = _token_policy().eval()
    images, proprio, actions = _token_batch()
    # adaLN-Zero: the final layer is zero-initialised, so the untrained network predicts zero velocity
    assert torch.allclose(policy(actions, torch.rand(2), images, proprio), torch.zeros_like(actions))
    norms = [m for m in policy.encoders[0].modules() if isinstance(m, torch.nn.GroupNorm)]
    assert norms and not any(isinstance(m, torch.nn.BatchNorm2d) for m in policy.encoders[0].modules())


def test_token_checkpoint_round_trip_and_old_pooled_checkpoints(tmp_path):
    from robot_imitation_glue.baseline.dit_policy import DiTTokenPolicy, make_dit_policy

    policy = _token_policy()
    save_checkpoint(
        tmp_path / "tokens.ckpt", policy, Normalizer(torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)),
        Normalizer(torch.zeros(ACTION_DIM), torch.ones(ACTION_DIM)), 0, 0.9,
    )  # fmt: skip
    loaded, _, _, image_size, crop_ratio = load_checkpoint(tmp_path / "tokens.ckpt", policy_class=make_dit_policy)
    assert isinstance(loaded, DiTTokenPolicy) and image_size == 0 and crop_ratio == 0.9
    for a, b in zip(policy.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)
    # a checkpoint saved before the architecture key existed is the pooled DiT
    old = make_policy()
    old.config.pop("architecture")
    save_checkpoint(tmp_path / "old.ckpt", old, Normalizer(torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)),
                    Normalizer(torch.zeros(ACTION_DIM), torch.ones(ACTION_DIM)), IMAGE_SIZE)  # fmt: skip
    assert isinstance(load_checkpoint(tmp_path / "old.ckpt", policy_class=make_dit_policy)[0], DiTPolicy)


def test_native_resolution_keeps_the_aspect_ratio():
    from robot_imitation_glue.baseline.agent import preprocess_image

    image = np.random.randint(0, 255, (180, 320, 3), dtype=np.uint8)
    assert preprocess_image(image, 0, crop_ratio=0.9).shape == (1, 3, 162, 288)
    assert preprocess_image(image, 64).shape == (1, 3, 64, 64)
