"""Diffusion Transformer (DiT) policies with flow matching, next to the behavior-cloning baseline.

Two architectures (`make_dit_policy(architecture=...)`, train_dit --architecture):

- "pooled" (`DiTPolicy`, small): a separate resnet18 per camera, each globally average-pooled to ONE feature vector;
  all features + proprioception + flow time are fused into a single vector that conditions every block of a
  decoder-only transformer through adaLN-Zero (see `AdaLNBlock`).
- "tokens" (`DiTTokenPolicy`, closer to DiT-Block Policy, "The Ingredients for Robotic Diffusion Transformers",
  Dasari et al., https://dit-policy.github.io, github.com/sudeepdasari/dit-policy): a separate GroupNorm resnet18 per
  camera WITHOUT pooling, so every image gives a grid of spatial tokens (stride 32), plus a proprioception token;
  a transformer encoder over these tokens; decoder block i is conditioned (adaLN-Zero) on the mean of encoder layer
  i's output plus the flow time. Their sizes: hidden 512, 6 + 6 blocks, 8 heads, feed-forward 2048, dropout 0.1.

Instead of DDPM (as DiT-Block Policy) both train with flow matching (as in https://github.com/Robot-Learning-Collective/pusht-slim):
the network predicts the constant velocity `action - noise` of the straight path between the noise and the
action chunk, and inference is a handful of Euler steps. This removes the noise schedule and the separate
scheduler object, and gives usable samples in ~10 network evaluations.

Unlike the BC baseline, the policy predicts a *chunk* of `prediction_horizon` future actions at once.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from robot_imitation_glue.baseline.policy import ImageEncoder


class TimestepEncoder(nn.Module):
    """Maps the scalar flow time t in [0,1] to an embedding: sinusoidal features followed by an MLP."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        assert hidden_dim % 2 == 0, "the sinusoidal embedding needs an even dimension"
        half = hidden_dim // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000.0) * torch.arange(half).float() / half))
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # the frequencies are the usual diffusion ones, which assume timesteps in [0, 1000]; our flow time lives
        # in [0,1] so we rescale it, otherwise all but the highest frequency channels are constant.
        x = (1000.0 * t)[:, None] * self.freqs[None, :]
        return self.mlp(torch.cat([torch.sin(x), torch.cos(x)], dim=-1))


class AdaLNBlock(nn.Module):
    """Transformer block with adaLN-Zero conditioning (Peebles & Xie, DiT).

    The conditioning vector is projected to 6 modulation parameters: a (shift, scale) pair for the layer norm of
    each sublayer and a gate that scales the output of each residual branch. The projection is zero-initialized,
    which is the "Zero" of adaLN-Zero: at initialization scale=shift=gate=0, so every block is exactly the
    identity and the network starts as a well-behaved shallow model that grows depth as the gates open. This is
    the stability ingredient of the DiT-Policy paper.
    """

    def __init__(self, hidden_dim: int, n_heads: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        # affine parameters are disabled, the (shift, scale) below take their role
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attention = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_ratio * hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * hidden_dim, hidden_dim),
        )
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))
        nn.init.zeros_(self.adaln_modulation[1].weight)
        nn.init.zeros_(self.adaln_modulation[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """x: (B, T, hidden_dim) action tokens, cond: (B, hidden_dim) conditioning vector."""
        # (B, 1, hidden_dim) each, so they broadcast over the action tokens
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln_modulation(cond).unsqueeze(1).chunk(6, dim=-1)

        h = self.norm1(x) * (1 + scale1) + shift1
        h, _ = self.attention(h, h, h, need_weights=False)
        x = x + gate1 * self.dropout(h)

        h = self.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * self.dropout(self.mlp(h))


class FinalLayer(nn.Module):
    """adaLN-Zero output head: modulated layer norm + a zero-initialized linear to the action dimension."""

    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        self.linear = nn.Linear(hidden_dim, action_dim)
        for layer in (self.adaln_modulation[1], self.linear):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaln_modulation(cond).unsqueeze(1).chunk(2, dim=-1)
        return self.linear(self.norm(x) * (1 + scale) + shift)


class FlowMatchingPolicy(nn.Module):
    """The flow-matching loss and sampler, shared by the DiT architectures. Subclasses implement
    `encode_observation(images, proprio)` (whatever does not depend on the flow time, computed once per sample)
    and `predict_velocity(noisy_actions, t, encoded)`, and set `prediction_horizon` and `action_dim`."""

    def forward(
        self, noisy_actions: torch.Tensor, t: torch.Tensor, images: dict[str, torch.Tensor], proprio: torch.Tensor
    ) -> torch.Tensor:
        """noisy_actions: (B, horizon, action_dim), t: (B,), images: dict of (B,3,H,W) tensors in [0,1],
        proprio: (B, proprio_dim) normalized. Returns the predicted velocity, shaped like `noisy_actions`."""
        return self.predict_velocity(noisy_actions, t, self.encode_observation(images, proprio))

    def compute_loss(
        self,
        images: dict[str, torch.Tensor],
        proprio: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Flow matching loss on normalized action chunks.

        We sample a flow time t ~ U(0,1) and a Gaussian noise chunk, interpolate linearly between them
        (`x_t = (1-t) * noise + t * actions`) and regress the velocity of that straight path, which is the
        constant `actions - noise`.

        `mask` is a (B, horizon) float tensor that is 0 for timesteps beyond the end of the episode. The loss is
        the *mean* over the valid entries, so it stays on the same scale as an unmasked mean.
        """
        t = torch.rand(actions.shape[0], device=actions.device)
        noise = torch.randn_like(actions)
        x_t = (1 - t[:, None, None]) * noise + t[:, None, None] * actions
        velocity = self.forward(x_t, t, images, proprio)

        error = nn.functional.mse_loss(velocity, actions - noise, reduction="none")
        if mask is None:
            return error.mean()
        mask = mask[..., None]
        return (error * mask).sum() / (mask.expand_as(error).sum().clamp(min=1.0))

    @torch.no_grad()
    def sample(self, images: dict[str, torch.Tensor], proprio: torch.Tensor, n_steps: int = 10) -> torch.Tensor:
        """Integrate the flow from noise to an action chunk with `n_steps` Euler steps of size 1/n_steps.

        Returns a (B, prediction_horizon, action_dim) tensor of normalized actions.
        """
        batch_size = proprio.shape[0]
        encoded = self.encode_observation(images, proprio)
        x = torch.randn(batch_size, self.prediction_horizon, self.action_dim, device=proprio.device)
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t = torch.full((batch_size,), step * dt, device=proprio.device)
            x = x + dt * self.predict_velocity(x, t, encoded)
        return x


class DiTPolicy(FlowMatchingPolicy):
    """The "pooled" DiT: predicts a chunk of `prediction_horizon` normalized actions with a flow-matching diffusion
    transformer conditioned on one fused observation vector.

    The network is the velocity field of the flow: it maps (noisy action chunk, flow time, observation) to the
    velocity that transports the noise to the action chunk.
    """

    def __init__(
        self,
        camera_keys: list[str],
        proprio_dim: int,
        action_dim: int,
        prediction_horizon: int = 16,
        hidden_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        pretrained_backbone: bool = False,
        architecture: str = "pooled",
    ):
        super().__init__()
        assert architecture == "pooled", architecture
        assert len(camera_keys) > 0, "the policy needs at least one camera"
        # keep the config around so that a checkpoint can be loaded without knowing the hyperparameters
        self.config = {
            "architecture": "pooled",
            "camera_keys": list(camera_keys),
            "proprio_dim": proprio_dim,
            "action_dim": action_dim,
            "prediction_horizon": prediction_horizon,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
        }
        self.camera_keys = list(camera_keys)
        self.action_dim = action_dim
        self.prediction_horizon = prediction_horizon

        # one resnet18 per camera, as in the DiT-Policy paper. A ModuleList instead of a ModuleDict, because the
        # lerobot camera keys contain dots.
        self.encoders = nn.ModuleList([ImageEncoder(hidden_dim, pretrained_backbone) for _ in self.camera_keys])
        self.state_encoder = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.timestep_encoder = TimestepEncoder(hidden_dim)
        # all cameras + proprioception + flow time are fused into the single adaLN conditioning vector
        self.cond_proj = nn.Sequential(
            nn.Linear((len(self.camera_keys) + 2) * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.action_pos_emb = nn.Parameter(torch.zeros(1, prediction_horizon, hidden_dim))
        nn.init.normal_(self.action_pos_emb, std=0.02)
        self.blocks = nn.ModuleList([AdaLNBlock(hidden_dim, n_heads) for _ in range(n_layers)])
        self.final_layer = FinalLayer(hidden_dim, action_dim)

    def encode_observation(self, images: dict[str, torch.Tensor], proprio: torch.Tensor) -> torch.Tensor:
        """The camera and proprioception features. They do not depend on the flow time, so the sampler encodes
        the observation once and reuses it for every Euler step (the resnets dominate the inference cost)."""
        features = [encoder(images[key]) for key, encoder in zip(self.camera_keys, self.encoders)]
        features.append(self.state_encoder(proprio))
        return torch.cat(features, dim=-1)

    def predict_velocity(self, noisy_actions: torch.Tensor, t: torch.Tensor, obs_features: torch.Tensor):
        """noisy_actions: (B, horizon, action_dim), t: (B,), obs_features from `encode_observation`."""
        cond = self.cond_proj(torch.cat([obs_features, self.timestep_encoder(t)], dim=-1))
        x = self.action_proj(noisy_actions) + self.action_pos_emb
        for block in self.blocks:
            x = block(x, cond)
        return self.final_layer(x, cond)


def _groupnorm_resnet18(pretrained: bool) -> nn.Module:
    """resnet18 with GroupNorm (16 groups), as DiT-Block Policy's `resnet_gn_nopool`: ImageNet conv weights and the
    BatchNorm affine parameters as GroupNorm affine parameters (the running statistics are dropped)."""
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(norm_layer=lambda channels: nn.GroupNorm(16, channels))
    if pretrained:
        state = ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
        drop = ("running_mean", "running_var", "num_batches_tracked")
        model.load_state_dict({k: v for k, v in state.items() if not k.endswith(drop)}, strict=False)
    return model


class SpatialImageEncoder(nn.Module):
    """(B,3,H,W) image in [0,1] -> (B, ceil(H/32) * ceil(W/32), 512) spatial tokens: a resnet18 without its average
    pool and classifier."""

    TOKEN_DIM = 512

    def __init__(self, pretrained_backbone: bool = False):
        super().__init__()
        from robot_imitation_glue.baseline.policy import IMAGENET_MEAN, IMAGENET_STD

        backbone = _groupnorm_resnet18(pretrained_backbone)
        self.trunk = nn.Sequential(*list(backbone.children())[:-2])  # up to layer4
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.trunk((image - self.mean) / self.std)  # (B, 512, h, w)
        return features.flatten(2).transpose(1, 2)


def _sinusoidal_positions(n_tokens: int, dim: int, device) -> torch.Tensor:
    """(1, n_tokens, dim) fixed sinusoidal encoding of the token index (as DiT-Block Policy's encoder)."""
    position = torch.arange(n_tokens, device=device, dtype=torch.float32)[:, None]
    freqs = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    encoding = torch.zeros(n_tokens, dim, device=device)
    encoding[:, 0::2] = torch.sin(position * freqs)
    encoding[:, 1::2] = torch.cos(position * freqs)
    return encoding[None]


class DiTTokenPolicy(FlowMatchingPolicy):
    """The "tokens" DiT, closer to DiT-Block Policy (see the module docstring), trained with flow matching.

    Observation tokens: every camera's spatial resnet tokens (+ a learned per-camera embedding) and one
    proprioception token, with a sinusoidal position encoding; a transformer encoder (post-norm, as theirs) over
    them. Decoder: `n_layers` adaLN-Zero blocks over the action tokens; block i is conditioned on
    mean(encoder layer i output) + time embedding, the output layer on the last encoder layer. The encoder does not
    depend on the flow time, so the sampler runs it once per chunk."""

    def __init__(
        self,
        camera_keys: list[str],
        proprio_dim: int,
        action_dim: int,
        prediction_horizon: int = 16,
        hidden_dim: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        pretrained_backbone: bool = False,
        architecture: str = "tokens",
    ):
        super().__init__()
        assert architecture == "tokens", architecture
        assert len(camera_keys) > 0, "the policy needs at least one camera"
        self.config = {
            "architecture": "tokens",
            "camera_keys": list(camera_keys),
            "proprio_dim": proprio_dim,
            "action_dim": action_dim,
            "prediction_horizon": prediction_horizon,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "ff_dim": ff_dim,
            "dropout": dropout,
        }
        self.camera_keys = list(camera_keys)
        self.action_dim = action_dim
        self.prediction_horizon = prediction_horizon

        self.encoders = nn.ModuleList([SpatialImageEncoder(pretrained_backbone) for _ in self.camera_keys])
        token_dim = SpatialImageEncoder.TOKEN_DIM
        self.image_proj = nn.Identity() if token_dim == hidden_dim else nn.Linear(token_dim, hidden_dim)
        self.camera_emb = nn.Parameter(torch.zeros(len(self.camera_keys), hidden_dim))
        nn.init.normal_(self.camera_emb, std=0.02)
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.encoder_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    hidden_dim, n_heads, ff_dim, dropout, activation="gelu", batch_first=True, norm_first=False
                )
                for _ in range(n_layers)
            ]
        )

        self.timestep_encoder = TimestepEncoder(hidden_dim)
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, action_dim), nn.GELU(approximate="tanh"), nn.Linear(action_dim, hidden_dim)
        )
        self.action_pos_emb = nn.Parameter(torch.zeros(1, prediction_horizon, hidden_dim))
        nn.init.normal_(self.action_pos_emb, std=0.02)
        self.blocks = nn.ModuleList(
            [AdaLNBlock(hidden_dim, n_heads, mlp_ratio=ff_dim // hidden_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_layer = FinalLayer(hidden_dim, action_dim)

    def encode_observation(self, images: dict[str, torch.Tensor], proprio: torch.Tensor) -> list[torch.Tensor]:
        """The mean of every encoder layer's output tokens: (B, hidden_dim) per layer."""
        tokens = [
            self.image_proj(encoder(images[key])) + self.camera_emb[i]
            for i, (key, encoder) in enumerate(zip(self.camera_keys, self.encoders))
        ]
        tokens.append(self.proprio_proj(proprio)[:, None])
        x = torch.cat(tokens, dim=1)
        x = x + _sinusoidal_positions(x.shape[1], x.shape[2], x.device)
        means = []
        for layer in self.encoder_layers:
            x = layer(x)
            means.append(x.mean(dim=1))
        return means

    def predict_velocity(self, noisy_actions: torch.Tensor, t: torch.Tensor, encoded: list[torch.Tensor]):
        time = self.timestep_encoder(t)
        x = self.action_proj(noisy_actions) + self.action_pos_emb
        for block, layer_mean in zip(self.blocks, encoded):
            x = block(x, layer_mean + time)
        return self.final_layer(x, encoded[-1] + time)


ARCHITECTURES = {"pooled": DiTPolicy, "tokens": DiTTokenPolicy}


def make_dit_policy(architecture: str = "pooled", **config) -> FlowMatchingPolicy:
    """The DiT of `architecture` ("pooled" or "tokens"); also the policy_class for loading a checkpoint (its config
    holds the architecture; checkpoints from before the "tokens" DiT are "pooled")."""
    return ARCHITECTURES[architecture](architecture=architecture, **config)
