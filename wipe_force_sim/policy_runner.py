"""Run a trained checkpoint in the wiping sim through the robot's inference path (LerobotAgent).

The input is policy_obs.PolicyObservation's dict (observation.state, observation.eef_pose, wrist image). LerobotAgent
caches observation.eef_pose when it predicts a chunk and turns the relative actions back into absolute
[xyz, rot6d] targets, as on the rig. The instrumented arms' load channel is split off here (`last_aux`, for logging);
the env only gets the 9 pose dims, as LerobotAgent(n_env_action_dims=9) would on the rig.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from loguru import logger  # noqa: E402

from policy_obs import EEF_POSE_KEY, STATE_KEY, WRIST_KEY  # noqa: E402
from robot_imitation_glue.agents.lerobot_agent import LerobotAgent, make_lerobot_policy  # noqa: E402

logger.remove()  # LerobotAgent logs two timing lines per step
logger.add(sys.stderr, level="WARNING")


def observation_preprocessor(pobs: dict) -> dict:
    """numpy policy observation -> batched tensors; the image uint8 HWC -> float CHW in [0, 1] (as decoded video)."""
    img = torch.from_numpy(np.ascontiguousarray(pobs[WRIST_KEY])).float().div(255.0).permute(2, 0, 1)
    return {WRIST_KEY: img.unsqueeze(0),
            STATE_KEY: torch.from_numpy(pobs[STATE_KEY]).float().unsqueeze(0),
            EEF_POSE_KEY: torch.from_numpy(pobs[EEF_POSE_KEY]).float().unsqueeze(0)}


class PolicyRunner:
    def __init__(self, checkpoint: Path, num_inference_steps: int = 10, device: str = "cuda", env_action_dims: int = 9,
                 n_action_steps: int | None = None):
        """n_action_steps: actions executed per predicted chunk (None = the checkpoint's, 8); 1 = re-plan every step
        (REPORT §13). The diffusion policy's action queue and chunk slice both read config.n_action_steps."""
        policy, pre, post = make_lerobot_policy(str(checkpoint), device=device)
        policy.config.num_inference_steps = num_inference_steps
        policy.diffusion.num_inference_steps = num_inference_steps
        if n_action_steps is not None:
            assert 1 <= n_action_steps <= policy.config.horizon - policy.config.n_obs_steps + 1
            policy.config.n_action_steps = n_action_steps
        self.n_action_steps = policy.config.n_action_steps
        self.agent = LerobotAgent(policy, device, observation_preprocessor, pre, post)
        self.action_dims = policy.config.output_features["action"].shape[0]
        self.env_action_dims = env_action_dims
        self.last_aux: np.ndarray | None = None
        torch.manual_seed(0)

    def reset(self, seed: int | None = None):
        self.agent.reset()
        self.last_aux = None
        if seed is not None:
            torch.manual_seed(seed)  # the diffusion noise: rollouts are reproducible per scene

    def __call__(self, pobs: dict) -> np.ndarray:
        action = self.agent.get_action(pobs)
        self.last_aux = action[self.env_action_dims:] if self.action_dims > self.env_action_dims else None
        return action[:self.env_action_dims]
