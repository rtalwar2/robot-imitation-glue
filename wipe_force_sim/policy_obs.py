"""The policy's observation, built from WipeEnv.observe() exactly as the plug policies build theirs (PLAN §2a).

    observation.state (28) = [relative_eef (9), F/T (6), area corners (12), command (1)]
      relative_eef  the previous control step's tool pose in the current tool frame, xyz + rot6d
                    (preprocessing.relative_rot6d_pose, as eval_plug_policy / prepare_dataset --state relative_eef;
                    the identity [0,0,0, 1,0,0, 0,1,0] on the first step)
      F/T           wrist wrench in the tool frame; perfect, or + the real-sensor error model (ft_noise.FTErrorModel)
      corners       the wipe area's 4 corners in the tool frame (with the scene's localisation error)
      command       the commanded force (N), constant per episode
    observation.eef_pose (9) = absolute tool pose [xyz, rot6d]: only the reference of the relative actions.
    observation.images.wrist_image = the 320 x 180 wrist render.

Call step() exactly once per control step (the F/T error model advances its clock and AR(1) noise per call), and
reset() at every episode start. Collection records the perfect state plus the imperfect wrench (column
`ft_imperfect`); make_variants.py builds the imperfect-F/T dataset from it, so both datasets share every episode.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ft_noise import FTErrorModel
from wipe_env import action_to_pose

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from robot_imitation_glue.preprocessing import relative_rot6d_pose  # noqa: E402

STATE_KEY, EEF_POSE_KEY, WRIST_KEY = "observation.state", "observation.eef_pose", "observation.images.wrist_image"
STATE_NAMES = ([f"rel_{n}" for n in ["x", "y", "z", "r11", "r21", "r31", "r12", "r22", "r32"]]
               + ["fx", "fy", "fz", "tx", "ty", "tz"]
               + [f"corner{i}_{a}" for i in range(4) for a in "xyz"]
               + ["command_N"])
POSE_NAMES = ["x", "y", "z", "r11", "r21", "r31", "r12", "r22", "r32"]
REL, FT, CORNERS, COMMAND = np.r_[0:9], np.r_[9:15], np.r_[15:27], 27
STATE_DIM = len(STATE_NAMES)
assert STATE_DIM == 28


class PolicyObservation:
    def __init__(self, imperfect_ft: bool):
        """imperfect_ft: put the error-model wrench in observation.state (eval of the imperfect arms). The
        error is always computed (step() returns it), so collection gets both from one call."""
        self.imperfect_ft = imperfect_ft
        self.ft_model = FTErrorModel()

    def reset(self, seed: int, start_pose: np.ndarray, command: float):
        """seed: the episode's scene seed (the F/T error is seeded from it); start_pose: observe()["pose"]."""
        self.ft_model.reset(seed, action_to_pose(start_pose)[1])
        self.previous = None
        self.command = float(command)

    def step(self, obs: dict) -> tuple[dict, np.ndarray]:
        """(policy observation, the imperfect wrench (6,)) for one control step."""
        pose = np.asarray(obs["pose"], np.float32)
        previous = pose if self.previous is None else self.previous
        self.previous = pose
        ft_imperfect = self.ft_model.apply(obs["wrench"], action_to_pose(pose)[1])
        ft = ft_imperfect if self.imperfect_ft else np.asarray(obs["wrench"], np.float32)
        state = np.concatenate([relative_rot6d_pose(previous, pose), ft, obs["corners"], [self.command]]).astype(np.float32)
        out = {STATE_KEY: state, EEF_POSE_KEY: pose}
        if "image" in obs:
            out[WRIST_KEY] = obs["image"]
        return out, ft_imperfect
