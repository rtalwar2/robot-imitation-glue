"""
Evaluate a trained plug insertion policy on ur_left: collect_plug_demos.py's cycle with the policy instead of the teleop.

Only an operator at the station runs this (it moves the robot and the gripper, opens the wrist and scene cameras).
Start ~/SensorCommDDS/run_sensors.sh first (the microphone spectrogram):

    python -m robot_imitation_glue.ur5station.plugs.eval_plug_policy --checkpoint <dir>/pretrained_model
    python -m robot_imitation_glue.ur5station.plugs.eval_plug_policy --policy dit --checkpoint <dir>/policy.ckpt

Each cycle (as collect_plug_demos):
1. Enter starts the cycle: pick the PLUG_TYPE plug, F/T bias at home, find the sheet, hover above the hole.
2. Rollout, where the demos had the teleop takeover. The arm holds the hover pose until you press Enter in the
   wrist camera window (s skips the rollout); then the policy runs at FREQUENCY Hz from where the arm is, holding the
   plug, like the demos started. It stops on
     q / space (keyboard, wrist camera window focused)
     |force| > MAX_FORCE_N (the demos pushed up to ~97 N)
     a target more than MAX_TARGET_STEP_M from the previous one (the demos: <= 9 mm per step), or more than
       MAX_DISTANCE_FROM_HOLE_M from the hole
     MAX_ROLLOUT_S
     the policy's own "seated" output (a policy trained with prepare_dataset --seated-labels: an 11th action value)
       above SEATED_THRESHOLD on --seated-steps (SEATED_STEPS) consecutive steps, before the next target is
       executed; --seated-steps 0 never stops on it
   UR5eStation's safety checks (z < 0, reach, gripper up, MAX_TRANSLATION clip) still apply to every target.
3. Label the rollout in the terminal: y = seated, p = partially seated, n = not in, x = discard. With --record
   (default) the rollout is saved as an episode of EVAL_DATASET_DIR with next.success = seated and next.reward =
   OUTCOME_REWARD of the label (1 seated, 0.5 partially seated, 0 not in) on every frame, with the keys of the demos
   (so the same analysis applies), the action being the policy's absolute target and `policy_seated` its seated
   output. Then an optional free-text comment (Enter: none). Label, comment and stop reason go to the cycle's log
   (LOG_DIR) and, for a saved episode, to <dataset>/rollout_labels.jsonl (one line per episode).
4. Enter: o opens the gripper first (if the policy still holds the plug), then the arm lifts LIFT_AFTER_M.

The policy input is built here exactly as `prepare_dataset --action umi --state relative_eef --state-extras
STATE_EXTRAS --audio spectogram_values` built the training data (PolicyObservation): the previous control step's
EEF pose in the frame of the current one (xyz, rot6d) + gripper width + the extras, `observation.eef_pose` as the
reference of the relative actions, the wrist / scene images and the spectrogram. The policy's input dimensions are
checked against it at start.
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import collect_plug_demos as demos
from robot_imitation_glue.ur5station.plugs import pick_lube_hover

PLUG_TYPE = demos.PLUG_TYPE
POLICY = "lerobot"  # "lerobot" (diffusion / diffusion_audio, a pretrained_model dir) or "dit" (policy.ckpt)
CHECKPOINT = None  # e.g. outputs/train/plugs/plugs_light_umi_rel_wrist_scene/checkpoints/last/pretrained_model
DEVICE = "cuda"
# record the scene camera in every rollout, also for policies that do not take it as input: it is the instrumentation
# that can score the rollouts automatically afterwards (seated / partially in / not in; scorer still to be written)
RECORD_SCENE_CAMERA = True
EVAL_DATASET_DIR = f"datasets/eval_plugs_{PLUG_TYPE}_{date.today().isoformat()}"
LOG_DIR = "outputs/plugs/eval"
FREQUENCY = demos.FREQUENCY  # Hz: must be the recording rate, the relative proprioception is one step back
# the training data's prepare_dataset --state-extras (the hole's x, y and normal in the TCP frame, without its noisy z)
STATE_EXTRAS = ["hole_in_tcp:0,1,3,4,5", "wrench_corrected"]
INFERENCE_STEPS = 10  # DDIM denoising steps of a diffusion policy (None: its training value, 100: too slow at 10 Hz)
DIT_SAMPLING_STEPS = 10
RELEASE_WIDTH_M = 0.040  # "o" before the lift opens the gripper to this (the demos released at 36-44 mm)
GRIPPER_DEADBAND_M = 0.002  # policy gripper targets closer than this to the last command are not sent

# rollout limits
# as the bottle protocol (§1.8): 2x the median demo duration rounded up to the next 5 s. The training set
# plugs_light_umi_rel: median 51 s (30-65 s, 11 demos) -> 102 -> 105 s. Fixed 2026-11-12, same for every policy.
MAX_ROLLOUT_S = 105.0
MAX_FORCE_N = 120.0  # |force| of wrench_corrected
MAX_TARGET_STEP_M = 0.025
MAX_DISTANCE_FROM_HOLE_M = 0.20
# operator label -> next.reward of the recorded episode (next.success = seated only)
OUTCOME_REWARD = {"y": 1.0, "p": 0.5, "n": 0.0}
STOP_ON_SEATED = True  # stop when the policy predicts the plug is seated (policies with a seated output)
SEATED_THRESHOLD = 0.5
SEATED_STEPS = 2  # --seated-steps; the 2026-11-12 real-only runs used 2

WRIST_KEY, SCENE_KEY = "observation.images.wrist_image", "observation.images.scene_image"
AUDIO_KEY, STATE_KEY, EEF_POSE_KEY = "observation.audio.spectogram_values", "observation.state", "observation.eef_pose"
STOP_KEYS = (ord("q"), ord(" "))


class PolicyObservation:
    """The policy's observation from a PlugStation observation, as prepare_dataset built the training frames.

    Stateful: the relative proprioception is the previous step's pose in the current frame, so call reset() at the
    start of every rollout and step() once per control step (at the recording rate)."""

    def __init__(self, state_extras=STATE_EXTRAS, include_scene=True):
        from robot_imitation_glue.lerobot_dataset.prepare_dataset import parse_state_extra

        self.extras = [parse_state_extra(extra) for extra in state_extras]
        self.include_scene = include_scene  # the scene image is recorded anyway; only policies that use it get it
        self.reset()

    def reset(self):
        self._previous_pose = None

    @property
    def state_dim(self):
        return 10 + sum(6 if indices is None else len(indices) for _, indices in self.extras)

    def step(self, observation, hole_pose):
        """{policy key: numpy array}: images HWC as the station gives them (uint8 RGB; the spectrogram float)."""
        from robot_imitation_glue.preprocessing import (
            euler_state_to_rot6d_pose,
            euler_state_to_se3,
            relative_rot6d_pose,
        )

        pose = euler_state_to_rot6d_pose(observation["robot_pose"])
        previous = pose if self._previous_pose is None else self._previous_pose
        self._previous_pose = pose
        values = {**observation, **demos.hole_observation(hole_pose, euler_state_to_se3(observation["robot_pose"]))}
        parts = [relative_rot6d_pose(previous, pose), np.asarray(observation["gripper_state"], np.float32).ravel()]
        for key, indices in self.extras:
            vector = np.asarray(values[key], dtype=np.float32).ravel()
            parts.append(vector if indices is None else vector[list(indices)])
        policy_observation = {STATE_KEY: np.concatenate(parts).astype(np.float32), EEF_POSE_KEY: pose}
        policy_observation[WRIST_KEY] = observation["wrist_image"]
        if self.include_scene and "scene_image" in observation:
            policy_observation[SCENE_KEY] = observation["scene_image"]
        if "spectogram_values" in observation:
            # stored as a video in the dataset: decoded back to [0, 1]
            policy_observation[AUDIO_KEY] = np.clip(observation["spectogram_values"], 0.0, 1.0).astype(np.float32)
        return policy_observation


def lerobot_observation_preprocessor(observation):
    """numpy policy observation -> batched torch tensors, images CHW float in [0, 1] (as lerobot decodes them)."""
    import torch

    out = {}
    for key, value in observation.items():
        tensor = torch.from_numpy(np.ascontiguousarray(value))
        if key.startswith("observation.images.") or key == AUDIO_KEY:
            tensor = tensor.permute(2, 0, 1)
            tensor = tensor.float() / 255.0 if tensor.dtype == torch.uint8 else tensor.float()
        out[key] = tensor.float().unsqueeze(0)
    return out


def load_policy(kind, checkpoint, device=DEVICE, inference_steps=INFERENCE_STEPS):
    """(agent, the observation keys the policy needs, its state dimension)."""
    if kind == "dit":
        from robot_imitation_glue.baseline.dit_agent import DiTAgent
        from robot_imitation_glue.baseline.dit_policy import make_dit_policy
        from robot_imitation_glue.baseline.policy import load_checkpoint

        policy = load_checkpoint(checkpoint, "cpu", policy_class=make_dit_policy)[0]
        cameras = list(policy.camera_keys)
        agent = DiTAgent(
            checkpoint, camera_key_mapping={key: key for key in cameras}, state_key=STATE_KEY, device=device,
            n_sampling_steps=DIT_SAMPLING_STEPS, reference_key=EEF_POSE_KEY,
        )  # fmt: skip
        if not agent.relative_actions or agent.reference_key != EEF_POSE_KEY:
            raise SystemExit(f"{checkpoint}: not a --relative-actions --reference-key {EEF_POSE_KEY} DiT")
        return agent, cameras, policy.config["proprio_dim"]

    from robot_imitation_glue.agents.lerobot_agent import LerobotAgent, make_lerobot_policy

    policy, preprocessor, postprocessor = make_lerobot_policy(checkpoint, device)
    config = policy.config
    if not getattr(config, "use_relative_actions", False) or config.relative_actions_reference_key != EEF_POSE_KEY:
        raise SystemExit(f"{checkpoint}: not a relative-action policy with the reference pose {EEF_POSE_KEY}")
    if inference_steps is not None:
        policy.diffusion.num_inference_steps = inference_steps
    agent = LerobotAgent(policy, device, lerobot_observation_preprocessor, preprocessor, postprocessor)
    inputs = [key for key in config.input_features if key != STATE_KEY]
    return agent, inputs, config.input_features[STATE_KEY].shape[0]


def recorded_action(action, gripper):
    """The recorded action: the policy's [xyz, rot6d] target + the gripper width actually sent, float32 (the dataset's
    dtype; the deadband's gripper command is a Python float, which np.append would turn into float64)."""
    return np.append(np.asarray(action[:9], np.float32), np.float32(gripper)).astype(np.float32)


def rollout_stop_reason(observation, new_pose, previous_target, hole_pose, elapsed_s):
    """Why the rollout must stop before executing `new_pose` (4x4), or None."""
    force = float(np.linalg.norm(np.asarray(observation["wrench_corrected"])[:3]))
    if force > MAX_FORCE_N:
        return f"force {force:.0f} N > {MAX_FORCE_N:.0f} N"
    step = float(np.linalg.norm(new_pose[:3, 3] - previous_target[:3, 3]))
    if step > MAX_TARGET_STEP_M:
        return f"target step {step * 1000:.0f} mm > {MAX_TARGET_STEP_M * 1000:.0f} mm"
    distance = float(np.linalg.norm(new_pose[:3, 3] - np.asarray(hole_pose)[:3, 3]))
    if distance > MAX_DISTANCE_FROM_HOLE_M:
        return f"target {distance * 100:.0f} cm from the hole > {MAX_DISTANCE_FROM_HOLE_M * 100:.0f} cm"
    if elapsed_s > MAX_ROLLOUT_S:
        return f"time limit {MAX_ROLLOUT_S:.0f} s"
    return None


def wait_for_start(env, window):
    """Hold the hover pose until the operator starts (Enter: True) or skips (s / q: False) the rollout."""
    while True:
        observation = env.get_observations()
        key = demos.show(window, observation, False, 0, "Enter: start the policy, s: skip")
        if key in demos.ENTER_KEYS:
            return True
        if key in (ord("s"), *STOP_KEYS):
            return False
        time.sleep(0.05)


def policy_rollout(  # noqa: C901
    env, agent, policy_observation, recorder, hole_pose, frequency=FREQUENCY, seated_steps_to_stop=SEATED_STEPS
):
    """Run the policy from the current pose until the operator or a limit stops it.

    Returns (reason it stopped, number of executed steps, recording: whether an episode is open in `recorder`)."""
    from robot_imitation_glue.collect_data import target_observation
    from robot_imitation_glue.preprocessing import euler_state_to_se3, policy_action_to_abs_se3_converter

    window = "policy rollout (Enter: start, q / space: stop)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    control_period = 1.0 / frequency
    recording, n_steps, seated_steps = False, 0, 0
    try:
        # warm-up inference (CUDA kernels, cuDNN autotuning: the first call took ~300 ms, 3 control periods) while
        # the arm holds the hover pose, so the rollout's first chunk is not late; the result is discarded
        policy_observation.reset()
        agent.reset()
        agent.get_action(policy_observation.step(env.get_observations(), hole_pose))
        if not wait_for_start(env, window):
            return "skipped", 0, False
        agent.reset()
        policy_observation.reset()
        # the gripper holds the plug at this width (force-limited grip): do not re-send it as a position target
        env._last_gripper_command = float(np.asarray(env.get_gripper_opening()).ravel()[0])
        target_pose = env.get_robot_pose_se3()
        if recorder is not None:
            recorder.start_episode()
            recording = True
        start = time.time()
        demos.log_status("policy running (q / space stops)")
        while True:
            cycle_end = time.time() + control_period
            observation = env.get_observations()
            inputs = policy_observation.step(observation, hole_pose)
            action = np.asarray(agent.get_action(inputs), dtype=np.float32)
            # [xyz, rot6d, gripper] + the predicted seated value of policies trained with it
            seated = float(action[10]) if len(action) > 10 else float("nan")
            seated_steps = seated_steps + 1 if seated > SEATED_THRESHOLD else 0
            key = demos.show(window, observation, recording, n_steps, f"POLICY seated {seated:.2f}  q / space: stop")
            hole = demos.hole_observation(hole_pose, euler_state_to_se3(observation["robot_pose"]))
            demos.log_step({**observation, **hole}, recording, n_steps, "policy", gripper_target=action[9])
            if key in STOP_KEYS:
                return "operator", n_steps, recording
            if STOP_ON_SEATED and seated_steps_to_stop > 0 and seated_steps >= seated_steps_to_stop:
                return "policy: seated", n_steps, recording
            new_pose, new_gripper = policy_action_to_abs_se3_converter(None, None, action)
            reason = rollout_stop_reason(observation, new_pose, target_pose, hole_pose, time.time() - start)
            if reason is not None:
                return reason, n_steps, recording
            if abs(new_gripper - env._last_gripper_command) < GRIPPER_DEADBAND_M:
                new_gripper = env._last_gripper_command
            # the servo duration is one control period from NOW (as collect_plug_demos): from the cycle start it is 0
            # whenever the inference of a new chunk overran the period, and servoL with t = 0 stops the UR
            # (C271A1 "runtime is too much behind")
            executed = env.act(
                robot_pose_se3=new_pose, gripper_pose=new_gripper, timestamp=time.time() + control_period
            )
            if executed is False:
                target_pose = env.get_robot_pose_se3()  # refused by the safety checks: not executed, not recorded
            else:
                target_pose = new_pose
                n_steps += 1
                if recording:
                    targets = target_observation(new_gripper, target_pose=new_pose)
                    step = {**observation, **targets, **hole, "policy_seated": np.array([seated], dtype=np.float32)}
                    recorder.record_step(step, recorded_action(action, new_gripper))
            time.sleep(max(0.0, cycle_end - time.time()))
    except BaseException:
        if recording:
            recorder.delete_episode()
        raise
    finally:
        env.robot.rtde_control.servoStop()
        cv2.destroyWindow(window)


def label_rollout():
    """y (seated) / p (partially seated) / n (not in) / x (discard) from the operator."""
    while True:
        answer = (
            input("\n=== plug seated? y = seated, p = partially seated, n = not in, x = discard the rollout: ")
            .strip()
            .lower()
        )
        if answer in ("y", "p", "n", "x"):
            return answer


def ask_comment():
    """Optional free-text note on the rollout ('' = none)."""
    return input("=== comment (optional, Enter: none): ").strip()


def append_rollout_label(dataset_dir, episode, label, comment, stopped, checkpoint, seated_steps=None):
    """One JSON line per saved episode in <dataset_dir>/rollout_labels.jsonl."""
    entry = {
        "episode": episode, "label": label, "outcome": OUTCOME_REWARD[label], "comment": comment,
        "stopped": stopped, "checkpoint": str(checkpoint), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }  # fmt: skip
    if seated_steps is not None:
        entry["seated_steps"] = seated_steps
    with open(Path(dataset_dir) / "rollout_labels.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def saved_labels(dataset_dir, checkpoint):
    """The y / p / n labels already in <dataset_dir>/rollout_labels.jsonl, so the count continues across sessions;
    warns if the dataset holds rollouts of another checkpoint."""
    path = Path(dataset_dir) / "rollout_labels.jsonl"
    if not path.exists():
        return []
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    others = sorted({e["checkpoint"] for e in entries} - {str(checkpoint)})
    if others:
        print(f"WARNING: {dataset_dir} also has rollouts of {others}: they are counted too")
    return [e["label"] for e in entries]


def results_summary(results):
    """'2 seated, 1 partial, 3 not in / 6' from the y / p / n labels."""
    counts = {label: sum(r == label for r in results) for label in OUTCOME_REWARD}
    return f"{counts['y']} seated, {counts['p']} partial, {counts['n']} not in / {len(results)}"


def main():  # noqa: C901
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pick_lube_hover.add_arguments(parser, plug_type=PLUG_TYPE, target_hole=None, lubricate=demos.LUBRICATE)
    parser.add_argument("--policy", choices=("lerobot", "dit"), default=POLICY)
    parser.add_argument("--checkpoint", default=CHECKPOINT, required=CHECKPOINT is None)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--inference-steps", type=int, default=INFERENCE_STEPS, help="DDIM steps (lerobot)")
    parser.add_argument("--dataset", default=EVAL_DATASET_DIR, help="eval rollouts are recorded here")
    parser.add_argument("--record", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--scene-camera", action=argparse.BooleanOptionalAction, default=RECORD_SCENE_CAMERA,
        help="record the scene camera even if the policy does not use it (automatic seated scoring)",
    )  # fmt: skip
    parser.add_argument("--confirm-each-phase", action="store_true", default=demos.CONFIRM_EACH_PHASE)
    parser.add_argument(
        "--seated-steps", type=int, default=SEATED_STEPS if STOP_ON_SEATED else 0,
        help="stop after this many consecutive steps with the policy's seated output > SEATED_THRESHOLD (0: never)",
    )  # fmt: skip
    args = parser.parse_args()
    setup = pick_lube_hover.load_setup(args)
    hole = setup["hole"]

    agent, inputs, state_dim = load_policy(args.policy, args.checkpoint, args.device, args.inference_steps)
    policy_observation = PolicyObservation(include_scene=SCENE_KEY in inputs)
    if state_dim != policy_observation.state_dim:
        raise SystemExit(
            f"the policy's state has {state_dim} values, this script builds {policy_observation.state_dim} "
            f"(relative pose 9 + gripper + {STATE_EXTRAS}): edit STATE_EXTRAS to the training data's --state-extras"
        )
    use_scene, use_audio = SCENE_KEY in inputs, AUDIO_KEY in inputs
    print(f"policy {args.policy} {args.checkpoint}: inputs {inputs} + state ({state_dim}); hole {hole['index']}")

    from airo_robots.manipulators.hardware.ur_rtde import URrtde

    from robot_imitation_glue.collect_data import example_recording_observation
    from robot_imitation_glue.dataset_recorder import LeRobotDatasetRecorder
    from robot_imitation_glue.ur5station.plugs import gripper as gripper_module
    from robot_imitation_glue.ur5station.plugs import register_holes

    record_scene = use_scene or args.scene_camera
    demos.start_rerun(scene=record_scene, spectrogram=use_audio)
    ur_left = URrtde(ip_address=args.robot_ip)
    camera = register_holes.WristCamera(depth=True)
    scene_publisher = scene_camera = None
    if record_scene:
        scene_publisher, scene_camera = demos.start_scene_camera()
    gripper = gripper_module.make_gripper()
    spectrogram, _ = demos.start_sensors(use_audio, False)
    env = demos.PlugStation(ur_left, gripper, camera, spectrogram=spectrogram, scene_camera=scene_camera)
    recorder = None
    if args.record:
        example = {
            **example_recording_observation(env, agent),
            **demos.hole_observation(np.eye(4), np.eye(4)),
            "policy_seated": np.zeros(1, dtype=np.float32),
        }
        recorder = LeRobotDatasetRecorder(
            example_obs_dict=example, example_action=np.zeros(10, dtype=np.float32), root_dataset_dir=Path(args.dataset),
            dataset_name=Path(args.dataset).name, fps=int(FREQUENCY),
        )  # fmt: skip
    log_dir = Path(LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    results = saved_labels(args.dataset, args.checkpoint) if args.record else []
    if results:
        print(f"{args.dataset}: {results_summary(results)} recorded in earlier sessions")
    try:
        cycle = 0
        while True:
            cycle += 1
            stamp = time.strftime("%Y%m%d_%H%M%S")
            log = {
                "stamp": stamp, "cycle": cycle, "policy": args.policy, "checkpoint": str(args.checkpoint),
                "seated_steps": args.seated_steps,
            }  # fmt: skip
            prompt = "plate and sheet ready (plug out of the hole)? Enter starts the cycle, q + Enter stops: "
            if input(f"\n=== cycle {cycle} ({results_summary(results)} so far): {prompt}") == "q":
                break
            try:
                env.wrench_bias_captured = False
                if not pick_lube_hover.run_to_hover(
                    ur_left, camera, gripper, setup, args, log, at_home=env.capture_wrench_bias,
                    confirm_phases=args.confirm_each_phase,
                ):  # fmt: skip
                    break
                if not env.wrench_bias_captured:
                    raise SystemExit(
                        "[ft] no F/T bias captured at home this cycle: the policy's wrench input needs it"
                    )
                log["wrench_bias"] = env.wrench_bias.tolist()
                hole_pose = np.asarray(log["hole_pose_in_base"])
                demos.log_status(f"cycle {cycle}: hovering above hole {hole['index']} -- Enter starts the policy")
                reason, n_steps, recording = policy_rollout(
                    env, agent, policy_observation, recorder, hole_pose, seated_steps_to_stop=args.seated_steps
                )
                print(f"[rollout] stopped: {reason} after {n_steps} steps")
                log.update({"stopped": reason, "steps": n_steps})
                if reason != "skipped":
                    label = label_rollout()
                    log["label"] = label
                    log["comment"] = ask_comment() if label != "x" else ""
                    if label != "x":
                        results.append(label)
                    if recording:
                        if label == "x" or n_steps == 0:
                            recorder.delete_episode()
                        else:
                            recorder.set_episode_success(label == "y")
                            recorder.set_episode_reward(OUTCOME_REWARD[label])
                            recorder.save_episode()
                            log["episode"] = recorder.n_recorded_episodes - 1
                            append_rollout_label(
                                args.dataset,
                                log["episode"],
                                label,
                                log["comment"],
                                reason,
                                args.checkpoint,
                                seated_steps=args.seated_steps,
                            )
            finally:
                with open(log_dir / f"{stamp}.json", "w") as f:
                    json.dump(log, f, indent=2)

            answer = input(
                f"\n=== lift the arm {demos.LIFT_AFTER_M * 100:.0f} cm straight up: Enter lifts, o + Enter opens the "
                "gripper first, q + Enter aborts: "
            ).strip().lower()  # fmt: skip
            if answer == "q":
                raise SystemExit("aborted by the operator")
            if answer == "o":
                gripper_module.move_gripper_to(gripper, RELEASE_WIDTH_M)
            demos.lift(ur_left)
    finally:
        if recorder is not None:
            recorder.finish_recording()
        if scene_publisher is not None:
            scene_publisher.stop()
        gripper.shutdown()
        print(f"done: {results_summary(results)} ({args.checkpoint})")


if __name__ == "__main__":
    main()
