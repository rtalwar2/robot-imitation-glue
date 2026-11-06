"""The VR takeover loop of collect_plug_demos, with fakes for the robot, gripper, camera, headset and recorder."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("airo_robots")
pytest.importorskip("ur_analytic_ik")
demos = pytest.importorskip("robot_imitation_glue.ur5station.plugs.collect_plug_demos")


class FakeControl:
    def __init__(self):
        self.servo_stops = 0

    def servoStop(self):
        self.servo_stops += 1

    def zeroFtSensor(self):
        self.zeroed = getattr(self, "zeroed", 0) + 1


class FakeReceive:
    """A drifting sensor: reads `offset` (+ `contact` while pushing)."""

    def __init__(self):
        self.offset = np.array([0.5, -0.2, -1.0, 0.01, 0.0, 0.02])
        self.contact = np.zeros(6)

    def getActualTCPForce(self):
        return list(self.offset + self.contact)


class FakeRobot:
    def __init__(self):
        self.pose = np.eye(4)
        self.pose[:3, :3] = np.diag([1.0, -1.0, -1.0])  # tool pointing down
        self.pose[:3, 3] = [0.45, 0.35, 0.2]
        self.rtde_control, self.rtde_receive = FakeControl(), FakeReceive()
        self.servo_targets = []

    def get_tcp_pose(self):
        return self.pose.copy()

    def get_joint_configuration(self):
        return np.zeros(6)

    def is_tcp_pose_reachable(self, pose):
        return True

    def servo_to_tcp_pose(self, pose, duration):
        self.servo_targets.append(pose.copy())


class FakeGripper:
    class gripper_specs:
        min_width, max_width = 0.0, 0.0829

    def get_current_width(self):
        return 0.03

    def servo(self, width):
        pass


class FakeCamera:
    def get_bgr(self):
        return np.zeros((720, 1280, 3), np.uint8)


class FakeDevice:
    def __init__(self, states):
        self.states, self.i = states, -1

    def get_raw_state(self):
        return self.states[min(self.i, len(self.states) - 1)]


class FakeAgent:
    """Stands in for the VR agent: one absolute action per cycle, from a list; the device advances with it."""

    def __init__(self, device, actions):
        self.teleop_device, self.actions, self.resets = device, actions, 0

    def reset(self):
        self.resets += 1

    def get_action(self, observation):
        self.teleop_device.i += 1
        return self.actions[min(self.teleop_device.i, len(self.actions) - 1)]


class FakeRecorder:
    def __init__(self):
        self.steps, self.saved, self.deleted, self.started = [], 0, 0, 0

    def start_episode(self):
        self.started += 1

    def record_step(self, obs, action):
        self.steps.append((obs, action))

    def save_episode(self):
        self.saved += 1

    def delete_episode(self):
        self.deleted += 1
        self.steps.clear()

    @property
    def n_recorded_episodes(self):
        return self.saved


# a hole 30 cm in front of the robot, tilted 10 deg about x (normal = its z axis)
HOLE = np.eye(4)
HOLE[:3, :3] = Rotation.from_euler("x", 10, degrees=True).as_matrix()
HOLE[:3, 3] = [0.45, 0.35, 0.05]


def raw(x=False, y=False, enabled=True):
    state = np.zeros(27)
    state[demos.X_INDEX], state[demos.Y_INDEX], state[demos.ENABLED_INDEX] = float(x), float(y), float(enabled)
    return state


def action(z, gripper=0.03):
    from robot_imitation_glue.agents.airo_teleop_agent import se3_pose_to_action

    pose = FakeRobot().pose
    pose[2, 3] = z
    return np.concatenate([se3_pose_to_action(pose), [gripper]])


@pytest.fixture(autouse=True)
def no_windows(monkeypatch):
    monkeypatch.setattr(demos.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(demos.cv2, "destroyWindow", lambda *a, **k: None)
    monkeypatch.setattr(demos, "show", lambda *a, **k: 255)
    monkeypatch.setattr(demos.time, "sleep", lambda s: None)


def make(states, actions):
    robot = FakeRobot()
    env = demos.PlugStation(robot, FakeGripper(), FakeCamera())
    return env, robot, FakeAgent(FakeDevice(states), actions), FakeRecorder()


def test_record_between_two_x_presses_and_save():
    states = [raw(), raw(x=True), raw(), raw(), raw(x=True)]
    actions = [action(0.2), action(0.2), action(0.19), action(0.18), action(0.17)]
    env, robot, agent, recorder = make(states, actions)
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    assert agent.resets == 1 and recorder.started == 1 and recorder.saved == 1
    # cycles 2-4 recorded (the X press that starts it is recorded, the stopping press saves before acting)
    assert len(recorder.steps) == 3
    obs, first = recorder.steps[0]
    assert first.shape == (10,) and first.dtype == np.float32
    assert obs["wrist_image"].shape == (180, 320, 3) and obs["wrench"].shape == (6,)
    # the absolute target is recorded next to the action, in collect_data's format
    np.testing.assert_allclose(obs["target_pose"], first[:9], atol=1e-6)
    assert obs["target_pose"].shape == (9,) and obs["target_gripper"].shape == (1,)
    assert obs["target_gripper"][0] == pytest.approx(first[9])
    np.testing.assert_allclose([a[2] for _, a in recorder.steps], [0.2, 0.19, 0.18], atol=1e-6)
    assert robot.rtde_control.servo_stops == 1


def test_held_x_at_start_does_not_start_recording_and_y_ends():
    states = [raw(x=True), raw(x=True), raw(), raw(y=True)]
    env, robot, agent, recorder = make(states, [action(0.2)] * 4)
    assert demos.takeover(env, agent, recorder, HOLE) == "ended"
    assert recorder.started == 0 and recorder.saved == 0


def test_y_cancels_a_recording_then_ends():
    states = [raw(), raw(x=True), raw(), raw(y=True), raw(), raw(y=True)]
    env, robot, agent, recorder = make(states, [action(0.2)] * 6)
    assert demos.takeover(env, agent, recorder, HOLE) == "ended"
    assert recorder.started == 1 and recorder.deleted == 1 and recorder.saved == 0


def test_refused_targets_are_not_recorded():
    states = [raw(), raw(x=True), raw(), raw(x=True)]
    actions = [action(0.2), action(-0.01), action(0.19), action(0.19)]  # z < 0: refused by is_safe_pose
    env, robot, agent, recorder = make(states, actions)
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    assert len(recorder.steps) == 1  # only the z = 0.19 step
    assert all(p[2, 3] >= 0 for p in robot.servo_targets)


def test_stale_headset_buttons_are_ignored():
    states = [raw(), raw(x=True, enabled=False), raw(), raw(y=True)]
    env, robot, agent, recorder = make(states, [action(0.2)] * 4)
    assert demos.takeover(env, agent, recorder, HOLE) == "ended"
    assert recorder.started == 0


def test_x_twice_without_steps_drops_the_empty_episode():
    states = [raw(), raw(x=True), raw(), raw(x=True), raw(), raw(y=True)]
    actions = [action(0.2), action(-0.01), action(-0.01), action(0.2), action(0.2), action(0.2)]  # nothing executed
    env, robot, agent, recorder = make(states, actions)
    assert demos.takeover(env, agent, recorder, HOLE) == "ended"
    assert recorder.saved == 0 and recorder.deleted == 1


class CountingGripper(FakeGripper):
    def __init__(self):
        self.commands = []

    def servo(self, width):
        self.commands.append(width)


def test_gripper_only_commanded_when_its_target_changes():
    # holds the plug at 0.03 (the measured width) for 3 cycles, then closes a bit, then holds again
    states = [raw(), raw(), raw(), raw(), raw(), raw(y=True)]
    actions = [action(0.2, 0.03), action(0.2, 0.03), action(0.2, 0.03), action(0.2, 0.028), action(0.2, 0.028),
               action(0.2, 0.028)]  # fmt: skip
    robot = FakeRobot()
    gripper = CountingGripper()
    env = demos.PlugStation(robot, gripper, FakeCamera())
    agent, recorder = FakeAgent(FakeDevice(states), actions), FakeRecorder()
    assert demos.takeover(env, agent, recorder, HOLE) == "ended"
    assert gripper.commands == [pytest.approx(0.028)]  # never the held width, once the new one


def test_recorded_action_is_unchanged_by_the_converter_arguments():
    states = [raw(), raw(x=True), raw(), raw(x=True)]
    env, robot, agent, recorder = make(states, [action(0.2), action(0.2), action(0.19), action(0.19)])
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    np.testing.assert_allclose([a[2] for _, a in recorder.steps], [0.2, 0.19], atol=1e-6)


def test_hole_position_and_normal_recorded_absolute_and_relative_to_the_tcp():
    states = [raw(), raw(x=True), raw(), raw(x=True)]
    env, robot, agent, recorder = make(states, [action(0.2)] * 4)
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    obs, _ = recorder.steps[0]
    normal = HOLE[:3, 2]
    np.testing.assert_allclose(obs["hole"], np.concatenate([HOLE[:3, 3], normal]), atol=1e-6)
    # relative: the TCP points down (tool z = -base z) at (0.45, 0.35, 0.2), the hole is 15 cm below it
    tcp = robot.get_tcp_pose()
    np.testing.assert_allclose(obs["hole_in_tcp"][:3], tcp[:3, :3].T @ (HOLE[:3, 3] - tcp[:3, 3]), atol=1e-5)
    np.testing.assert_allclose(obs["hole_in_tcp"][:3], [0.0, 0.0, 0.15], atol=1e-5)
    np.testing.assert_allclose(obs["hole_in_tcp"][3:], tcp[:3, :3].T @ normal, atol=1e-5)
    assert obs["hole"].dtype == np.float32 and obs["hole_in_tcp"].shape == (6,)


def test_wrench_bias_captured_at_home_and_subtracted(monkeypatch):
    env, robot, agent, recorder = make([raw(), raw(x=True), raw(), raw(x=True)], [action(0.2)] * 4)
    assert not env.wrench_bias_captured
    bias = env.capture_wrench_bias(n_samples=3, settle_seconds=0.0)
    assert env.wrench_bias_captured and robot.rtde_control.zeroed == 1
    np.testing.assert_allclose(bias, robot.rtde_receive.offset, atol=1e-6)
    robot.rtde_receive.contact = np.array([0.0, 0.0, 4.0, 0.0, 0.0, 0.0])  # pushing down 4 N during the episode
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    obs, _ = recorder.steps[0]
    np.testing.assert_allclose(obs["wrench"], robot.rtde_receive.offset + robot.rtde_receive.contact, atol=1e-6)
    np.testing.assert_allclose(obs["wrench_bias"], bias, atol=1e-6)
    np.testing.assert_allclose(obs["wrench_corrected"], [0.0, 0.0, 4.0, 0.0, 0.0, 0.0], atol=1e-6)


def test_rerun_logging_of_a_takeover(monkeypatch):
    """With a (fake) viewer, every takeover step logs the wrist feed and the dataset signals."""
    logged = []

    class FakeRerun:
        class ColorModel:
            RGB = "RGB"

        @staticmethod
        def Image(image, model):  # noqa: N802 -- mirrors rerun's API
            return ("image", image.shape)

        @staticmethod
        def Scalars(value):  # noqa: N802
            return ("scalar", value)

        @staticmethod
        def TextLog(text):  # noqa: N802
            return ("text", text)

        @staticmethod
        def log(path, value):
            logged.append((path, value))

    monkeypatch.setattr(demos, "_rerun", FakeRerun)
    env, robot, agent, recorder = make([raw(), raw(x=True), raw(), raw(x=True)], [action(0.2)] * 4)
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    paths = {path for path, _ in logged}
    assert {"wrist_image", "force_N/z", "torque_Nm/x", "hole_in_tcp_cm/z", "gripper_mm/measured", "gripper_mm/target",
            "recording", "status"} <= paths  # fmt: skip
    assert sum(path == "wrist_image" for path, _ in logged) == 4
    hole_z = [value for path, (_, value) in logged if path == "hole_in_tcp_cm/z"]
    assert hole_z[0] == pytest.approx(15.0, abs=1e-3)  # 15 cm below the TCP


class FakeSpectrogram:
    def __init__(self):
        self.fbank = np.full((298, 128), 10.0, dtype=np.float32)
        self.age = 0.05

    def poll(self):
        return True

    def age_s(self):
        return self.age


class FakeTof:
    def __init__(self):
        self.frames = {a: (np.full(64, 120.0), np.full(64, 5.0), np.ones(64)) for a in (0x46, 0x4C, 0x7C)}
        self.ages = np.array([0.02, 0.03, 0.04], dtype=np.float32)

    def poll(self):
        return True

    def ages_s(self):
        return self.ages


def test_sensor_streams_recorded_with_every_step(capsys):
    states = [raw(), raw(x=True), raw(), raw(x=True)]
    robot = FakeRobot()
    spectrogram, tof = FakeSpectrogram(), FakeTof()
    env = demos.PlugStation(robot, FakeGripper(), FakeCamera(), spectrogram=spectrogram, tof=tof)
    agent, recorder = FakeAgent(FakeDevice(states), [action(0.2)] * 4), FakeRecorder()
    tof.ages = np.array([0.02, 5.0, 0.04], dtype=np.float32)  # one ToF sensor went quiet
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    obs, _ = recorder.steps[0]
    assert obs["spectogram_values"].shape == (298, 128, 3)
    np.testing.assert_allclose(obs["spectogram_values"][0, 0], 0.5)  # (10 + 20) / 60
    assert obs["tof_distance_mm"].shape == (192,) and obs["tof_age_s"][1] == 5.0
    assert obs["spectrogram_age_s"][0] == pytest.approx(0.05)
    assert "ToF data older than" in capsys.readouterr().out  # warned (once)


def test_no_sensor_keys_without_sensors():
    env, robot, agent, recorder = make([raw(), raw(x=True), raw(), raw(x=True)], [action(0.2)] * 4)
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    obs, _ = recorder.steps[0]
    assert not {"spectogram_values", "tof_distance_mm", "spectrogram_age_s"} & set(obs)


def test_scene_rgb_and_depth_recorded_at_the_dataset_size():
    class FakeRGBDSubscriber:
        def grab_images(self):
            pass

        def retrieve_rgb_image_as_int(self):
            return np.full((720, 1280, 3), 7, np.uint8)

        def retrieve_depth_map(self):
            depth = np.full((720, 1280), 0.8, np.float32)
            depth[:, ::2] = 0.0  # invalid every other column: nearest resize keeps 0 / 0.8, never a blend
            return depth

    robot = FakeRobot()
    rgb_only = demos.PlugStation(robot, FakeGripper(), FakeCamera(), scene_camera=FakeRGBDSubscriber())
    assert "scene_image" in rgb_only.get_observations() and "scene_depth" not in rgb_only.get_observations()
    obs = demos.PlugStation(
        robot, FakeGripper(), FakeCamera(), scene_camera=FakeRGBDSubscriber(), scene_depth=True
    ).get_observations()
    width, height = demos.SCENE_IMAGE_SIZE
    assert obs["scene_image"].shape == (height, width, 3) and obs["scene_image"].dtype == np.uint8
    assert obs["scene_depth"].shape == (height, width) and obs["scene_depth"].dtype == np.float32
    assert set(np.unique(obs["scene_depth"])) <= {0.0, np.float32(0.8)}
    assert not {"scene_image", "scene_depth"} & set(
        demos.PlugStation(robot, FakeGripper(), FakeCamera()).get_observations()
    )


def test_rerun_blueprint_builds_for_every_stream_combination():
    pytest.importorskip("rerun")
    for scene in (False, True):
        for extra in ({}, {"scene_depth": scene, "spectrogram": False, "tof": True}):
            demos.rerun_blueprint(scene=scene, **extra)


class FakePhoneDevice:
    """The airo-teleop phone: record buttons in `last_raw_inputs`, advanced by FakeAgent like FakeDevice."""

    def __init__(self, presses):
        self.presses, self.i = presses, -1

    @property
    def last_raw_inputs(self):
        return {name: True for name in self.presses[min(self.i, len(self.presses) - 1)]}

    def get_raw_state(self):  # as the real phone device: its pose + move, not the Quest's button vector
        return np.zeros(7)


def make_phone(presses, actions):
    robot = FakeRobot()
    env = demos.PlugStation(robot, FakeGripper(), FakeCamera())
    return env, robot, FakeAgent(FakePhoneDevice(presses), actions), FakeRecorder()


def test_phone_start_and_stop_buttons_record_and_save():
    presses = [(), ("startRecording",), (), (), ("stopRecording",)]
    env, robot, agent, recorder = make_phone(presses, [action(0.2)] * 5)
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    assert recorder.started == 1 and recorder.saved == 1 and len(recorder.steps) == 3


def test_phone_start_while_recording_and_stop_while_idle_do_nothing():
    presses = [(), ("stopRecording",), (), ("startRecording",), (), ("startRecording",), (), ("stopRecording",)]
    env, robot, agent, recorder = make_phone(presses, [action(0.2)] * 8)
    assert demos.takeover(env, agent, recorder, HOLE) == "saved"
    assert recorder.started == 1 and len(recorder.steps) == 4


def test_phone_cancel_drops_the_episode(monkeypatch):
    presses = [(), ("startRecording",), (), ("cancelRecording",), ()]
    env, robot, agent, recorder = make_phone(presses, [action(0.2)] * 5)
    keys = iter([255] * 5 + [ord("q")])  # q on the keyboard ends the takeover (the phone has no end button)
    monkeypatch.setattr(demos, "show", lambda *a, **k: next(keys))
    assert demos.takeover(env, agent, recorder, HOLE) == "ended"
    assert recorder.started == 1 and recorder.deleted == 1 and recorder.saved == 0
