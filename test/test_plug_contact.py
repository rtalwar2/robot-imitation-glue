"""contact.descend_until_contact with a fake UR controller (no hardware)."""

import numpy as np
import pytest

from robot_imitation_glue.ur5station.plugs import contact


class FakeControl:
    """An async moveL that advances 1 mm per poll; contact at `contact_after_mm` (None = never)."""

    def __init__(self, robot, contact_after_mm):
        self.robot, self.contact_after_mm = robot, contact_after_mm
        self.target_z, self.speed, self.stopped, self.until_contact_calls = None, None, False, 0

    def moveL(self, pose, speed, acceleration, asynchronous):
        assert asynchronous is True
        self.target_z, self.speed = pose[2], speed

    def toolContact(self, direction):
        assert direction[:3] == [0.0, 0.0, -1.0]
        self.robot.z = max(self.robot.z - 0.001, self.target_z)
        travelled_mm = (self.robot.start_z - self.robot.z) * 1000
        return int(self.contact_after_mm is not None and travelled_mm >= self.contact_after_mm)

    def getAsyncOperationProgress(self):
        return -1 if self.robot.z <= self.target_z + 1e-9 else 0

    def stopL(self, deceleration):
        self.stopped = True

    def moveUntilContact(self, xd, direction, acceleration):
        self.until_contact_calls += 1


class FakeRobot:
    def __init__(self, contact_after_mm):
        self.start_z = self.z = 0.3
        self.rtde_control = FakeControl(self, contact_after_mm)

    def get_tcp_pose(self):
        pose = np.eye(4)
        pose[2, 3] = self.z
        return pose

    @staticmethod
    def _convert_homegeneous_pose_to_rotvec_pose(pose):
        return np.array([pose[0, 3], pose[1, 3], pose[2, 3], 0.0, 0.0, 0.0])


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(contact.time, "sleep", lambda s: None)


def test_stops_at_contact():
    robot = FakeRobot(contact_after_mm=12)
    pose = contact.descend_until_contact(robot, speed=0.005, max_descent_m=0.05)
    assert pose is not None and robot.rtde_control.stopped
    assert contact.descent_mm(_z(0.3), pose) == pytest.approx(12, abs=1)
    assert robot.rtde_control.speed == 0.005


def test_no_contact_within_the_limit_returns_none_at_the_limit():
    robot = FakeRobot(contact_after_mm=None)
    assert contact.descend_until_contact(robot, speed=0.005, max_descent_m=0.03) is None
    assert robot.z == pytest.approx(0.27)
    assert not robot.rtde_control.stopped


def test_fallback_uses_move_until_contact(monkeypatch):
    monkeypatch.setattr(contact, "BOUNDED_CONTACT_DESCENT", False)
    robot = FakeRobot(contact_after_mm=5)
    assert contact.descend_until_contact(robot, speed=0.005, max_descent_m=0.03) is not None
    assert robot.rtde_control.until_contact_calls == 1


def _z(z):
    pose = np.zeros((4, 4))
    pose[2, 3] = z
    return pose
