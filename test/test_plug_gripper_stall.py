"""PlugStation.servo_gripper: an empty close that stalls short is retried; nothing else is re-sent."""

import pytest

pytest.importorskip("cv2")
demos = pytest.importorskip("robot_imitation_glue.ur5station.plugs.collect_plug_demos")


class FakeGripper:
    def __init__(self, width):
        self.width, self.sent = width, []

    def servo(self, width):
        self.sent.append(round(width, 4))

    def get_current_width(self):
        return self.width


def _station(width):
    gripper = FakeGripper(width)
    return demos.PlugStation(robot=None, gripper=gripper, camera=None), gripper


def _hold(station, target, t0, seconds, step=0.1):
    """The control loop re-sending the same target every step for `seconds` (with a controlled clock)."""
    t = t0
    while t < t0 + seconds:
        if abs(target - station._last_gripper_command) < demos.GRIPPER_COMMAND_TOL_M:
            station._retry_stalled_close(station._last_gripper_command, now=t)
        else:
            station.servo_gripper(target)
        t += step
    return t


def test_stalled_empty_close_is_resent_then_nudged():
    station, gripper = _station(0.040)
    station.servo_gripper(0.001)  # close command
    gripper.width = 0.0118  # the fingers stop short (eval 2026-11-10, rollout 3)
    t = _hold(station, 0.001, 0.0, 0.45)
    assert gripper.sent == [0.001]  # the stall clock is still running
    t = _hold(station, 0.001, t, 0.2)
    assert gripper.sent == [0.001, 0.001]  # 1st retry: the close re-sent
    _hold(station, 0.001, t, 0.6)
    assert gripper.sent[-1] == pytest.approx(0.0148)  # 2nd retry: open 3 mm


def test_no_retry_when_arrived_or_holding_the_plug():
    station, gripper = _station(0.040)
    station.servo_gripper(0.001)
    gripper.width = 0.0012  # arrived (within 1 mm)
    _hold(station, 0.001, 0.0, 3.0)
    station.servo_gripper(0.005)
    gripper.width = 0.024  # closed on the plug: the target is below, but the fingers are wider than 20 mm
    _hold(station, 0.005, 3.0, 3.0)
    station.servo_gripper(0.040)
    gripper.width = 0.030  # an opening, not a close
    _hold(station, 0.040, 6.0, 3.0)
    assert gripper.sent == [0.001, 0.005, 0.040]


def test_retries_are_capped_and_reset_by_a_new_target():
    station, gripper = _station(0.010)
    station.servo_gripper(0.0)
    _hold(station, 0.0, 0.0, 30.0)
    assert len(gripper.sent) == 1 + demos.STALL_MAX_RETRIES
    station.servo_gripper(0.002)
    assert station._stall_retries == 0
