"""ur_left's Robotiq 2F-85, through the URCap socket on the robot controller (airo-mono Robotiq2F85)."""

LEFT_ROBOT_IP = "10.42.0.163"
GRIPPER_SPEED = 0.05  # m/s


def make_gripper(robot_ip=LEFT_ROBOT_IP):
    from airo_robots.grippers.hardware.robotiq_2f85_urcap import Robotiq2F85

    gripper = Robotiq2F85(robot_ip)
    gripper.speed = GRIPPER_SPEED
    return gripper


def move_gripper_to(gripper, width, force=None, timeout_s=10.0):
    """Block until the fingers reach `width` (m) or stop on an object; returns the width."""
    gripper.move(width, force=force).wait(timeout=timeout_s)
    return gripper.get_current_width()
