"""ur_left's Robotiq 2F-85, through the URCap socket on the robot controller (airo-mono Robotiq2F85)."""

LEFT_ROBOT_IP = "10.42.0.163"
GRIPPER_SPEED = 0.05  # m/s


def make_gripper(robot_ip=LEFT_ROBOT_IP):
    from airo_robots.grippers.hardware.robotiq_2f85_urcap import Robotiq2F85

    return prepare(Robotiq2F85(robot_ip))


def prepare(gripper):
    """Enabled, at GRIPPER_SPEED (the stick grasp and the plug grasp slow it down): on every connect and before each
    plug of the demo, which keeps one connection."""
    # after an e-stop the gripper stays active (STA 3) with GTO 0 and ignores every move (2026-12-11): re-enable it,
    # holding its current position
    if gripper._communicate("GET GTO") != "GTO 1":
        gripper._communicate(f"SET POS {gripper._communicate('GET POS').split()[1]}")
        gripper._communicate("SET GTO 1")
    gripper.speed = GRIPPER_SPEED
    return gripper


def move_gripper_to(gripper, width, force=None, timeout_s=10.0):
    """Block until the fingers reach `width` (m) or stop on an object; returns the width."""
    gripper.move(width, force=force).wait(timeout=timeout_s)
    return gripper.get_current_width()
