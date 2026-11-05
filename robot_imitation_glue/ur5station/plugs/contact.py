"""Straight-down contact descent with a depth limit, for the grasp and the lubricant dip.

ur_rtde's moveUntilContact has no stop distance: if nothing is felt (fingers past the plate edge, no lubricant
cup), it keeps descending until it hits something. `descend_until_contact` instead starts an asynchronous moveL to
`max_descent_m` below the start and polls the controller's own contact detection (`toolContact`, what
moveUntilContact uses) until contact (then stopL) or until the move ends without one.

BOUNDED_CONTACT_DESCENT = False (the current default) uses moveUntilContact (no depth limit). The bounded version
ignores toolContact for the first CONTACT_GRACE_M of travel: on the first try it reported contact before the arm had
moved. Try it once, slowly, hand on the e-stop, before relying on it.
"""

import time

import numpy as np

# 2026-11-05 first hardware run: toolContact reported contact at 0.0 mm, before the arm had moved (the start of the
# async move). Back to moveUntilContact until the grace-distance version below has been tried on the robot.
BOUNDED_CONTACT_DESCENT = False
CONTACT_GRACE_M = 0.001  # ignore toolContact until the TCP has descended this far (start-of-motion transient)
POLL_S = 0.002
STOP_DECELERATION = 0.5  # m/s^2: from 5 mm/s that is a 0.025 mm stopping distance
DOWN = [0.0, 0.0, -1.0, 0.0, 0.0, 0.0]


def descend_until_contact(ur_left, speed, max_descent_m, acceleration=0.1):
    """Move the TCP straight down at `speed` until the controller detects contact, at most `max_descent_m`.

    Returns the TCP pose (4x4, base frame) at contact, or None if no contact within `max_descent_m` (the arm is
    then at the depth limit). The caller zeroes the force sensor first and decides where to go afterwards."""
    control = ur_left.rtde_control
    if not BOUNDED_CONTACT_DESCENT:
        control.moveUntilContact([v * speed for v in DOWN], DOWN, acceleration)
        return ur_left.get_tcp_pose()

    target = ur_left.get_tcp_pose()
    start_z = target[2, 3]
    target[2, 3] -= max_descent_m
    pose_rotvec = [float(v) for v in ur_left._convert_homegeneous_pose_to_rotvec_pose(target)]
    control.moveL(pose_rotvec, speed, acceleration, True)
    try:
        while True:
            moved = start_z - ur_left.get_tcp_pose()[2, 3]
            if moved >= CONTACT_GRACE_M and control.toolContact(DOWN) > 0:
                control.stopL(STOP_DECELERATION)
                return ur_left.get_tcp_pose()
            if control.getAsyncOperationProgress() < 0:  # the move has finished: depth limit, no contact
                return None
            time.sleep(POLL_S)
    except BaseException:
        control.stopL(STOP_DECELERATION)  # e.g. Ctrl+C: never leave the descent running
        raise


def descent_mm(start_pose, pose):
    return float((np.asarray(start_pose)[2, 3] - np.asarray(pose)[2, 3]) * 1000)
