"""ur_left's pendant TCP is the flange (the wrist camera is calibrated to it); the plug sits at the fingertips."""

import numpy as np

# from two contact descents on the tray, 2026-12-08 (plug top by depth, plugs 12 mm high); TODO: measure
FLANGE_TO_FINGERTIPS_M = 0.20


def _offset():
    offset = np.eye(4)
    offset[2, 3] = FLANGE_TO_FINGERTIPS_M
    return offset


def fingertips(flange_pose):
    return np.asarray(flange_pose) @ _offset()


def flange(fingertips_pose):
    return np.asarray(fingertips_pose) @ np.linalg.inv(_offset())
