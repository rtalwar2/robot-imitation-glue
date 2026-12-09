"""ur_left's pendant TCP is the flange (the wrist camera is calibrated to it); the plug sits at the fingertips."""

import numpy as np

# 0.200 from contact descents with the 70 mm fingertip (2026-12-08); new fingertip 63 mm (2026-12-09); TODO: measure
FLANGE_TO_FINGERTIPS_M = 0.193


def _offset():
    offset = np.eye(4)
    offset[2, 3] = FLANGE_TO_FINGERTIPS_M
    return offset


def fingertips(flange_pose):
    return np.asarray(flange_pose) @ _offset()


def flange(fingertips_pose):
    return np.asarray(fingertips_pose) @ np.linalg.inv(_offset())
