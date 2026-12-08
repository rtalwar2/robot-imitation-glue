from types import SimpleNamespace

import numpy as np

from robot_imitation_glue.ur5station.plugs import hover_hole, tcp


class FakeUR:
    def __init__(self, flange_pose):
        self.pose = flange_pose
        self.rtde_control = SimpleNamespace(getInverseKinematicsHasSolution=lambda pose: True)

    def get_tcp_pose(self):
        return self.pose

    def is_tcp_pose_reachable(self, pose):
        return True

    def _convert_homegeneous_pose_to_rotvec_pose(self, pose):
        return pose


def test_hover_puts_the_fingertips_not_the_flange_above_the_hole():
    down = np.diag([1.0, -1.0, -1.0, 1.0])
    flange_now = down.copy()
    flange_now[:3, 3] = [0.4, 0.1, 0.6]
    hole = np.eye(4)
    hole[:3, 3] = [0.45, 0.3, 0.05]
    target = hover_hole.plan_hover(FakeUR(flange_now), {"index": 4, "plug": "big_round_black"}, hole, 0.10, 0.2)
    np.testing.assert_allclose(target[:3, 3], [0.45, 0.3, 0.05 + 0.10 + tcp.FLANGE_TO_FINGERTIPS_M], atol=1e-9)
    np.testing.assert_allclose(tcp.fingertips(target)[:3, 3], [0.45, 0.3, 0.15], atol=1e-9)
