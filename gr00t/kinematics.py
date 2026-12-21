"""TCP kinematics and gravity feed-forward from the pineapple_arm URDF models.

Poses are in the robot base frame the WBC was trained in (the MJCF base_link),
which is the URDF root shifted by `base_from_urdf`; rotations are identical.
"""

import os
import sys

import numpy as np
import pinocchio
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arm import arm_ff  # noqa: E402
from arm import arm_ik  # noqa: E402


class ArmKinematics:
    def __init__(self, base_from_urdf):
        self.offset = np.asarray(base_from_urdf, dtype=float)
        self.model, self.data = arm_ik.IK_MODEL, arm_ik.IK_MODEL.createData()
        frame = self.model.frames[self.model.getFrameId("tcp")]
        if frame.parentJoint != arm_ik.JOINT_ID:
            raise ValueError("URDF tcp frame is not on the IK joint")
        self.joint_to_tcp = frame.placement

    def fk(self, q):
        """TCP (position, Rotation) in the base frame."""
        pinocchio.forwardKinematics(self.model, self.data, arm_ik.mj_arm_to_pin(q))
        tcp = self.data.oMi[arm_ik.JOINT_ID] * self.joint_to_tcp
        return tcp.translation + self.offset, Rotation.from_matrix(tcp.rotation)

    def ik(self, seed, pos, rot):
        """Joint angles for a base-frame TCP pose -> (q, converged)."""
        tcp = pinocchio.SE3(rot.as_matrix(), np.asarray(pos, float) - self.offset)
        joint = tcp * self.joint_to_tcp.inverse()
        q, ok = arm_ik.solve_ik(seed, joint.translation, joint.rotation)
        return np.asarray(q), ok

    @staticmethod
    def gravity(q):
        """Gravity feed-forward in the motor_cmd.tau domain."""
        return arm_ff.motor_tau(arm_ff.gravity_torque(q))
