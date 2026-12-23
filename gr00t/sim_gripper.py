"""Continuous width tracking for the isolated MuJoCo DDS instance."""

from arm.gripper_mit import GripperMIT


class SimGripper(GripperMIT):
    def __init__(self, dds, *, clock):
        if dds["domain"] != 31 or dds["net_interface"] != "lo":
            raise ValueError("SimGripper requires simulator domain 31 on loopback")
        super().__init__(clock=clock, kp=0.8, kd=0.016)
