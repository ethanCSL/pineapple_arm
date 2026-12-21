"""rt/lowstate in, rt/lowcmd out: the only robot-facing layer.

The same topics serve the real arm (eth0) and dds_sim_robot.py (lo), so nothing
above this module knows which one it drives.
"""

import threading
import time
from dataclasses import dataclass

import numpy as np
from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC


@dataclass
class ArmState:
    q: np.ndarray
    dq: np.ndarray
    count: int  # lowstate samples so far; unchanged means no new sample
    received: float  # time.monotonic() of the sample
    msg: object  # raw LowState_, for GripperMIT


@dataclass
class ArmCmd:
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray

    def blend(self, other, w):
        """(1 - w) * self + w * other, field by field."""
        mix = lambda a, b: (1.0 - w) * np.asarray(a) + w * np.asarray(b)  # noqa: E731
        return ArmCmd(mix(self.q, other.q), mix(self.kp, other.kp),
                      mix(self.kd, other.kd), mix(self.tau, other.tau))


class RobotIO:
    def __init__(self, domain, net_interface, motor_idx):
        ChannelFactoryInitialize(domain, net_interface)
        self.motor_idx = list(motor_idx)
        self._lock, self._state, self._count = threading.Lock(), None, 0
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.subscriber.Init(self._on_state, 10)
        self.msg, self.crc = unitree_go_msg_dds__LowCmd_(), CRC()
        self.msg.head[0], self.msg.head[1] = 0xFE, 0xEF
        self.msg.level_flag, self.msg.gpio = 0xFF, 0
        for m in self.motor_idx:
            self.msg.motor_cmd[m].mode = 0x01
        self.publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.publisher.Init()

    def _on_state(self, msg):
        q = np.array([msg.motor_state[m].q for m in self.motor_idx])
        dq = np.array([msg.motor_state[m].dq for m in self.motor_idx])
        with self._lock:
            self._count += 1
            self._state = ArmState(q, dq, self._count, time.monotonic(), msg)

    def read(self):
        """Latest ArmState, or None before the first sample."""
        with self._lock:
            return self._state

    def write(self, cmd, fill_extra=None):
        """Arm command; fill_extra(low_cmd) adds other slots (the gripper)."""
        for j, m in enumerate(self.motor_idx):
            c = self.msg.motor_cmd[m]
            c.q, c.dq = float(cmd.q[j]), 0.0
            c.kp, c.kd, c.tau = float(cmd.kp[j]), float(cmd.kd[j]), float(cmd.tau[j])
        if fill_extra is not None:
            fill_extra(self.msg)
        self.msg.crc = self.crc.Crc(self.msg)
        self.publisher.Write(self.msg)
