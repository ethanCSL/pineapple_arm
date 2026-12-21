"""WBC packet buffer and GR00T chunk -> packet conversion.

Ported from mjlab scripts/sim2sim/closed_loop/{packet_buffer,gr00t_adapter}.py,
which follow the training TrajectoryPacketBuffer. numpy/scipy only.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# Columns are iPhUMI TCP axes (x image right, y image down, z approach) in the
# robot TCP frame (x approach, y left, z up): R_umi = R_robot @ UMI_IN_ROBOT.
UMI_IN_ROBOT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass
class Packet:
    """TCP-local plan; knot k is the target k control ticks after capture."""

    stamp: int
    anchor_pos: np.ndarray
    anchor_rot: Rotation
    pos: np.ndarray
    rot: Rotation

    @classmethod
    def from_world(cls, stamp, tcp_pos, tcp_rot, pos_w, rot_w):
        inverse = tcp_rot.inv()
        return cls(stamp, np.array(tcp_pos), tcp_rot,
                   inverse.apply(pos_w - tcp_pos), inverse * rot_w)

    @classmethod
    def hold(cls, stamp, tcp_pos, tcp_rot, count):
        return cls(stamp, np.array(tcp_pos), tcp_rot, np.zeros((count, 3)),
                   Rotation.identity(count))

    def sample(self, ticks):
        # Past the last knot the plan holds its final pose.
        index = np.clip(ticks - self.stamp, 0, len(self.pos) - 1)
        return (self.anchor_pos + self.anchor_rot.apply(self.pos[index]),
                self.anchor_rot * self.rot[index])


class PacketBuffer:
    def __init__(self, dt, offsets, horizon=2.0, blend_time=0.2):
        if blend_time < dt:
            raise ValueError("blend_time must cover a control tick")
        self.dt, self.blend_time = dt, blend_time
        self.offsets = np.asarray(offsets, dtype=float)
        self.count = round(horizon / dt) + 1
        self.history_len = round(max(0.0, -self.offsets.min()) / dt) + 1
        self.zero = int(np.flatnonzero(self.offsets == 0.0)[0])

    def reset(self, tcp_pos, tcp_rot):
        """Start at tick 0, holding the TCP."""
        self.ticks = 0
        self.active = self.previous = Packet.hold(0, tcp_pos, tcp_rot, self.count)
        self.blend_start = -math.ceil(self.blend_time / self.dt)
        self.history_pos = np.repeat(np.asarray(tcp_pos, float)[None], self.history_len, 0)
        self.history_rot = Rotation.concatenate([tcp_rot] * self.history_len)
        self._push()

    def step(self, arrivals=()):
        """Advance one control tick, then apply packets that arrived by now."""
        self.ticks += 1
        for packet in arrivals:
            self.previous, self.active = self.active, packet
            self.blend_start = self.ticks
        self._push()

    def sample(self):
        """World targets at the offsets; negative offsets read executed history."""
        lag = np.round(self.offsets / self.dt).astype(int)
        pos, rot = self._future(self.ticks + lag)
        past = lag < 0
        index = np.clip(-lag, 0, self.history_len - 1)[past]
        pos[past] = self.history_pos[index]
        quat = rot.as_quat()
        quat[past] = self.history_rot[index].as_quat()
        return pos, Rotation.from_quat(quat)

    def _future(self, ticks):
        old_p, old_r = self.previous.sample(ticks)
        new_p, new_r = self.active.sample(ticks)
        u = np.clip((ticks - self.blend_start) * self.dt / self.blend_time, 0.0, 1.0)
        w = u**3 * (10 - 15 * u + 6 * u**2)
        pos = old_p + w[:, None] * (new_p - old_p)
        rot = old_r * Rotation.from_rotvec(w[:, None] * (old_r.inv() * new_r).as_rotvec())
        return pos, rot

    def _push(self):
        pos, rot = self._future(np.array([self.ticks]))
        self.history_pos = np.concatenate((pos, self.history_pos[:-1]))
        self.history_rot = Rotation.concatenate((rot, self.history_rot[:-1]))


def rot6d_to_matrix(rot6d):
    """First two matrix rows -> rotation, Gram-Schmidt like GR00T's pose.py."""
    rows = np.asarray(rot6d, dtype=float).reshape(-1, 2, 3)
    r0 = rows[:, 0] / np.linalg.norm(rows[:, 0], axis=-1, keepdims=True)
    r1 = rows[:, 1] - np.sum(r0 * rows[:, 1], -1, keepdims=True) * r0
    r1 /= np.linalg.norm(r1, axis=-1, keepdims=True)
    return np.stack((r0, r1, np.cross(r0, r1)), axis=1)


def pose9_to_matrix(pose9):
    pose9 = np.atleast_2d(pose9)
    out = np.tile(np.eye(4), (len(pose9), 1, 1))
    out[:, :3, :3] = rot6d_to_matrix(pose9[:, 3:9])
    out[:, :3, 3] = pose9[:, :3]
    return out


def matrix_to_pose9(matrix):
    matrix = np.asarray(matrix).reshape(-1, 4, 4)
    return np.concatenate((matrix[:, :3, 3], matrix[:, :2, :3].reshape(-1, 6)), -1)


def robot_state(tcp_pos, tcp_rot, origin_pos, origin_rot):
    """Robot TCP -> GR00T tcp_pose 9D relative to the rollout-start TCP."""
    origin = origin_rot * Rotation.from_matrix(UMI_IN_ROBOT)
    current = tcp_rot * Rotation.from_matrix(UMI_IN_ROBOT)
    pose = np.eye(4)
    pose[:3, :3] = (origin.inv() * current).as_matrix()
    pose[:3, 3] = origin.inv().apply(np.asarray(tcp_pos) - origin_pos)
    return matrix_to_pose9(pose)[0]


def chunk_to_packet(state9, action9, stamp, tcp_pos, tcp_rot, dt, horizon, step):
    """Absolute GR00T chunk -> TCP-local packet on the WBC control grid.

    Action k is the pose (k + 1) * step after the observation; knot 0 is the TCP
    at capture, which anchors the packet as in training.
    """
    rel = np.linalg.inv(pose9_to_matrix(state9)[0]) @ pose9_to_matrix(action9)
    pos = rel[:, :3, 3] @ UMI_IN_ROBOT.T
    rot = UMI_IN_ROBOT @ rel[:, :3, :3] @ UMI_IN_ROBOT.T
    knot_t = np.arange(len(rel) + 1) * step
    knot_p = np.concatenate((np.zeros((1, 3)), pos))
    knot_r = Rotation.concatenate((Rotation.identity(1), Rotation.from_matrix(rot)))
    grid = np.clip(np.arange(round(horizon / dt) + 1) * dt, 0.0, knot_t[-1])
    grid_p = np.stack([np.interp(grid, knot_t, knot_p[:, i]) for i in range(3)], -1)
    return Packet(stamp, np.array(tcp_pos), tcp_rot, grid_p, Slerp(knot_t, knot_r)(grid))
