import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from packets import PacketBuffer, chunk_to_packet, robot_state  # noqa: E402

TCP_POS = np.array([0.35, -0.01, 0.35])
TCP_ROT = Rotation.from_euler("y", 0.6)


def test_state_at_origin_is_identity():
    np.testing.assert_allclose(robot_state(TCP_POS, TCP_ROT, TCP_POS, TCP_ROT),
                               [0, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-12)


def test_chunk_moves_tcp_along_approach_axis():
    # GR00T z (approach) +1 cm per step = robot TCP x; ends 20 cm ahead of the TCP.
    state9 = robot_state(TCP_POS, TCP_ROT, TCP_POS, TCP_ROT)
    chunk = np.tile(state9, (20, 1))
    chunk[:, 2] = 0.01 * np.arange(1, 21)
    packet = chunk_to_packet(state9, chunk, 0, TCP_POS, TCP_ROT, 0.02, 2.0, 0.1)
    pos, rot = packet.sample(np.array([0, 100]))
    np.testing.assert_allclose(pos[0], TCP_POS, atol=1e-12)
    np.testing.assert_allclose(pos[1], TCP_POS + TCP_ROT.apply([0.2, 0, 0]), atol=1e-9)
    assert (rot[1].inv() * TCP_ROT).magnitude() < 1e-9


def test_buffer_blends_into_new_packet():
    buffer = PacketBuffer(0.02, [-0.02, 0.0, 1.0], 2.0, 0.2)
    buffer.reset(TCP_POS, TCP_ROT)
    state9 = robot_state(TCP_POS, TCP_ROT, TCP_POS, TCP_ROT)
    chunk = np.tile(state9, (20, 1))
    chunk[:, 2] = 0.1
    buffer.step([chunk_to_packet(state9, chunk, 0, TCP_POS, TCP_ROT, 0.02, 2.0, 0.1)])
    for _ in range(20):
        buffer.step()
    pos, _ = buffer.sample()
    np.testing.assert_allclose(pos[2], TCP_POS + TCP_ROT.apply([0.1, 0, 0]), atol=1e-9)
