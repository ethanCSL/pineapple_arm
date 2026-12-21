"""Offline staged-grasp test with a simulated cube. No DDS initialization."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC
from arm_tests import grip_stages as app
from arm.gripper_mit import GAP_PER_RAD, OPEN


class Enter:
    def readline(self):
        return "\n"


class Fake:
    def __init__(self, cube_mm):
        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.q = np.array([.1, .65, -.8, .1, -.12, .05])
        self.g, self.dq, self.tau = OPEN, 0., 0.
        self.block = None if cube_mm is None else cube_mm / 1000 / GAP_PER_RAD
        self.now, self.pub, self.crc = 0., self, CRC()
        self.peak = 0.
        self.state()

    def state(self):
        self.low_state = NS(motor_state=[NS(mode=1, q=x, dq=0., tau_est=0.) for x in self.q]
                            + [NS(mode=1, q=self.g, dq=self.dq, tau_est=self.tau)])

    def wait_for_state(self):
        pass

    def _check_age(self):
        return .001

    def snapshot(self):
        self.state()
        return self.q.copy(), np.zeros(6), np.zeros(6), self.now, True

    def Write(self, msg):
        assert all(m.kp == m.kd == m.tau == m.dq == 0 for m in msg.motor_cmd[:6])
        f = msg.motor_cmd[6]
        if f.mode:
            assert f.tau == f.dq == 0 and f.kp == 8.
            g = f.q if self.block is None else max(self.block, f.q)
            self.dq, self.g = (g - self.g) / .005, g
            self.tau = f.kp * (f.q - g) if g != f.q else 0.
            self.peak = max(self.peak, abs(self.tau))
        else:
            self.dq = self.tau = 0.
        return True

    def sleep(self, dt):
        self.now += max(dt, .005)
        assert self.now < 900


for cube in (50., None):
    c = Fake(cube)
    with patch.object(app.time, "monotonic", lambda: c.now), patch.object(app.time, "sleep", c.sleep), \
         patch.object(app.select, "select", lambda *a: ([1], [], [])):
        app.run(c, 1.0, 0.6, stdin=Enter())
    assert all(m.tau == m.kp == m.kd == 0 for m in c.low_cmd.motor_cmd[:7])
    assert c.peak <= max(app.STAGES) + 1e-9, c.peak
    if cube:
        assert abs(c.block - c.g) > .5  # reopened after the last stage
    print("PASS cube", cube, "peak spring", round(c.peak, 3), "sim s", round(c.now, 1))
