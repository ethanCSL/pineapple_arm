"""No DDS. Exercise the complete EP000 command path with a virtual clock."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC

from arm.gripper_mit import GAP_PER_RAD
from arm_tests import grip_replay as app


class Fake:
    def __init__(self, fault):
        self.fault = fault
        self.now = 0.
        self.q = np.zeros(6)
        self.finger = .09 / GAP_PER_RAD
        self.speed = 0.
        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.pub, self.crc = self, CRC()

    def wait_for_state(self):
        pass

    def _check_age(self):
        return .001

    def sleep(self, dt):
        self.now += dt
        assert self.now < 70

    def snapshot(self):
        fault = self.fault if self.now > 3 else None
        q = self.q.copy()
        if fault == "drift":
            q[0] += .07
        motors = [NS(q=x, mode=1, dq=0., tau_est=0.) for x in q]
        motors.append(NS(mode=1, q=self.finger, dq=1.4 if fault == "speed" else self.speed,
                         tau_est=.5 if fault == "torque" else 0.))
        self.low_state = NS(motor_state=motors)
        return q, np.zeros(6), np.zeros(6), self.now, fault != "stale"

    def Write(self, msg):
        assert all(m.kp == m.kd == m.dq == m.tau == 0 for m in msg.motor_cmd[:6])
        c = msg.motor_cmd[6]
        if c.mode:
            assert c.kp == 8 and c.kd == .3 and c.dq == c.tau == 0
            if self.fault != "stuck":
                step = c.q - self.finger
                if self.fault == "slow":
                    limit = .22 * app.DT
                    step = min(limit, max(-limit, step))
                self.speed = step / app.DT
                self.finger += step
        return True


def exercise(rate):
    data = app.demo()
    for fault, error in [(None, None), ("drift", "Arm drift"), ("speed", "Finger load/speed"),
                         ("stale", "stale"), ("torque", "Finger torque"), ("stuck", "Tracking error")]:
        fake, log = Fake(fault), []
        with patch.object(app.time, "monotonic", lambda: fake.now), patch.object(app.time, "sleep", fake.sleep):
            try:
                app.execute(fake, data, log, rate)
            except RuntimeError as exc:
                assert error and error in str(exc), exc
            else:
                assert not fault
                t, target, gap = np.asarray(log).T[:3]
                assert np.max(abs(np.diff(target) / np.diff(t))) <= rate + 1e-6
                assert abs(min(gap) - 26.46) < .1 and abs(gap[-1] - 87.66) < .1
        assert all(m.kp == m.kd == m.dq == m.tau == 0 for m in fake.low_cmd.motor_cmd[:7])
        print("PASS", fault or "full replay", len(log))


def test_replay():
    assert np.allclose(np.diff(app.RATES), .25)
    assert app.DOUBLE_TARGET == 2 * app.RATES[0]
    assert app.DOUBLE_RATE == 5.0
    fake, log = Fake("slow"), []
    data = app.demo()
    with patch.object(app.time, "monotonic", lambda: fake.now), patch.object(app.time, "sleep", fake.sleep):
        app.execute(fake, data, log, app.DOUBLE_RATE)
    t, target, gap = np.asarray(log).T[:3]
    assert t[-1] > app.plan(data, 90., app.DOUBLE_RATE)[0][-1] + 1
    assert max(abs(target-gap)) < 1.8
    assert max(abs(np.diff(target)/np.diff(t))) <= app.DOUBLE_RATE + 1e-6
    print("PASS slow", t[-1], max(abs(target-gap)))
    for rate in {min(v, app.MAX_RATE) for v in (*app.RATES, app.DOUBLE_RATE)}:
        print(f"Testing {rate:.2f} mm/s")
        exercise(rate)


if __name__ == "__main__":
    test_replay()

