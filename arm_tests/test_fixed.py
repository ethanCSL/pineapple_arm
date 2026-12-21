"""Offline integration test. No DDS initialization."""
import io
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC
from arm_tests import finger_fixed as app
from arm.gripper_mit import OPEN, width_m, GripperMIT, KP, KD, SPAN, TAU_LIMIT



def check_gains():
    cmd = unitree_go_msg_dds__LowCmd_()
    s = NS(q=2., dq=0., mode=1)
    state = NS(motor_state=[None]*6+[s])
    now = 0.
    s.tau_est = 0.
    grip = GripperMIT(clock=lambda: now)
    grip.set_target(width_m(s.q + .1))
    grip.fill(cmd, (state, now))
    now += .005
    s.dq = .2
    grip.fill(cmd, (state, now))
    m = cmd.motor_cmd[6]
    assert m.mode and s.q < m.q <= s.q + .01 and m.tau == m.dq == 0
    assert (m.kp, m.kd) == (KP, KD) == (8., .3)
    s.tau_est = .61
    grip.fill(cmd, (state, now))
    assert grip.fault and not m.mode and m.kp == m.kd == m.tau == 0


check_gains()


def check_contact():
    # Fingers stop on an object at 2.5 rad while closing from 3.0 rad.
    cmd = unitree_go_msg_dds__LowCmd_()
    s = NS(q=3., dq=0., mode=1, tau_est=0.)
    state = NS(motor_state=[None]*6+[s])
    now = 0.
    grip = GripperMIT(clock=lambda: now)
    for _ in range(800):
        grip.set_target(0.)
        grip.fill(cmd, (state, now))
        m = cmd.motor_cmd[6]
        assert not grip.fault and m.mode, grip.fault
        spring = KP * (m.q - s.q)
        assert abs(spring) <= TAU_LIMIT + 1e-9 and abs(grip.ref - s.q) <= 2 * SPAN + 1e-9
        q = max(2.5, m.q)
        s.dq, s.q = (q - s.q) / .005, q
        s.tau_est = KP * (m.q - s.q)
        now += .005
    assert grip.contact and abs(m.q - (2.5 - SPAN)) < 1e-9 and abs(s.tau_est + TAU_LIMIT) < 1e-9
    grip.set_target(width_m(2.8))
    assert grip.contact is None
    print("PASS contact hold at", round(s.q, 3), "spring", round(s.tau_est, 3))


check_contact()


class Fake:
    def __init__(self, fault):
        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.q = np.array([.1,.65,-.8,.1,-.12,.05])
        self.finger = OPEN
        self.now = 0.
        self.fault = fault
        self.pub = self
        self.crc = CRC()
        self.packets = 0
        self.active = 0
        self.minimum = OPEN

    def wait_for_state(self):
        pass

    def _check_age(self):
        return .001

    def snapshot(self):
        q = self.q.copy()
        if self.now > 2:
            q[0] += .07 if self.fault=="drift" else .002
        self.low_state = NS(motor_state=[
            NS(mode=1, q=x, dq=0., tau_est=0.) for x in [*q,self.finger]])
        return q,np.zeros(6),np.zeros(6),self.now,not(self.fault=="stale" and self.now>2)

    def Write(self,msg):
        self.packets += 1
        assert [m.q for m in msg.motor_cmd[:6]] == list(self.q)
        f=msg.motor_cmd[6]
        assert all(m.kp == m.kd == m.tau == m.dq == 0 for m in msg.motor_cmd[:6])
        if f.mode:
            self.active+=1
            assert (f.kp, f.kd) == (8., .3)
            assert f.tau == f.dq == 0
            self.finger=f.q
            self.minimum=min(self.minimum,self.finger)
        return True

    def sleep(self,dt):
        self.now+=dt
        assert self.now<12


for action,fault in [("hold",None),("cycle",None),("hold","drift"),("cycle","stale")]:
    c=Fake(fault)
    with patch.object(app.time,"monotonic",lambda:c.now),patch.object(app.time,"sleep",c.sleep), \
         patch.object(app.select,"select",lambda *a:([1],[],[])),patch.object(app.sys,"stdin",io.StringIO("release\n")):
        try:
            app.execute(c,action)
        except RuntimeError as e:
            assert fault and fault in str(e),e
        else:
            assert not fault and c.active>300
            if action=="cycle":
                assert c.minimum < OPEN-.50 and c.finger>OPEN-.08
        assert all(m.tau==m.kp==m.kd==0 for m in c.low_cmd.motor_cmd[:7])
        print("PASS",action,fault,c.packets)
