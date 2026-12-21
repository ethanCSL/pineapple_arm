"""Single DDS writer for a supported fixed arm. Default is offline."""
import argparse
import select
import sys
import time

import numpy as np

from arm_tests import arm_smooth_move as sm
from arm_tests.arm_drag_D2 import LatestDrag
from arm.gripper_mit import GripperMIT, TAU_FAULT, TAU_LIMIT, width_m


def check(condition, why):
    if not condition:
        raise RuntimeError(why)


def read(ctl):
    q, v, tau, _, valid = ctl.snapshot()
    check(valid and np.isfinite([q, v, tau]).all(), "Invalid or stale feedback")
    motors = ctl.low_state.motor_state[:7]
    check(len(motors) == 7 and all(m.mode == 1 for m in motors), "Need seven enabled motors")
    check(np.all(abs(tau) < sm.SAFETY_TAU) and max(abs(v)) < .5, "Arm load/speed")
    f = motors[6]
    check(abs(f.dq) < 1.25 and abs(f.tau_est) < TAU_FAULT, "Finger load/speed")
    return q, v, width_m(f.q)*1000


def capture(ctl):
    ctl.wait_for_state()
    initial, _, _ = read(ctl)
    for _ in range(60):
        time.sleep(.005)
        q, v, mm = read(ctl)
        check(max(abs(q-initial)) < .01 and max(abs(v)) < .08, "Support arm and keep still")
        check(abs(ctl.low_state.motor_state[6].dq) < .08, "Finger moving")
    return q.copy(), mm


def arm_packet(msg, target, measured):
    check(max(abs(measured-target)) < .06, "Arm drift")
    for i, m in enumerate(msg.motor_cmd[:6]):
        m.mode = 1
        m.q, m.dq = float(target[i]), 0.
        m.kp, m.kd, m.tau = 0., 0., 0.


def publish(ctl):
    ctl.low_cmd.crc = ctl.crc.Crc(ctl.low_cmd)
    check(ctl.pub.Write(ctl.low_cmd) is not False, "DDS publish failed")


def clear(ctl):
    ctl.low_cmd.motor_cmd[6].mode = 0
    for m in ctl.low_cmd.motor_cmd[:7]:
        m.kp = m.kd = m.tau = m.dq = 0.
    for _ in range(3):
        publish(ctl)
        time.sleep(.005)


def execute(ctl, action):
    grip = GripperMIT(clock=time.monotonic)
    target, start = capture(ctl)
    check(action != "cycle" or start >= 94, "Cycle requires open fingers")
    print("Zero arm output, fully supported, initial q", target, "gap mm", round(start, 2), flush=True)
    begin = last = time.monotonic()
    release = None
    holding = False
    sent = False
    peak = 0.
    minimum = start
    try:
        while True:
            now = time.monotonic()
            check(now-last < .03, "Loop delay")
            last = now
            q, v, mm = read(ctl)
            peak = max(peak, max(abs(q-target)))
            t = now-begin
            arm_packet(ctl.low_cmd, target, q)
            u = t-1.5
            if u < 0:
                check(abs(mm-start) < 1., "Finger drift before test")
                if u > -.25:
                    check(max(abs(q-target)) < .025 and max(abs(v)) < .12, "Arm not settled")
            elif not holding:
                duration = 2 if action == "hold" else 8
                if u < duration:
                    minimum = min(minimum, mm)
                    goal = start if action == "hold" else (
                        max(85., start-3*u) if u < 4 else min(94.5, 85+3*(u-4)))
                    check(abs(mm-goal) <= (1 if action == "hold" else 3), "Finger tracking")
                    grip.set_target(goal/1000)
                else:
                    grip.stop()
                    holding = True
                    ok = action == "hold" or (abs(minimum-85)<1.5 and abs(mm-94.5)<1.5)
                    print("PASS" if ok else "INCOMPLETE", "min/final mm", minimum, mm,
                          "peak arm drift rad", peak, flush=True)
                    print("Arm output zero. Keep supported, then type release.", flush=True)
            age = ctl._check_age()
            grip.fill(ctl.low_cmd, (ctl.low_state, time.monotonic()-age))
            check(not grip.fault, str(grip.fault))
            ctl._check_age()
            sent = True
            publish(ctl)
            if release is not None:
                break
            if holding and release is None and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                check(bool(line), "Terminal closed")
                if line.strip() == "release":
                    release = now
            time.sleep(max(0., now+.005-time.monotonic()))
    finally:
        if sent:
            clear(ctl)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["hold","cycle"], nargs="?", default="hold")
    p.add_argument("--run", action="store_true")
    p.add_argument("--watchdog-verified", action="store_true")
    a = p.parse_args()
    if not a.run:
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
        msg = unitree_go_msg_dds__LowCmd_()
        q = np.array([0., .6, -.8, 0., 0., 0.])
        arm_packet(msg, q, q)
        print("Offline only. Arm kp/kd/tau:", [(m.kp,m.kd,m.tau) for m in msg.motor_cmd[:6]])
        return
    check(a.watchdog_verified, "Verify CAN timeout first")
    check(sys.stdin.isatty(), "Interactive terminal required")
    check(input(f"Motor MIT PD, spring torque cap {TAU_LIMIT} N*m. Hardware limits verified, arm supported, area clear, only writer and arm7 bridge? Type HOLD7: ") == "HOLD7",
          "Cancelled")
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(1, "lo")
    ctl = LatestDrag(np.ones(6), np.ones(6), dt=.005, state_timeout=.03)
    execute(ctl, a.action)


if __name__ == "__main__":
    main()
