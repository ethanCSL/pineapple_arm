"""Staged cube grasp test, single DDS writer. Default prints the plan only."""
import argparse
import select
import sys
import time

import numpy as np

from arm_tests.finger_fixed import arm_packet, capture, check, clear, publish, read
from arm.gripper_mit import KD, KP, GripperMIT

STAGES = (0.2, 0.3, 0.4)  # N*m spring torque caps, one close per stage
FRICTION = 0.08           # N*m, measured 0.072-0.077 while moving (2026-12-21)
LATENCY = 0.02            # s, motor + DDS
PINION_M = 0.0089         # m, 17.8 mm/rad gap / 2 fingers
HOLD_S = 2.0


def contact_tau(limit):
    return max(0.15, 0.6 * limit)


def stage_speed(limit, kd, cap):
    # Steady state needs kp*(span - v*L) >= kd*v + friction; keep 30 % margin.
    return min(cap, 0.7 * (limit - FRICTION) / (kd + KP * LATENCY))


def plan(kd, cap):
    for i, lim in enumerate(STAGES, 1):
        v = stage_speed(lim, kd, cap)
        print(f"stage {i}: cap {lim} N*m (~{lim / PINION_M:.0f} N per finger, theory), "
              f"contact {contact_tau(lim):.2f} N*m, close {v:.3f} rad/s ({v * 17.8:.1f} mm/s)")


def zero_slot(msg):
    c = msg.motor_cmd[6]
    c.mode = 0
    c.q = c.dq = c.kp = c.kd = c.tau = 0.0


def run(ctl, kd, cap, stdin=sys.stdin):
    target, start = capture(ctl)
    check(start >= 20, "Open the gripper wider than the cube first")
    print("Arm output zero, fully supported. Start gap mm", round(start, 1), flush=True)
    print("Enter = next stage, o + Enter = open now, q + Enter = quit, Ctrl+C = zero output", flush=True)
    grip, phase, k, t0, taus = None, "wait", 0, 0., []
    prompted = False
    last = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            check(now - last < .03, "Loop delay")
            last = now
            q, _, mm = read(ctl)
            arm_packet(ctl.low_cmd, target, q)
            line = None
            if select.select([stdin], [], [], 0)[0]:
                line = stdin.readline()
                check(bool(line), "Terminal closed")
                line = line.strip().lower()
            if phase == "wait":
                if k == len(STAGES):
                    print("All stages done.", flush=True)
                    break
                lim = STAGES[k]
                if not prompted:
                    print(f"\nStage {k + 1}/{len(STAGES)}: cap {lim} N*m. Put the cube between "
                          f"the fingers, then Enter (q quits).", flush=True)
                    prompted = True
                if line == "q":
                    break
                if line == "":
                    v = stage_speed(lim, kd, cap)
                    grip = GripperMIT(clock=time.monotonic, kd=kd, tau_limit=lim, contact_tau=contact_tau(lim), speed=v)
                    phase, t0, prompted = "close", now, False
                    print(f"Closing at {v * 17.8:.1f} mm/s", flush=True)
            elif line in ("o", "q"):
                print("Opening on request", flush=True)
                phase, t0 = "open", now
                if line == "q":
                    k = len(STAGES) - 1
            if phase == "close":
                grip.set_target(0.)
                if grip.contact:
                    phase, t0, taus = "hold", now, []
                    print(f"Contact at {mm:.1f} mm, holding {HOLD_S:.0f} s", flush=True)
                elif mm < 1. or now - t0 > 90:
                    print("No contact before closing fully; opening", flush=True)
                    phase, t0 = "open", now
            elif phase == "hold":
                grip.set_target(0.)
                taus.append(ctl.low_state.motor_state[6].tau_est)
                if now - t0 >= HOLD_S:
                    tau = float(np.mean(np.abs(taus)))
                    print(f"Held at {mm:.1f} mm, mean |tau| {tau:.3f} N*m "
                          f"(~{tau / PINION_M:.0f} N per finger, theory). Opening", flush=True)
                    phase, t0 = "open", now
            elif phase == "open":
                if grip.span != STAGES[-1] / KP:
                    lim = STAGES[-1]
                    grip = GripperMIT(clock=time.monotonic, kd=kd, tau_limit=lim,
                                      contact_tau=contact_tau(lim), speed=stage_speed(lim, kd, cap))
                grip.set_target(min(.095, start / 1000))
                if abs(mm - min(start, 94.6)) < 1.5:
                    grip, phase, k = None, "wait", k + 1
                    print(f"Open at {mm:.1f} mm", flush=True)
                else:
                    check(now - t0 < 90, "Opening timed out")
            if grip is None:
                zero_slot(ctl.low_cmd)
            else:
                age = ctl._check_age()
                grip.fill(ctl.low_cmd, (ctl.low_state, time.monotonic() - age))
                check(not grip.fault, str(grip.fault))
            ctl._check_age()
            publish(ctl)
            time.sleep(max(0., now + .005 - time.monotonic()))
    finally:
        clear(ctl)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument("--watchdog-verified", action="store_true")
    p.add_argument("--kd", type=float, default=KD, help=f"MIT kd, default {KD}, official 1.0")
    p.add_argument("--max-speed", type=float, default=0.6, help="rad/s cap on closing speed")
    a = p.parse_args()
    plan(a.kd, a.max_speed)
    if not a.run:
        print("Offline only.")
        return
    from arm_tests.arm_drag_D2 import LatestDrag
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    check(a.watchdog_verified, "Verify CAN timeout first")
    check(sys.stdin.isatty(), "Interactive terminal required")
    check(input("Arm supported, area clear, only writer and arm7 bridge? Type GRIP7: ") == "GRIP7",
          "Cancelled")
    ChannelFactoryInitialize(1, "lo")
    ctl = LatestDrag(np.ones(6), np.ones(6), dt=.005, state_timeout=.03)
    run(ctl, a.kd, a.max_speed)


if __name__ == "__main__":
    main()
