"""One empty EP000 gripper cycle. Offline by default, no arm trajectory."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import yaml

from arm.gripper_mit import GAP_PER_RAD, GripperMIT
from arm_tests.finger_fixed import arm_packet, capture, check, clear, publish, read

ROOT = Path(__file__).resolve().parents[1]
INITIAL_MM = 87.086654
# Final grip_stages cycle in grip_log_160633, same speed for both directions.
BASE_RAD_S = 0.7 * (0.4 - 0.08) / (0.3 + 8 * 0.02)
RATES = tuple(BASE_RAD_S * GAP_PER_RAD * 1000 + i * .25 for i in range(3))
MAX_RATE = 5.0  # original empty replay cap, mm/s
DOUBLE_TARGET = 2 * RATES[0]
DOUBLE_RATE = min(DOUBLE_TARGET, MAX_RATE)
DT = .005
SHA = "24a05190ec1427ffe5276b34e63d7fcaea84355a12c8f61e3401728d023c1f01"


def demo():
    path = ROOT / "gr00t/ep000.npz"
    if not path.exists():
        cfg = yaml.safe_load((ROOT / "gr00t/configs/sim.yaml").read_text())
        path = Path(cfg["smoke"]["replay"])
    check(hashlib.sha256(path.read_bytes()).hexdigest() == SHA, "Expected direct342 EP000")
    with np.load(path, allow_pickle=False) as data:
        widths = data["state"][:, 9].astype(float) * 1000
        t = data["timestamp"].astype(float).reshape(-1)
    check(len(t) == len(widths) and np.all(np.diff(t) > 0), "Bad demo clock")
    check(np.all((20 <= widths) & (widths <= 90)), "Gap outside empty replay bounds")
    return t, widths


def plan(recording, start, rate):
    t, widths = recording
    check(80 <= start <= 95, "Require a stable open gripper (80-95 mm)")
    check(0 < rate <= MAX_RATE, "Unsupported replay speed")
    gaps = np.r_[min(start, 94.6), INITIAL_MM, INITIAL_MM, widths, widths[-1]]
    # Stretch fast intervals individually, keeping both ends of each stroke.
    nominal = np.r_[.5, 1., .25, np.diff(t) / .5, 1.]
    duration = np.maximum(nominal, np.abs(np.diff(gaps)) / rate)
    return np.r_[0., np.cumsum(duration)], gaps


def execute(ctl, recording, log, rate):
    anchor, start = capture(ctl)
    times, gaps = plan(recording, start, rate)
    grip = GripperMIT(clock=time.monotonic, speed=rate / (1000 * GAP_PER_RAD))
    elapsed = 0.
    goal = gaps[0]
    lag_since = None
    begin = last = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            check(0 <= now - last < .030, "Loop delay")
            dt, last = now - last, now
            q, _, mm = read(ctl)
            arm_packet(ctl.low_cmd, anchor, q)
            finger = ctl.low_state.motor_state[6]
            # Slow the demo clock as lag grows. Never catch up by jumping ahead.
            lag = abs(mm - goal)
            scale = max(0., min(1., (2. - lag) / 1.))
            elapsed = min(times[-1], elapsed + dt * scale)
            goal = float(np.interp(elapsed, times, gaps))
            age = ctl._check_age()
            log.append((now - begin, goal, mm, finger.dq * GAP_PER_RAD * 1000,
                        finger.tau_est, age, max(abs(q - anchor))))
            check(max(lag, abs(mm - goal)) < 3., "Tracking error over 3 mm")
            if lag < 1.8:
                lag_since = None
            elif lag_since is None:
                lag_since = now
            check(lag_since is None or now - lag_since < .35, "Tracking error sustained")
            check(now - begin < times[-1] * 1.5, "Replay timeout")
            grip.set_target(goal / 1000)
            grip.fill(ctl.low_cmd, (ctl.low_state, time.monotonic() - age))
            check(not grip.fault, str(grip.fault))
            check(not grip.contact, "Unexpected contact during empty replay")
            ctl._check_age()
            publish(ctl)
            if elapsed >= times[-1]:
                check(abs(mm - gaps[-1]) < 1.5 and abs(finger.dq) < .08, "Not settled")
                break
            time.sleep(max(0., now + DT - time.monotonic()))
    finally:
        clear(ctl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--watchdog-verified", action="store_true")
    speeds = parser.add_mutually_exclusive_group()
    speeds.add_argument("--double", action="store_true", help="Request twice stage 1, subject to replay limit")
    speeds.add_argument("--stage", type=int, choices=range(1, len(RATES)+1), default=1,
                        help="One cycle only, inspect the previous log before increasing")
    args = parser.parse_args()
    requested = DOUBLE_TARGET if args.double else RATES[args.stage - 1]
    rate = min(requested, MAX_RATE)
    label = "double" if args.double else f"stage{args.stage}"
    if requested > rate:
        print(f"Requested {requested:.2f} mm/s, effective limit {rate:.2f} mm/s")
    recording = demo()
    times, gaps = plan(recording, INITIAL_MM, rate)
    print(f"EP000 empty: {INITIAL_MM:.2f} -> {min(gaps):.2f} -> {gaps[-1]:.2f} mm, "
          f"{label}, 0.5x capped at {rate:.2f} mm/s, {times[-1]:.1f} s nominal, slower if lagging")
    if not args.run:
        print("Offline only, no DDS.")
        return
    check(args.watchdog_verified and sys.stdin.isatty(), "Verify loss-of-command stop first")
    folder = ROOT / "output/grip_replay"
    folder.mkdir(parents=True, exist_ok=True)
    check(input("Independent stop and timeout tested, hardware limits verified, seven-axis "
                "bridge only, arm mechanically supported, fingers empty, area clear? "
                "Type EMPTY7: ") == "EMPTY7", "Cancelled")
    from arm_tests.arm_drag_D2 import LatestDrag
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(1, "lo")
    ctl = LatestDrag(np.ones(6), np.ones(6), dt=DT, state_timeout=.030)
    log = []
    try:
        execute(ctl, recording, log, rate)
        print("Finished, zero commands sent. Motors still enabled.")
    finally:
        if log:
            path = folder / f"ep000_{label}_{time.time_ns()}.csv"
            np.savetxt(path, log, delimiter=",", comments="",
                       header="t_s,goal_mm,gap_mm,speed_mm_s,tau_nm,age_s,arm_drift_rad")
            _, target, gap, speed, tau = np.asarray(log).T[:5]
            print(f"Peak feedback {max(abs(speed)):.2f} mm/s, "
                  f"max error {max(abs(target-gap)):.2f} mm, peak torque {max(abs(tau)):.3f} Nm")
            print(path)


if __name__ == "__main__":
    main()

