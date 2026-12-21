"""MIT slot 6 for fixed-arm LowCmd. No publisher, USB or register access."""
import math
import time

CLOSED = 0.0
OPEN = 5.3416      # Joint q at full open after the mid-travel zero (2026-12-21).
TOP = 5.321005     # Upper soft limit, same as config_arm7.yaml.example.
GAP_PER_RAD = 0.095 / (OPEN - CLOSED)
KP, KD = 8.0, 0.3  # Official DM kp; kd 0.3 instead of 1.0 for speed (cube test).
TAU_LIMIT = 0.3    # Default spring torque cap, chosen on the cube test 2026-12-21.
TAU_MAX = 0.4      # Highest cap any caller may ask for.
SPAN = TAU_LIMIT / KP
TAU_FAULT = 1.5 * TAU_MAX
CONTACT_TAU = 0.18 # Above this for CONTACT_TIME while nearly still -> contact.
CONTACT_TIME = 0.05
STALL_SPEED = 0.1  # rad/s
SPEED = 0.3        # rad/s, reference rate
LEASH = 2.0        # reference stays within LEASH * span of feedback


def width_m(q):
    if not math.isfinite(q) or not CLOSED - 0.04 <= q <= OPEN + 0.04:
        raise ValueError(f"Gripper feedback {q:.6f} rad outside calibration [{CLOSED}, {OPEN}]")
    return min(0.095, max(0.0, (q - CLOSED) * GAP_PER_RAD))


class GripperMIT:
    def __init__(self, *, clock=time.monotonic, kp=KP, kd=KD, tau_limit=TAU_LIMIT,
                 contact_tau=CONTACT_TAU, speed=SPEED):
        if not (0 < kp <= 20 and 0 <= kd <= 2 and 0 < contact_tau < tau_limit <= TAU_MAX
                and 0 < speed <= 1.0):
            raise ValueError("Gripper gains or limits out of range")
        self.clock = clock
        self.kp, self.kd, self.speed = kp, kd, speed
        self.span = tau_limit / kp
        self.tau_fault = 1.5 * tau_limit
        self.contact_tau = contact_tau
        self.last = None
        self.fault = None
        self.contact = None  # (hold q, closing sign) while squeezing an object
        self._hist = []
        self.stop()

    def stop(self):
        self._request = None

    def set_target(self, width_m):
        if not 0 <= width_m <= .095:
            self.stop()
            raise ValueError("Expected 0..0.095 m")
        goal = min(TOP, max(CLOSED + .01, CLOSED + width_m / GAP_PER_RAD))
        # A goal further in the squeeze direction keeps the contact hold.
        if self.contact and (goal - self.contact[0]) * self.contact[1] < 0:
            # Restart the reference from the measured position, not the pressed one.
            self.contact, self.last = None, None
            self._hist.clear()
        self._request = goal, self.clock()

    def _detect(self, q, tau, now):
        if abs(tau) <= self.contact_tau:
            self._hist.clear()
            return
        self._hist.append((now, q))
        t0, q0 = self._hist[0]
        if now - t0 >= CONTACT_TIME:
            if abs(q - q0) < STALL_SPEED * (now - t0):
                # Keep pressing at most span past the contact point.
                sign = 1.0 if self.ref > q else -1.0
                self.contact = q + sign * self.span, sign
            self._hist.pop(0)

    def fill(self, low_cmd, feedback):
        c = low_cmd.motor_cmd[6]
        c.mode = 0
        c.q = c.dq = c.kp = c.kd = c.tau = 0.0
        c.reserve = [0, 0, 0]
        req = self._request
        if req is None or self.fault:
            self.last = None
            self.contact = None
            self._hist.clear()
            return
        now = self.clock()
        try:
            goal, stamp = req
            if feedback is None or not 0 <= now - stamp <= .100:
                raise ValueError("Missing feedback or expired target")
            msg, received = feedback
            s = msg.motor_state[6]
            width_m(s.q)
            if not 0 <= now - received <= .030 or s.mode != 1 or not abs(s.dq) <= 1.25:
                raise ValueError("Bad gripper state, speed or DDS age")
            if not abs(s.tau_est) < self.tau_fault:
                raise ValueError(f"Finger torque {s.tau_est:.2f} over {self.tau_fault:.2f} N*m")
            if self.last is None:
                self.ref = s.q
                self.last = now
            dt = now - self.last
            if not 0 <= dt <= .030:
                raise ValueError("Control loop stalled")
            self.last = now
            if self.contact:
                self.ref = self.contact[0]
            else:
                step = dt * self.speed
                self.ref += max(-step, min(step, goal - self.ref))
                # Soft contact slows the fingers before it counts as contact.
                lead = LEASH * self.span
                self.ref = max(s.q - lead, min(s.q + lead, self.ref))
                self._detect(s.q, s.tau_est, now)
                if self.contact:
                    self.ref = self.contact[0]
            if req is self._request:
                c.mode = 1
                c.q = float(max(s.q - self.span, min(s.q + self.span, self.ref)))
                c.kp, c.kd = self.kp, self.kd
        except (AttributeError, TypeError, IndexError, ValueError) as exc:
            self.fault = str(exc) or "Invalid feedback"
