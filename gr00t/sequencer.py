"""One episode, rest to rest: no DDS, no clock, so tests can drive it.

WAIT_STATE -> TO_START (PD + gravity) -> HANDOVER (PD fades into the tracker)
-> HOLD -> ALIGN -> GR00T -> HANDBACK (tracker fades into PD) -> RETURN_START
-> RETURN_REST -> DONE. stop() from any phase takes the shortest way back.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from packets import Packet
from robot_io import ArmCmd
from sources import OPEN_WIDTH

PHASES = ("WAIT_STATE", "TO_START", "HANDOVER", "HOLD", "ALIGN", "GR00T",
          "HANDBACK", "RETURN_START", "RETURN_REST", "DONE")
TRACKING = ("HANDOVER", "HOLD", "ALIGN", "GR00T")


def min_jerk(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u**2)


class StabilityGate:
    """Passes once every fresh sample for `window` seconds is inside tolerance."""

    def __init__(self, cfg, dt):
        self.cfg, self.need = cfg, max(1, round(cfg["window"] / dt))
        self.reset(0.0)

    def reset(self, now):
        self.count, self.start = 0, now

    def update(self, now, pos_err, rot_err, dq, fresh):
        ok = (pos_err < self.cfg["pos_tol"] and rot_err < self.cfg["rot_tol"]
              and np.abs(dq).max() < self.cfg["joint_vel_tol"])
        if not ok:
            self.count = 0
        elif fresh:
            self.count += 1
        if now - self.start > self.cfg["timeout"] and self.count < self.need:
            raise RuntimeError(f"not stable after {self.cfg['timeout']} s: pos {pos_err:.4f} m,"
                               f" rot {rot_err:.4f} rad, |dq| {np.abs(dq).max():.3f}")
        return self.count >= self.need


class Sequencer:
    def __init__(self, cfg, kin, tracker, buffer, episode, kp, kd):
        self.cfg, self.kin, self.tracker = cfg, kin, tracker
        self.buffer, self.episode = buffer, episode
        self.kp, self.kd = np.asarray(kp, float), np.asarray(kd, float)
        self.rest_q = np.asarray(cfg["rest_q"], float)
        self.start_q = np.asarray(cfg["start_q"], float)
        pose = cfg["gr00t_start_pose"]
        self.align_pos = np.asarray(pose["pos"], float)
        self.align_rot = Rotation.from_quat(pose["quat_wxyz"], scalar_first=True)
        self.gate = StabilityGate(cfg["stable"], buffer.dt)
        self.phase, self.t_phase = "WAIT_STATE", 0.0
        self.stop_reason, self.target_now = None, None
        self.gripper_width, self.extra = episode.width, []
        self.measured_width = OPEN_WIDTH  # set by the caller each tick
        self._stop = False

    def stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason, self._stop = reason, True

    # PD moves ---------------------------------------------------------------

    def _move(self, now, phase, q0, q1):
        self.phase, self.t_phase = phase, now
        self.q0, self.q1 = np.array(q0, float), np.array(q1, float)

    def _pd(self, now, q, dq):
        """Min-jerk PD to q1; returns (cmd, arrived)."""
        u = (now - self.t_phase) / self.cfg["move_seconds"]
        cmd = ArmCmd(self.q0 + min_jerk(u) * (self.q1 - self.q0), self.kp, self.kd,
                     self.kin.gravity(q))
        settle = self.cfg["settle"]
        arrived = (u >= 1.0 and np.abs(q - self.q1).max() < settle["joint_tol"]
                   and np.abs(dq).max() < settle["joint_vel_tol"])
        if not arrived and now - self.t_phase > self.cfg["move_seconds"] + settle["timeout"]:
            raise RuntimeError(f"{self.phase}: |q - goal| {np.abs(q - self.q1).max():.3f}, "
                               f"|dq| {np.abs(dq).max():.3f}")
        return cmd, arrived

    def _hold(self, q_goal, q):
        return ArmCmd(np.array(q_goal, float), self.kp, self.kd, self.kin.gravity(q))

    # Control tick -----------------------------------------------------------

    def tick(self, now, q, dq, fresh):
        tcp_pos, tcp_rot = self.kin.fk(q)
        self.target_now = None
        if self.phase == "WAIT_STATE":
            off = np.abs(q - self.rest_q).max()
            if off > self.cfg["rest_tol"]:
                raise RuntimeError(f"arm is {off:.3f} rad from rest; move it there first")
            self._move(now, "TO_START", q, self.start_q)
        if self._stop:
            self._stop = False
            self._begin_return(now, q, tcp_pos, tcp_rot)

        if self.phase in ("TO_START", "RETURN_START", "RETURN_REST"):
            cmd, arrived = self._pd(now, q, dq)
            if arrived and self.phase == "TO_START":
                self.phase, self.t_phase = "HANDOVER", now
                self.handoff = self._hold(self.start_q, q)
                self.buffer.reset(tcp_pos, tcp_rot)
                self.tracker.reset(self.start_q)
                self.gate.reset(now)
            elif arrived and self.phase == "RETURN_START":
                self._move(now, "RETURN_REST", self.start_q, self.rest_q)
            elif arrived:
                self.phase, self.t_phase = "DONE", now
            if self.phase not in TRACKING:
                return cmd
        if self.phase == "DONE":
            return self._hold(self.rest_q, q)

        # The buffer runs from HANDOVER until the tracker is faded out.
        arrivals = self.episode.arrivals(self.buffer) if self.phase == "GR00T" else []
        self.buffer.step(self.extra + arrivals)
        self.extra = []
        pos, rot = self.buffer.sample()
        z = self.buffer.zero
        self.target_now = (pos[z], rot[z])
        pos_err = np.linalg.norm(tcp_pos - pos[z])
        rot_err = (rot[z].inv() * tcp_rot).magnitude()
        try:
            cmd = self.tracker.command(q, dq, tcp_pos, tcp_rot, self.buffer)
        except Exception as error:  # noqa: BLE001 - the tracker is unusable: PD home
            self.stop_reason = self.stop_reason or f"tracker: {error!r}"
            self.gripper_width = OPEN_WIDTH
            self._move(now, "RETURN_START", q, self.start_q)
            return self._pd(now, q, dq)[0]

        u = (now - self.t_phase) / self.cfg["handoff_seconds"]
        if self.phase == "HANDOVER":
            self.gate.update(now, pos_err, rot_err, dq, fresh)
            cmd = self.handoff.blend(cmd, min_jerk(u))
            if u >= 1.0:
                self.phase = "HOLD"
        elif self.phase == "HOLD" and self.gate.update(now, pos_err, rot_err, dq, fresh):
            self._align(now, tcp_pos, tcp_rot)
        elif self.phase == "ALIGN" and now > self.t_phase + self.cfg["align_seconds"]:
            if self.gate.update(now, pos_err, rot_err, dq, fresh):
                self.phase, self.t_phase = "GR00T", now
                self.episode.start(now, self.buffer.ticks, tcp_pos, tcp_rot)
        elif self.phase == "GR00T":
            self.episode.update(now, self.buffer, tcp_pos, tcp_rot, self.measured_width)
            self.gripper_width = self.episode.width
            if self.episode.done(now):
                self.stop("episode done")
        elif self.phase == "HANDBACK":
            cmd = cmd.blend(self.handback, min_jerk(u))
            if u >= 1.0:
                self._move(now, "RETURN_START", self.handback.q, self.start_q)
        return cmd

    def _align(self, now, tcp_pos, tcp_rot):
        self.phase, self.t_phase = "ALIGN", now
        count = round(self.cfg["align_seconds"] / self.buffer.dt) + 1
        u = min_jerk(np.linspace(0, 1, count))
        path_p = tcp_pos + u[:, None] * (self.align_pos - tcp_pos)
        delta = (tcp_rot.inv() * self.align_rot).as_rotvec()
        path_r = tcp_rot * Rotation.from_rotvec(u[:, None] * delta)
        self.extra = [Packet.from_world(self.buffer.ticks, tcp_pos, tcp_rot, path_p, path_r)]
        self.gate.reset(now + self.cfg["align_seconds"])

    def _begin_return(self, now, q, tcp_pos, tcp_rot):
        self.gripper_width = OPEN_WIDTH
        if self.phase == "TO_START":
            self._move(now, "RETURN_REST", q, self.rest_q)
        elif self.phase in TRACKING:
            # Tracker holds the TCP here while PD takes over at the measured pose.
            self.phase, self.t_phase = "HANDBACK", now
            self.extra = [Packet.hold(self.buffer.ticks, tcp_pos, tcp_rot, self.buffer.count)]
            self.handback = self._hold(q, q)
