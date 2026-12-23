"""Observations and GR00T chunks for one episode.

Sources: ReplaySource (smoke: a recorded episode's images and state) or
LiveSource (iPhone cameras + robot TCP). Predictors: Gr00tWorker (the server)
or FakeGr00t (the replay's recorded future). Episode turns their replies into
packets on the WBC clock.
"""

import math
import queue
import threading
import time

import numpy as np

from direct342 import predict
from packets import UMI_IN_ROBOT, chunk_to_packet, pose9_to_matrix, robot_state

OPEN_WIDTH, CLOSED_WIDTH = 0.095, 0.0


class ReplaySource:
    """A recorded iPhUMI episode (export_replay_episode.py) on its own clock."""

    def __init__(self, path, speed):
        with np.load(path) as data:
            self.replay = {k: data[k] for k in data.files}
        self.name = str(self.replay["episode_name"])
        self.last_frame = len(self.replay["state"]) - 1
        self.fps = float(self.replay["fps"]) * speed  # frames per wall second
        self.duration = self.last_frame / self.fps

    def frame(self, t):
        return None if t > self.duration else min(round(t * self.fps), self.last_frame)

    def observe(self, frame, tcp_pos, tcp_rot, width):
        r = self.replay
        state = r["state"][frame]
        return (r["wrist_rgb"][frame], r["ultrawide_rgb"][frame], state, r["task"]), state[:9]

    def future(self, frame, horizon):
        index = np.minimum(frame + np.arange(horizon), len(self.replay["action"]) - 1)
        return self.replay["action"][index, :9], self.replay["action"][index, 9]

    def recorded_path(self, tcp_pos, tcp_rot):
        """Recorded TCP positions, anchored at the TCP where GR00T starts."""
        start = pose9_to_matrix(self.replay["state"][0, :9])[0]
        rel = np.linalg.inv(start) @ pose9_to_matrix(self.replay["state"][:, :9])
        return tcp_pos + tcp_rot.apply(rel[:, :3, 3] @ UMI_IN_ROBOT.T)


class LiveSource:
    """iPhone cameras over USB; state is the robot TCP relative to the start."""

    def __init__(self, task, duration):
        from iphone_usb import latest

        self.latest, self.task, self.duration = latest, task, duration
        self.name, self.origin = "live", None

    def start(self, tcp_pos, tcp_rot):
        self.origin = (np.array(tcp_pos), tcp_rot)

    def frame(self, t):
        return None if t > self.duration else 0

    def observe(self, frame, tcp_pos, tcp_rot, width):
        state9 = robot_state(tcp_pos, tcp_rot, *self.origin)
        main, wide, _ = self.latest()
        return (main, wide, np.r_[state9, width], self.task), state9

    def recorded_path(self, tcp_pos, tcp_rot):
        return None


class Gr00tWorker(threading.Thread):
    """Server requests off the control thread; only the newest capture is run."""

    def __init__(self, cfg):
        super().__init__(daemon=True)
        from gr00t_client import Gr00tClient

        self.client = Gr00tClient(cfg["host"], cfg["port"], cfg["timeout_ms"])
        self.client.ping()
        self.requests, self.results = queue.Queue(), queue.Queue()
        self.start()

    def request(self, stamp, obs, frame):
        self.requests.put((stamp, obs))

    def run(self):
        while True:
            stamp, obs = self.requests.get()
            while not self.requests.empty():
                self.results.put((stamp, None, None, "superseded", None))
                stamp, obs = self.requests.get_nowait()
            start = time.perf_counter()
            try:
                chunk, widths = predict(self.client, *obs)
                result = (chunk, widths, None)
            except Exception as error:  # noqa: BLE001 - reported per packet
                result = (None, None, repr(error))
            self.results.put((stamp, *result, time.perf_counter() - start))

    def poll(self, ticks):
        out = []
        while not self.results.empty():
            out.append(self.results.get_nowait())
        return out


class FakeGr00t:
    """A perfect predictor: the replay's recorded future after a fixed latency."""

    def __init__(self, source, latency, dt, horizon):
        self.source, self.latency, self.horizon = source, latency, horizon
        self.delay = math.ceil(latency / dt - 1e-6)
        self.waiting = []

    def request(self, stamp, obs, frame):
        self.waiting.append((stamp, frame))

    def poll(self, ticks):
        # Polled after the tick's capture; arrival is the next tick.
        ready = [w for w in self.waiting if ticks + 1 >= w[0] + self.delay]
        self.waiting = [w for w in self.waiting if w not in ready]
        return [(s, *self.source.future(f, self.horizon), None, self.latency)
                for s, f in ready]


class Episode:
    """Capture every update_period, admit replies as packets, plan the gripper."""

    def __init__(self, cfg, source, predictor, dt, speed):
        self.source, self.predictor, self.dt = source, predictor, dt
        self.step = cfg["action_step"] / speed  # wall seconds per chunk step
        self.period = math.ceil(cfg["update_period"] / dt - 1e-6)
        self.max_age = round(cfg["max_packet_age"] / dt)
        self.continuous = cfg.get("continuous_gripper", False)
        self.threshold = 0.0 if self.continuous else cfg["gripper_threshold"]
        self.tail = cfg["tail"]
        self.pending, self.packets = [], []  # [arrival or None, state9, info]
        self.gripper_plan = self.next_gripper_plan = None
        self.width = float(cfg.get("initial_gripper_width", OPEN_WIDTH))
        if not self.threshold < self.width <= OPEN_WIDTH:
            raise ValueError("initial_gripper_width must exceed gripper_threshold and be <= 0.095 m")

    def start(self, now, ticks, tcp_pos, tcp_rot):
        self.t0, self.next_capture = now, ticks
        if hasattr(self.source, "start"):
            self.source.start(tcp_pos, tcp_rot)
        self.recorded = self.source.recorded_path(tcp_pos, tcp_rot)

    def done(self, now):
        return now - self.t0 > self.source.duration + self.tail

    def arrivals(self, buffer):
        """At most the newest admissible packet per tick; the rest are only logged."""
        ready = [p for p in self.pending if p[0] is not None and p[0] <= buffer.ticks + 1]
        newest = max((p[2]["stamp"] for p in ready if p[2].get("chunk") is not None),
                     default=None)
        out = []
        for item in sorted(ready, key=lambda p: p[2]["stamp"]):
            self.pending.remove(item)
            _, state9, info = item
            entry = {"stamp": info["stamp"], "arrival": buffer.ticks + 1,
                     "frame": info["frame"], "rtt": info.get("rtt"),
                     "error": info.get("error"), "status": "applied"}
            if entry["error"] == "superseded":
                entry["status"], entry["error"] = "superseded", None
            elif info.get("chunk") is None:
                entry["status"] = "error"
            elif info["stamp"] != newest or info["stamp"] <= buffer.active.stamp:
                entry["status"] = "superseded"
            elif buffer.ticks + 1 - info["stamp"] > self.max_age:
                entry["status"] = "expired"
            if entry["status"] == "applied":
                out.append(chunk_to_packet(
                    state9, info["chunk"], info["stamp"], info["tcp_pos"], info["tcp_rot"],
                    buffer.dt, horizon=(buffer.count - 1) * buffer.dt, step=self.step))
                widths = np.asarray(info["widths"])
                if self.continuous:
                    widths = np.r_[info["initial_width"], widths]
                self.next_gripper_plan = (info.get("width_stamp", info["stamp"]), widths)
            self.packets.append(entry)
        return out

    def update(self, now, buffer, tcp_pos, tcp_rot, width):
        """After buffer.step: capture when due, collect replies, update the gripper."""
        frame = self.source.frame(now - self.t0)
        if buffer.ticks >= self.next_capture and frame is not None:
            obs, state9 = self.source.observe(frame, tcp_pos, tcp_rot, width)
            info = {"stamp": buffer.ticks, "frame": int(frame),
                    "tcp_pos": np.array(tcp_pos), "tcp_rot": tcp_rot}
            if self.continuous:
                info["initial_width"] = float(obs[2][9])
                if isinstance(self.source, ReplaySource):
                    # At half speed a capture can fall between two recorded frames.
                    offset = frame / self.source.fps - (now - self.t0)
                    info["width_stamp"] = buffer.ticks + offset / self.dt
            self.pending.append([None, state9, info])
            self.predictor.request(buffer.ticks, obs, frame)
            self.next_capture = buffer.ticks + self.period
        for stamp, chunk, widths, error, rtt in self.predictor.poll(buffer.ticks):
            for item in self.pending:
                if item[2]["stamp"] == stamp and item[0] is None:
                    item[2].update(chunk=chunk, widths=widths, error=error, rtt=rtt)
                    item[0] = buffer.ticks + 1
        # A rounded replay frame can still be in the future when its packet arrives.
        if self.next_gripper_plan is not None and buffer.ticks >= self.next_gripper_plan[0]:
            self.gripper_plan, self.next_gripper_plan = self.next_gripper_plan, None
        if self.gripper_plan is not None:
            # Width k is due (k + 1) steps after capture, like pose knot k + 1.
            stamp, widths = self.gripper_plan
            age = (buffer.ticks - stamp) * self.dt
            if self.continuous:
                # Knot zero is the observed gap at capture, followed by the 10 Hz predictions.
                target = np.interp(age / self.step, np.arange(len(widths)), widths)
                self.width = float(np.clip(target, CLOSED_WIDTH, OPEN_WIDTH))
            else:
                index = min(int(min(age, (buffer.count - 1) * self.dt) / self.step + 1e-9) - 1,
                            len(widths) - 1)
                if index >= 0:
                    self.width = CLOSED_WIDTH if widths[index] < self.threshold else OPEN_WIDTH

    def outstanding(self):
        return sum(1 for p in self.pending if p[0] is None)
