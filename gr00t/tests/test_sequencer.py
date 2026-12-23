"""Sequencer phase order on a kinematic arm: q moves toward q_des each tick."""

import os
import sys

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kinematics import ArmKinematics  # noqa: E402
from packets import PacketBuffer  # noqa: E402
from sequencer import Sequencer  # noqa: E402
from sources import CLOSED_WIDTH, OPEN_WIDTH  # noqa: E402
from trackers import IkTracker  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(HERE), "configs", "sim.yaml")))
DT = CFG["control_dt"]


class FakeEpisode:
    """No packets; closes the gripper halfway, done after `duration`."""

    def __init__(self, duration):
        self.duration, self.width = duration, OPEN_WIDTH

    def start(self, now, ticks, tcp_pos, tcp_rot):
        self.t0 = now

    def arrivals(self, buffer):
        return []

    def update(self, now, buffer, tcp_pos, tcp_rot, width):
        self.width = CLOSED_WIDTH if now - self.t0 > self.duration / 2 else OPEN_WIDTH

    def done(self, now):
        return now - self.t0 > self.duration


def run(seq, q, stop_at=None, limit=60.0):
    phases, now, widths = [], 0.0, []
    while now < limit:
        if stop_at and seq.phase == stop_at[0] and now - seq.t_phase > stop_at[1]:
            seq.stop("test")
            stop_at = None
        cmd = seq.tick(now, q, np.zeros(6), True)
        q = q + 0.3 * (cmd.q - q)
        if not phases or phases[-1] != seq.phase:
            phases.append(seq.phase)
        widths.append(seq.gripper_width)
        if seq.phase == "DONE":
            break
        now += DT
    return phases, q, widths


def make(duration=2.0, episode=None):
    kin = ArmKinematics(CFG["kinematics"]["base_from_urdf"])
    buffer = PacketBuffer(DT, CFG["packet"]["target_obs_times"])
    cfg = dict(CFG["sequence"], move_seconds=1.0)
    return Sequencer(cfg, kin, IkTracker(CFG["ik"], kin), buffer, episode or FakeEpisode(duration),
                     np.ones(6), np.ones(6))


def test_full_episode_rest_to_rest():
    seq = make()
    phases, q, widths = run(seq, np.zeros(6))
    assert phases == ["TO_START", "HANDOVER", "HOLD", "ALIGN", "GR00T", "HANDBACK",
                      "RETURN_START", "RETURN_REST", "DONE"]
    assert seq.stop_reason == "episode done"
    assert np.abs(q).max() < 0.05
    assert CLOSED_WIDTH in widths and widths[-1] == OPEN_WIDTH


def test_stop_during_gr00t_returns_through_start():
    seq = make(duration=30.0)
    phases, q, _ = run(seq, np.zeros(6), stop_at=("GR00T", 0.5))
    assert phases[-5:] == ["GR00T", "HANDBACK", "RETURN_START", "RETURN_REST", "DONE"]
    assert seq.stop_reason == "test"
    assert np.abs(q).max() < 0.05


def test_stop_before_tracker_goes_straight_to_rest():
    seq = make()
    phases, q, _ = run(seq, np.zeros(6), stop_at=("TO_START", 0.3))
    assert phases == ["TO_START", "RETURN_REST", "DONE"]


def test_refuses_to_start_away_from_rest():
    seq = make()
    with pytest.raises(RuntimeError, match="from rest"):
        seq.tick(0.0, np.full(6, 0.5), np.zeros(6), True)


def test_gripper_width_targets():
    from types import SimpleNamespace
    from sources import Episode

    source = SimpleNamespace(frame=lambda t: None)
    predictor = SimpleNamespace(poll=lambda ticks: [])
    for name in ("sim", "real", "legacy"):
        path = os.path.join(os.path.dirname(HERE), "configs", ("real" if name == "legacy" else name) + ".yaml")
        with open(path) as f:
            cfg = yaml.safe_load(f)["gr00t"]
        if name == "legacy":
            cfg = dict(cfg, continuous_gripper=False, gripper_threshold=0.06, initial_gripper_width=OPEN_WIDTH)
        else:
            assert cfg["continuous_gripper"] and cfg["initial_gripper_width"] == pytest.approx(0.087086654)
        episode = Episode(cfg, source, predictor, DT, 1.0)
        initial = cfg.get("initial_gripper_width", OPEN_WIDTH)
        assert make(episode=episode).gripper_width == initial
        episode.t0 = episode.next_capture = 0
        if name != "legacy":
            episode.gripper_plan = (0, [0.088, 0.078, 0.038, 0.10])
            expected = [(1, 0.086), (5, 0.078), (8, 0.054), (10, 0.038), (15, OPEN_WIDTH)]
        else:
            episode.gripper_plan = (0, [0.078, 0.038, 0.089])
            expected = [(1, OPEN_WIDTH), (5, OPEN_WIDTH), (10, CLOSED_WIDTH), (15, OPEN_WIDTH)]
        for ticks, goal in expected:
            buf = SimpleNamespace(ticks=ticks, count=100)
            episode.update(ticks * DT, buf, None, None, None)
            assert episode.width == pytest.approx(goal)


def test_half_speed_width_follows_recorded_time():
    from sources import Episode, FakeGr00t, ReplaySource

    class LinearReplay(ReplaySource):
        fps, duration, last_frame = 5.0, 2.0, 10

        def __init__(self):
            self.replay = {"state": np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.088], (31, 1))}
            self.replay["state"][:, 9] -= np.arange(31) * 0.002
            self.replay["action"] = self.replay["state"][1:]
            self.replay.update(wrist_rgb=[None] * 11, ultrawide_rgb=[None] * 11, task="")

    cfg = CFG["gr00t"]
    source = LinearReplay()
    predictor = FakeGr00t(source, cfg["fake_latency"], DT, cfg["action_horizon"])
    episode = Episode(cfg, source, predictor, DT, 0.5)
    seq = make(episode=episode)
    pos, rot = seq.kin.fk(seq.start_q)
    seq.buffer.reset(pos, rot)
    episode.start(0, 0, pos, rot)
    for tick in range(100):
        seq.buffer.step(episode.arrivals(seq.buffer))
        episode.update(tick * DT, seq.buffer, pos, rot, episode.width)
        if tick >= 5:
            assert episode.width == pytest.approx(0.088 - 0.01 * tick * DT)
