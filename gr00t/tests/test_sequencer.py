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


def make(duration=2.0):
    kin = ArmKinematics(CFG["kinematics"]["base_from_urdf"])
    buffer = PacketBuffer(DT, CFG["packet"]["target_obs_times"])
    cfg = dict(CFG["sequence"], move_seconds=1.0)
    return Sequencer(cfg, kin, IkTracker(CFG["ik"], kin), buffer, FakeEpisode(duration),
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
