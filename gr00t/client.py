"""GR00T client for the Pineapple fixed arm: one episode, rest to rest.

Drives whatever answers rt/lowstate / rt/lowcmd: dds_sim_robot.py on 5090 or the
real arm. Ctrl+C once: stop and return to rest. Twice: hold where it is and exit.

  python client.py --config configs/sim.yaml --smoke --tracker rl
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arm import arm_defaults  # noqa: E402
from arm.gripper_mit import GripperMIT, width_m  # noqa: E402
from kinematics import ArmKinematics  # noqa: E402
from packets import PacketBuffer  # noqa: E402
from robot_io import RobotIO  # noqa: E402
from sequencer import PHASES, Sequencer  # noqa: E402
from sources import Episode, FakeGr00t, Gr00tWorker, LiveSource, ReplaySource  # noqa: E402
from trackers import IkTracker, RlTracker  # noqa: E402


def say(text):
    """print that survives a closed stdout (tee killed by the same Ctrl+C)."""
    try:
        print(text, flush=True)
    except OSError:
        pass


class EmergencyStop(Exception):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--smoke", nargs="?", const="", metavar="NPZ",
                   help="recorded episode instead of the cameras; default: the config's")
    p.add_argument("--tracker", choices=["rl", "ik"], required=True)
    p.add_argument("--fake-gr00t", action="store_true",
                   help="the replay's recorded future instead of the server (needs --smoke)")
    p.add_argument("--speed", type=float, help="replay speed; overrides the config")
    runs = Path(__file__).resolve().parents[1] / "output" / "gr00t" / "runs"
    p.add_argument("--output", type=Path, default=runs / str(time.time_ns()),
                   help="New run directory (default: output/gr00t/runs/<timestamp>)")
    args = p.parse_args()
    if args.fake_gr00t and args.smoke is None:
        p.error("--fake-gr00t needs --smoke")
    cfg = yaml.safe_load(args.config.read_text())
    if args.output.parts[:1] == ("runs",):
        args.output = runs.joinpath(*args.output.parts[1:])
    say(f"Run output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=False)
    speed = args.speed or cfg["speed"]
    dt = cfg["control_dt"]

    kin = ArmKinematics(cfg["kinematics"]["base_from_urdf"])
    pk = cfg["packet"]
    buffer = PacketBuffer(dt, pk["target_obs_times"], pk["horizon"], pk["blend_time"])
    if args.tracker == "rl":
        tracker = RlTracker(cfg["rl"], cfg["joint_names"])
    else:
        tracker = IkTracker(cfg["ik"], kin)
    g = cfg["gr00t"]
    if args.smoke is not None:
        source = ReplaySource(args.smoke or cfg["smoke"]["replay"], speed)
    else:
        source = LiveSource(cfg["live"]["task"], cfg["live"]["duration"])
    predictor = (FakeGr00t(source, g["fake_latency"], dt, g["action_horizon"])
                 if args.fake_gr00t else Gr00tWorker(g))
    episode = Episode(g, source, predictor, dt, speed)
    seq = Sequencer(cfg["sequence"], kin, tracker, buffer, episode,
                    arm_defaults.KP, arm_defaults.KD)

    d = cfg["dds"]
    gripper = None
    if d["gripper_motor"] is not None:
        if g.get("continuous_gripper", False) and d["domain"] == 31:
            from sim_gripper import SimGripper
            gripper = SimGripper(d, clock=time.monotonic)
        else:
            gripper = GripperMIT(clock=time.monotonic)
    io = RobotIO(d["domain"], d["net_interface"], d["motor_idx"])
    if gripper is not None and d["gripper_motor"] != 6:
        raise ValueError("GripperMIT writes motor slot 6")

    presses = []
    def on_sigint(*_):  # noqa: E306
        presses.append(time.monotonic())
        if len(presses) == 1:
            seq.stop("Ctrl+C")
    signal.signal(signal.SIGINT, on_sigint)
    say("Ctrl+C once: stop and return to rest. Twice: hold where it is and exit.")

    say(f"{args.tracker.upper()} tracker, source {source.name}, "
        f"{'fake GR00T' if args.fake_gr00t else 'GR00T ' + g['host'] + ':' + str(g['port'])},"
        f" speed {speed}x")
    log = {k: [] for k in ("t", "phase", "tcp", "target", "q", "dq", "q_des", "tau", "busy",
                           "grip_q", "grip_tau", "grip_goal", "grip_contact")}
    transitions, error, state, last_count = [], None, None, 0
    t0 = time.monotonic()
    k = 0
    try:
        while True:
            k += 1
            lag = t0 + k * dt - time.monotonic()
            if lag > 0:
                time.sleep(lag)
            if len(presses) > 1:
                raise EmergencyStop("second Ctrl+C")
            tick = time.monotonic()
            now = tick - t0
            state = io.read()
            if state is None:
                if now > cfg["state_timeout"]:
                    raise RuntimeError("no rt/lowstate; is the robot running?")
                continue
            if tick - state.received > cfg["state_stale_s"]:
                raise RuntimeError(f"rt/lowstate {tick - state.received:.3f} s old in {seq.phase}")
            if not (np.isfinite(state.q).all() and np.isfinite(state.dq).all()):
                raise FloatingPointError(f"nonfinite rt/lowstate in {seq.phase}")
            fresh, last_count = state.count != last_count, state.count

            fill, gs = None, None
            if gripper is not None:
                gs = state.msg.motor_state[6]
                try:
                    seq.measured_width = width_m(gs.q)
                except ValueError:
                    pass  # GripperMIT faults on the same check
            phase = seq.phase
            cmd = seq.tick(now, state.q, state.dq, fresh)
            if seq.phase != phase:
                transitions.append((round(now, 3), seq.phase))
                say(f"{now:6.2f}s {seq.phase}" +
                    (f" ({seq.stop_reason})" if seq.phase in ("HANDBACK", "RETURN_REST")
                     and seq.stop_reason else ""))
            if gripper is not None:
                if gripper.fault:
                    seq.stop(f"gripper: {gripper.fault}")
                else:
                    gripper.set_target(seq.gripper_width)
                fill = lambda msg: gripper.fill(msg, (state.msg, state.received))  # noqa: E731
            io.write(cmd, fill)

            tcp_pos, tcp_rot = kin.fk(state.q)
            target = seq.target_now
            log["t"].append(now)
            log["phase"].append(PHASES.index(seq.phase))
            log["tcp"].append(np.r_[tcp_pos, tcp_rot.as_quat(scalar_first=True)])
            log["target"].append(np.full(7, np.nan) if target is None else
                                 np.r_[target[0], target[1].as_quat(scalar_first=True)])
            log["q"].append(state.q)
            log["dq"].append(state.dq)
            log["q_des"].append(cmd.q)
            log["tau"].append(cmd.tau)
            log["grip_q"].append(np.nan if gs is None else gs.q)
            log["grip_tau"].append(np.nan if gs is None else gs.tau_est)
            log["grip_goal"].append(seq.gripper_width)
            log["grip_contact"].append(bool(gripper and gripper.contact))
            log["busy"].append(time.monotonic() - tick)
            if seq.phase == "DONE" and now - seq.t_phase > cfg["sequence"]["final_hold_seconds"]:
                break
    except (Exception, EmergencyStop) as exc:  # noqa: BLE001 - hold, then report
        error = repr(exc)
        say(f"ERROR in {seq.phase}: {error}; holding the measured pose")
        if state is not None:
            hold = seq._hold(state.q, state.q)
            if gripper is not None:
                gripper.stop()
            io.write(hold, gripper and (lambda msg: gripper.fill(msg, None)))
    finally:
        save(args.output, log, episode, source, transitions, seq, error,
             gripper and gripper.fault, speed, args)
    sys.exit(1 if error else 0)


def pct(values):
    values = np.asarray(values, dtype=float)
    return {k: round(float(np.percentile(values, q)), 4)
            for k, q in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}


def save(out, log, episode, source, transitions, seq, error, grip_fault, speed, args):
    arrays = {k: np.asarray(v) for k, v in log.items()}
    packets = episode.packets
    applied = [p for p in packets if p["status"] == "applied"]
    np.savez(out / "log.npz", **arrays, phases=np.array(PHASES))
    summary = {"tracker": args.tracker, "source": source.name, "fake_gr00t": args.fake_gr00t,
               "speed": speed, "phases": transitions, "stop_reason": seq.stop_reason,
               "error": error, "gripper_fault": grip_fault,
               "captures": len(packets) + episode.outstanding(), "packets": len(applied)}
    for status in ("superseded", "expired", "error"):
        summary[f"packets_{status}"] = sum(p["status"] == status for p in packets)
    summary["packet_errors"] = [p["error"] for p in packets if p["error"]][:5]
    if len(arrays["busy"]):
        summary["control_tick_busy_s"] = pct(arrays["busy"])
    if applied:
        summary["capture_to_arrival_s"] = pct([(p["arrival"] - p["stamp"]) * seq.buffer.dt
                                               for p in applied])
        summary["rtt_s"] = pct([p["rtt"] for p in applied])
    gr00t = arrays["phase"] == PHASES.index("GR00T") if len(arrays["t"]) else np.zeros(0, bool)
    if gr00t.any():
        err = arrays["tcp"][gr00t, :3] - arrays["target"][gr00t, :3]
        summary["tracking_pos_err_m"] = pct(np.linalg.norm(err, axis=1))
        recorded = getattr(episode, "recorded", None)
        if recorded is not None:
            frame = np.round((arrays["t"][gr00t] - episode.t0) * source.fps).astype(int)
            seen = frame < len(recorded)
            off = arrays["tcp"][gr00t, :3][seen] - recorded[frame[seen]]
            summary["recorded_path_err_m"] = pct(np.linalg.norm(off, axis=1))
        summary["gripper_closed_s"] = round(float(
            (arrays["grip_goal"][gr00t] < 0.05).sum() * seq.buffer.dt), 2)
        summary["gripper_contact_s"] = round(float(
            arrays["grip_contact"][gr00t].sum() * seq.buffer.dt), 2)
    if len(arrays["t"]):
        summary["final_q_from_rest"] = round(float(np.abs(arrays["q"][-1] - seq.rest_q).max()), 4)
        plot(out, arrays, episode, source)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    say(json.dumps(summary, indent=2))


def plot(out, arrays, episode, source):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = arrays["t"]
    fig, axes = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
    for i, name in enumerate("xyz"):
        axes[i].plot(t, arrays["tcp"][:, i], label="TCP (FK)")
        axes[i].plot(t, arrays["target"][:, i], "--", label="target (offset 0)")
        recorded = getattr(episode, "recorded", None)
        if recorded is not None:
            axes[i].plot(episode.t0 + np.arange(len(recorded)) / source.fps, recorded[:, i],
                         ":", label="recorded")
        axes[i].set_ylabel(f"{name} (m)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[3].plot(t, arrays["grip_q"] * 0.095 / 5.3416 * 1000, label="width (fb)")
    axes[3].plot(t, arrays["grip_goal"] * 1000, "--", label="goal")
    axes[3].set_ylabel("gripper (mm)")
    axes[3].legend(loc="upper right", fontsize=8)
    axes[4].plot(t, arrays["phase"])
    axes[4].set_yticks(range(len(PHASES)), PHASES, fontsize=7)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out / "tcp_xyz.png", dpi=120)


if __name__ == "__main__":
    main()
