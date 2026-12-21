"""Low-level TCP trackers: the RL WBC policy or IK + PD (the pineapple_arm stack).

Both turn the packet buffer's targets into an ArmCmd each control tick.
"""

import os
import sys

import numpy as np
import onnxruntime as ort

from robot_io import ArmCmd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arm import arm_defaults  # noqa: E402


class RlTracker:
    """mjlab ONNX WBC; observation terms come from the export's metadata."""

    def __init__(self, cfg, joint_names):
        self.session = ort.InferenceSession(cfg["policy_path"],
                                            providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta["joint_names"].split(",") != list(joint_names):
            raise ValueError(f"policy joints {meta['joint_names']} != {joint_names}")
        history = meta.get("observation_terms_history_length", "")
        if any(int(float(h)) > 1 for h in history.split(",") if h):
            raise ValueError("observation history is not supported")
        self.names = meta["observation_names"].split(",")
        self.scales = [float(s) for s in meta["observation_terms_scale"].split(",")]
        self.default_q = np.array([float(v) for v in meta["default_joint_pos"].split(",")])
        self.input = self.session.get_inputs()[0].name
        self.action_scale = float(cfg["action_scale"])
        self.kp, self.kd = np.asarray(cfg["kps"], float), np.asarray(cfg["kds"], float)
        self.traj_scales = (cfg["position_scale"], cfg["orientation_scale"])
        self.action = np.zeros(len(joint_names), dtype=np.float32)
        # The first run is ~20 ms slower; pay it here, not in the control loop,
        # where it trips GripperMIT's 30 ms loop check.
        dim = self.session.get_inputs()[0].shape[-1]
        self.session.run(None, {self.input: np.zeros((1, dim), np.float32)})

    def reset(self, q):
        self.action[:] = 0.0

    def command(self, q, dq, tcp_pos, tcp_rot, buffer):
        pos, rot = buffer.sample()
        inverse = tcp_rot.inv()
        xyz = inverse.apply(pos - tcp_pos).ravel()
        rot6d = (inverse * rot).as_matrix()[:, :2].reshape(-1)
        raw = {
            "joint_pos": q - self.default_q,
            "joint_vel": dq,
            "actions": self.action,
            "ee_trajectory_commands": np.concatenate(
                (xyz * self.traj_scales[0], rot6d * self.traj_scales[1])),
        }
        obs = np.concatenate([raw[n] * s for n, s in zip(self.names, self.scales, strict=True)])
        (action,) = self.session.run(None, {self.input: obs.astype(np.float32)[None]})
        self.action = np.asarray(action, dtype=np.float32)[0]
        if not np.isfinite(self.action).all():
            raise FloatingPointError("nonfinite WBC action")
        target = self.default_q + self.action * self.action_scale
        return ArmCmd(target, self.kp, self.kd, np.zeros_like(target))


class IkTracker:
    """IK on the current target (offset 0), joint-rate limited, PD + gravity."""

    def __init__(self, cfg, kin):
        self.kin = kin
        self.max_step = float(cfg["max_joint_speed"])  # rad/s, scaled by dt per tick
        self.max_failures = int(cfg["max_ik_failures"])
        self.kp, self.kd = np.array(arm_defaults.KP), np.array(arm_defaults.KD)

    def reset(self, q):
        self.q_des, self.failures = np.array(q, float), 0

    def command(self, q, dq, tcp_pos, tcp_rot, buffer):
        pos, rot = buffer.sample()
        solution, ok = self.kin.ik(self.q_des, pos[buffer.zero], rot[buffer.zero])
        if ok:
            self.failures = 0
            step = self.max_step * buffer.dt
            self.q_des = self.q_des + np.clip(solution - self.q_des, -step, step)
        else:
            # Hold the last converged solution; a run of failures stops the episode.
            self.failures += 1
            if self.failures > self.max_failures:
                raise RuntimeError(f"IK failed {self.failures} ticks in a row")
        return ArmCmd(self.q_des.copy(), self.kp, self.kd, self.kin.gravity(q))
