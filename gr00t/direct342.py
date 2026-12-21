"""GR00T direct342 client. No robot or DDS dependencies."""

import argparse
from pathlib import Path
import time
import numpy as np
from gr00t_client import Gr00tClient


def observation(wrist, ultrawide, state, task):
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (10,) or not np.isfinite(state).all():
        raise ValueError("Expected finite TCP pose (9) and gripper width (1)")
    video = {}
    for name, rgb in (("wrist_rgb", wrist), ("ultrawide_rgb", ultrawide)):
        if rgb.shape != (256, 342, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"{name}: expected 256x342x3 uint8 RGB")
        video[name] = rgb[None, None]
    return {
        "video": video,
        "state": {
            "tcp_pose": state[None, None, :9],
            "gripper_width": state[None, None, 9:],
        },
        "language": {"annotation.human.task_description": [[str(task)]]},
    }


def predict(client, wrist, ultrawide, state, task):
    action = client.get_action(observation(wrist, ultrawide, state, task))
    pose, width = action["tcp_pose"], action["gripper_width"]
    if pose.shape != (1, 20, 9) or width.shape != (1, 20, 1):
        raise ValueError(f"Invalid shapes: {pose.shape}, {width.shape}")
    if not (np.isfinite(pose).all() and np.isfinite(width).all()):
        raise ValueError("Nonfinite prediction")
    a, b = pose[0, :, 3:6], pose[0, :, 6:]
    scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if (scale < 1e-6).any() or (
        np.linalg.norm(np.cross(a, b), axis=1) < 1e-3 * scale
    ).any():
        raise ValueError("Invalid rotation")
    return pose[0], width[0, :, 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=15557)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument(
        "--replay", type=Path, default=Path(__file__).with_name("ep000.npz")
    )
    args = parser.parse_args()
    with np.load(args.replay, allow_pickle=False) as data:
        wrist, wide, states, task = (
            data[k] for k in ("wrist_rgb", "ultrawide_rgb", "state", "task")
        )
    if not 1 <= args.calls <= len(states) == len(wrist) == len(wide):
        parser.error("Check frame counts and --calls")
    client = Gr00tClient("127.0.0.1", args.port, timeout_ms=10000)
    try:
        client.ping()
        times = []
        for i in [0, *range(args.calls)]:
            start = time.perf_counter()
            poses, widths = predict(client, wrist[i], wide[i], states[i], task)
            times.append(1000 * (time.perf_counter() - start))
        print(
            "TCP",
            poses.shape,
            "width",
            widths.shape,
            "calls",
            args.calls,
            "RTT ms p50/p95",
            np.percentile(times[1:], [50, 95]).round(2),
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
