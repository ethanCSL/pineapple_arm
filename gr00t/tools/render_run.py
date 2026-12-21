"""Render a client.py log.npz offscreen on the i17 scene (5090 scratch tool).

Arm and fingers from the logged state; red = target (offset 0), green = TCP path.
"""

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

XML = Path.home() / "mjlab/src/mjlab/asset_zoo/robots/pineapple_v3/xmls/sim2sim/scene_fixed_arm_i17.xml"
JOINTS = ["arm_joint", "arm_base_joint", "upper_arm_joint", "fore_arm_joint", "5dof_joint",
          "gripper_case_joint"]
GAP_PER_RAD, SIM_OPEN_GAP = 0.095 / 5.3416, 0.0925


def add_sphere(scene, pos, size, rgba):
    if scene.ngeom < scene.maxgeom:
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            [size, 0, 0], pos, np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scene.ngeom += 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--fps", type=int, default=25)
    a = p.parse_args()
    log = np.load(a.log)
    phases = [str(s) for s in log["phases"]]
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    qadr = [model.joint(j).qposadr[0] for j in JOINTS]
    fingers = [model.joint(f"gripper_{s}_joint").qposadr[0] for s in ("left", "right")]
    w, h = 960, 720
    model.vis.global_.offwidth, model.vis.global_.offheight = w, h
    renderer = mujoco.Renderer(model, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.3, 0.0, 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.4, 140.0, -22.0
    t = log["t"]
    writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    trail = []
    for ft in np.arange(t[0], t[-1], 1.0 / a.fps):
        i = min(int(np.searchsorted(t, ft)), len(t) - 1)
        data.qpos[qadr] = log["q"][i]
        width = log["grip_q"][i] * GAP_PER_RAD
        data.qpos[fingers] = np.clip((SIM_OPEN_GAP - width) / 2, 0.0, 0.044)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, cam)
        phase = phases[int(log["phase"][i])]
        if phase == "GR00T":
            trail.append(log["tcp"][i, :3].copy())
        for pt in trail[::3]:
            add_sphere(renderer.scene, pt, 0.004, [0.1, 0.8, 0.2, 0.6])
        if np.isfinite(log["target"][i, 0]):
            add_sphere(renderer.scene, log["target"][i, :3], 0.012, [0.9, 0.1, 0.1, 0.8])
        img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        txt = f"{a.label}  t={ft:5.2f}s  {phase}"
        err = np.linalg.norm(log["tcp"][i, :3] - log["target"][i, :3]) * 1000
        if np.isfinite(err):
            txt += f"  err {err:4.1f} mm"
        cv2.putText(img, txt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        cv2.putText(img, f"gripper {width * 1000:4.1f} mm (goal {log['grip_goal'][i] * 1000:.0f})",
                    (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.putText(img, "red: target   green: TCP path (GR00T)", (12, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        writer.write(img)
    writer.release()
    renderer.close()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
