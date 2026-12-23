"""Client models vs the i17 sim scene (5090 only: needs mujoco and mjlab)."""

import os
import sys
import time

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

mujoco = pytest.importorskip("mujoco")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.expanduser("~/mjlab/scripts/sim2sim"))
from sim_gripper import SimGripper  # noqa: E402
from dds_sim_robot import MitGripper  # noqa: E402
from arm.gripper_mit import GripperMIT, width_m  # noqa: E402
from kinematics import ArmKinematics  # noqa: E402
from unitree_sdk2py.idl.default import (  # noqa: E402
    unitree_go_msg_dds__LowCmd_,
    unitree_go_msg_dds__LowState_,
)

XML = os.path.expanduser(
    "~/mjlab/src/mjlab/asset_zoo/robots/pineapple_v3/xmls/sim2sim/scene_fixed_arm_i17.xml")
CFG = yaml.safe_load(open(os.path.join(os.path.dirname(HERE), "configs", "sim.yaml")))
JOINTS = CFG["joint_names"]


def test_tcp_matches_mjcf_ee_site():
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    kin = ArmKinematics(CFG["kinematics"]["base_from_urdf"])
    qadr = [model.joint(j).qposadr[0] for j in JOINTS]
    lo, hi = model.jnt_range[[model.joint(j).id for j in JOINTS]].T
    rng = np.random.default_rng(0)
    for q in [np.array(CFG["sequence"]["start_q"])] + list(rng.uniform(0.8 * lo, 0.8 * hi, (20, 6))):
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        pos, rot = kin.fk(q)
        site = model.site("ee_site").id
        np.testing.assert_allclose(pos, data.site_xpos[site], atol=1e-5)
        assert (rot.inv() * Rotation.from_matrix(data.site_xmat[site].reshape(3, 3))).magnitude() < 1e-6


def test_ik_reaches_gr00t_start_pose():
    kin = ArmKinematics(CFG["kinematics"]["base_from_urdf"])
    pose = CFG["sequence"]["gr00t_start_pose"]
    rot = Rotation.from_quat(pose["quat_wxyz"], scalar_first=True)
    q, ok = kin.ik(np.array(CFG["sequence"]["start_q"]), pose["pos"], rot)
    assert ok
    pos, got = kin.fk(q)
    np.testing.assert_allclose(pos, pose["pos"], atol=1e-4)
    assert (got.inv() * rot).magnitude() < 1e-3


def grip_scene(cube):
    spec = mujoco.MjSpec.from_file(XML)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    mid = 0.5 * (data.geom("gripper_left_collision").xpos + data.geom("gripper_right_collision").xpos)
    if cube:
        body = spec.worldbody.add_body(name="cube", pos=mid, gravcomp=1)
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[cube / 2] * 3, mass=0.05,
                      friction=[1.5, 0.01, 0.001], condim=4)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[-7:-4], data.qpos[-4:] = mid, [1, 0, 0, 0]
    model.opt.timestep = 0.005
    return model, data


def squeeze(cube, seconds=12.0, factory=GripperMIT, targets=None):
    """GripperMIT closing on the emulated DM4310; returns (widths, contact, fault)."""
    model, data = grip_scene(cube)
    arm = [model.actuator(j.replace("_joint", "")).id for j in JOINTS]
    arm_q = [model.joint(j).qposadr[0] for j in JOINTS]
    act = np.array([model.actuator(a).id for a in ("gripper_left", "gripper_right")])
    jnt = model.actuator_trnid[act, 0]
    mit = MitGripper(model, act, model.jnt_qposadr[jnt], model.jnt_dofadr[jnt])
    clock = [0.0]
    grip = factory(clock=lambda: clock[0])
    cmd, state = unitree_go_msg_dds__LowCmd_(), unitree_go_msg_dds__LowState_()
    home = data.qpos[arm_q].copy()
    widths = []
    for k in range(int(seconds / 0.02)):
        q, dq = mit.state(data)
        s = state.motor_state[6]
        s.q, s.dq, s.tau_est, s.mode = float(q), float(dq), mit.tau, 1
        grip.set_target(targets[k] if targets is not None else (0.095 if k * 0.02 < 1.0 else 0.0))
        grip.fill(cmd, (state, clock[0]))
        c = cmd.motor_cmd[6]
        for _ in range(4):
            # Arm held at home by stiff PD so only the fingers move.
            data.ctrl[arm] = 200 * (home - data.qpos[arm_q]) - 5 * data.qvel[[model.joint(j).dofadr[0] for j in JOINTS]]
            mit.apply(data, c.mode, c.q, c.dq, c.kp, c.kd, c.tau)
            mujoco.mj_step(model, data)
        clock[0] += 0.02
        widths.append(width_m(min(max(q, 0.0), 5.3416)))
        if grip.fault:
            break
    return np.array(widths), grip.contact, grip.fault


def test_gripper_stops_on_a_50mm_cube():
    widths, contact, fault = squeeze(0.05)
    assert fault is None
    assert contact is not None
    assert 0.045 < widths[-1] < 0.052  # fingers resting on the cube faces


def test_gripper_closes_empty_without_fault():
    widths, contact, fault = squeeze(None, seconds=25.0)
    assert fault is None
    assert widths[-1] < 0.01  # sim fingers bottom out at a 4.6 mm gap


def test_sim_speed_isolation():
    sim = SimGripper(CFG["dds"], clock=time.monotonic)
    assert sim.speed == GripperMIT().speed == 0.3
    with pytest.raises(ValueError):
        GripperMIT(speed=2.0)
    for domain, interface in [(1, "lo"), (31, "eth0")]:
        with pytest.raises(ValueError):
            SimGripper({"domain": domain, "net_interface": interface}, clock=time.monotonic)


@pytest.mark.parametrize("cube", [None, 0.05])
def test_sim_close_release(cube):
    from functools import partial

    times = np.arange(1500) * 0.02
    targets = np.interp(times, [0, 2, 14, 16, 28], [0.087, 0.087, 0.026, 0.026, 0.087])
    widths, contact, fault = squeeze(cube, 30, partial(SimGripper, CFG["dds"]), targets)
    assert fault is None
    assert widths[750] == pytest.approx(0.049 if cube else 0.026, abs=0.003)
    assert widths[-1] == pytest.approx(0.087, abs=0.002)
