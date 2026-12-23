# Pineapple ARM

Run commands from the repository root with the project environment active.
Use pineapple_deploy on the 5090 and rl on the Pi. The Pi also needs
`PYTHONPATH=gr00t/.deps` for the local message transport packages.

- `gr00t/` contains the shared client, trackers, camera service, configs,
  offline tests and rendering tools. The entry point is `python gr00t/client.py`.
  Use configs/sim.yaml for the 5090 simulator and configs/real.yaml for the Pi
  inside gr00t/. Smoke replaces the image source and can still send DDS commands.
- `arm/` contains the six-axis gains, IK, feedforward and MIT gripper.
  `arm/model/` contains the iPhone 17 kinematics, D2 gravity and torque scale.
- `arm_tests/` contains standalone calibration, drag and gripper tools.
  Run these as modules (`python -m arm_tests.NAME`) from the root.
  check_yaml.cpp expects the sibling hardware interface and arm_tests as cwd.
- `arm_tests/data/` contains calibration inputs. Keep the raw measurements for refitting.
- `output/` contains local results, ignored by Git. Preserve incidents/.
  GR00T defaults to output/gr00t/runs/<timestamp>/.

## Simulation gripper

Use `--dds-domain 31 --init-pose rest --gripper mit` with dds_sim_robot.py.
The sim client defaults to 0.5x and interpolates predicted gaps on the control clock. SimGripper
uses simulation-only gains on loopback. Both configs use continuous gap control
with the original MIT rate (0.3 rad/s). The real config keeps domain 1 and hardware gains.

## Offline checks

```sh
python gr00t/client.py --help
python -m pytest -q gr00t/tests
python -m arm_tests.arm_drag --selftest
python -m arm_tests.verify_gravity --sysid-selftest
python -m arm_tests.test_fixed
python -m arm_tests.test_grip
```

The sim model tests require the external mjlab scene on the 5090.
For a read-only refit, use the two complete captures below. Adding --write
would change arm/model/robot_iphumi17_calibrated.urdf and tau_cmd_scale.json.
The runtime gravity model is arm/model/arm_gravity.urdf.

```sh
python -m arm_tests.verify_gravity --fit arm_tests/data/sysid_nophone_20261218_113308.npz arm_tests/data/sysid_phone_20261218_114439.npz --fix-scales
```

The deployment ONNX, replay NPZ and Python environments are machine-local.
Do not run simultaneous hardware command publishers. The standalone gripper
tools require mechanical arm support because they command zero arm output.
