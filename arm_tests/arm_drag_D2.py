import sys
import time
from pathlib import Path
import numpy as np
from arm import arm_ff
from arm_tests import arm_drag

class LatestDrag(arm_drag.DragController):
    def _reader(self):
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from cyclonedds.qos import Qos, Policy
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
        self.dp = DomainParticipant(1)
        self.topic = Topic(self.dp, "rt/lowstate", LowState_)
        self.reader = DataReader(self.dp, self.topic, qos=Qos(Policy.History.KeepLast(1)))
        self.src = 0
        self.trace = np.empty((60000, 46))
        self.count = 0
        self.clock_error = False

    def _init_dds(self):
        self._reader()
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.crc = CRC()
        self.low_cmd.head[0] = 0xFE
        self.low_cmd.head[1] = 0xEF
        self.low_cmd.level_flag = 0xFF
        self.low_cmd.gpio = 0
        for i in range(arm_drag.NUM_MOTORS):
            self.low_cmd.motor_cmd[i].mode = 0x01
            self.low_cmd.motor_cmd[i].q = 0.0
            self.low_cmd.motor_cmd[i].kp = 0.0
            self.low_cmd.motor_cmd[i].dq = 0.0
            self.low_cmd.motor_cmd[i].kd = 0.0
            self.low_cmd.motor_cmd[i].tau = 0.0
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()


    def snapshot(self):
        try:
            samples = self.reader.take(1)
            if samples:
                msg = samples[0]
                stamp = int(msg.sample_info.source_timestamp)
                if stamp <= 0 or stamp > time.time_ns():
                    raise ValueError("invalid source timestamp")
                self._on_low_state(msg)
                self.src = stamp
        except Exception as exc:
            self.clock_error = True
            raise RuntimeError("DDS state unavailable") from exc
        q, v, tau, _, valid = super().snapshot()
        age = (time.time_ns() - self.src) / 1e9
        return q, v, tau, time.perf_counter() - age, valid and 0 <= age < self.state_timeout

    def wait_for_state(self, timeout=5.0):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            if self.snapshot()[3] > time.perf_counter() - 0.01 and self.src:
                return
            time.sleep(self.dt)
        self.clock_error = True
        raise TimeoutError("No fresh DDS state")

    def _check_age(self):
        age = (time.time_ns() - self.src) / 1e9
        if not 0 <= age < self.state_timeout:
            self.clock_error = True
            raise RuntimeError(f"DDS source age {age*1000:.1f} ms")
        return age

    def _watchdog(self, *args):
        self._check_age()
        super()._watchdog(*args)

    def _write(self, q_des, kp, kd, tau_ff):
        age = self._check_age()
        start = time.perf_counter()
        super()._write(q_des, kp, kd, tau_ff)
        row = self.trace[self.count % len(self.trace)]
        row[:4] = start, self.src / 1e9, age, arm_drag.STATE_CODE[self.state]
        row[4:] = np.concatenate((self.qpos, self.qvel, self.qtau, q_des, kp, kd, tau_ff))
        self.count += 1

    def safe_return(self, *args, **kwargs):
        if self.clock_error:
            print("[drag D2] stale state: no automatic motion")
            return
        super().safe_return(*args, **kwargs)

    def run(self):
        try:
            super().run()
        finally:
            if self.count:
                data = self.trace[:self.count] if self.count <= len(self.trace) else np.roll(
                    self.trace, -(self.count % len(self.trace)), axis=0)
                folder = Path(arm_drag.OUTPUT_DIR)
                folder.mkdir(exist_ok=True)
                path = folder / f"drag_D2_{time.time_ns()}.npz"
                np.savez(path, t=data[:,0], source=data[:,1], age=data[:,2], state=data[:,3],
                         states=arm_drag.STATES, q=data[:,4:10], dq=data[:,10:16],
                         tau_est=data[:,16:22], q_des=data[:,22:28], kp=data[:,28:34],
                         kd=data[:,34:40], tau_ff=data[:,40:46], args=sys.argv)
                print("[drag D2] saved", path, "age ms p50/p99/max",
                      np.percentile(data[:,2]*1000, [50,99,100]).round(2))

def check():
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(1, "lo")
    ctl = LatestDrag.__new__(LatestDrag)
    ctl._init_state(np.ones(6), np.ones(6))
    ctl._reader()
    ctl.wait_for_state()
    ages = []
    for i in range(600):
        start = time.perf_counter()
        q, v, tau, arrival, valid = ctl.snapshot()
        arm_ff.gravity_torque(q)
        ages.append(ctl._check_age()*1000)
        time.sleep(max(0, ctl.dt - (time.perf_counter()-start)))
    print("read-only age ms p50/p99/max", np.percentile(ages,[50,99,100]))
    ctl.src -= 400000000
    try:
        ctl._check_age()
    except RuntimeError:
        print("400 ms rejected")
        return
    raise AssertionError("stale guard")

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[1] / "arm" / "model" / "arm_gravity.urdf"
    arm_ff.GRAV_URDF = str(model)
    arm_ff.GRAV_MODEL = arm_ff.pinocchio.buildModelFromUrdf(str(model))
    arm_ff.GRAV_DATA = arm_ff.GRAV_MODEL.createData()
    if arm_ff._GRAV_SCALES is not None or not (arm_ff.TAU_CMD_SCALE == 1).all():
        raise RuntimeError("D2 requires unit torque scales and no mass overlay")
    print("[drag D2] active gravity model:", model.name)
    if sys.argv[1:] == ["--check-age"]:
        sys.exit(check())
    arm_drag.DragController = LatestDrag
    sys.argv.insert(1, "--no-ident")
    sys.exit(arm_drag.main())
