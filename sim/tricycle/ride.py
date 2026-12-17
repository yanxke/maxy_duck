"""Microduck • pedal-driven tricycle with beak steering."""

import argparse
import math
import queue
import time
from pathlib import Path
import numpy as np
import mujoco as mj
import mujoco.viewer
import motor
import onnxruntime as ort
from cycle_sensors import sensors

HERE = Path(__file__).resolve().parent
DROP = 0.094
RADIUS = 0.056


class Ride:
    def __init__(self):
        self.kind = "tricycle"
        self.policy = None
        path = HERE / "tricycle.xml"
        bam = motor.load_bam_model(motor.BAM_KP_FW, 7.4, None)
        self.m, self.d, self.bam, self.names = motor.load_mujoco_with_bam(
            str(path), bam, 0.005, 0.1, motor.BAM_VIN_MIN
        )
        # Resolve friction at the two small seat contacts without a weld.
        self.m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        self.m.opt.impratio = 50
        self.mouth = self.names.index("mouth")
        self.crank = self.m.joint("crank").qposadr[0]
        self.joints = self.bam.qpos_indexes
        self.limits = self.m.jnt_range[self.bam.joint_indexes]
        self.table = self.kinematics()

    def kinematics(self, shortening=0.0):
        """Solve for level feet at each crank angle, using the actual foot sites."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:3] = [0, 0, RADIUS + DROP - shortening]
        d.qpos[self.joints] = [
            0,
            -0.09,
            -0.1,
            0.8,
            0.9,
            0.349066,
            0.349066,
            0,
            0,
            0,
            0,
            0.09,
            0.1,
            -0.8,
            -0.9,
        ]
        table = []
        for phase in np.arange(64) * (math.tau / 64):
            d.qpos[self.crank] = phase
            for name in ("left", "right"):
                ix = np.array(
                    [
                        m.joint(name + "_" + j).qposadr[0]
                        for j in ("hip_roll", "hip_pitch", "knee", "ankle")
                    ]
                )
                foot = d.site(name + "_foot")
                pin = d.site(name + "_pin")
                jac = np.zeros((6, m.nv))
                for _ in range(16):
                    mj.mj_fwdPosition(m, d)
                    error = np.r_[pin.xpos - foot.xpos, foot.xmat[6]]
                    if np.linalg.norm(error) < 1e-6:
                        break
                    mj.mj_jacSite(m, d, jac[:3], jac[3:], foot.id)
                    delta = np.linalg.solve(jac[[0, 1, 2, 4]][:, ix - 1], error)
                    d.qpos[ix] += np.clip(delta, -0.25, 0.25)
                else:
                    raise ValueError((phase, name, error, d.qpos[ix]))
            table.append(d.qpos[self.joints].copy())
        return np.array(table)

    def pose(self, phase):
        index = (phase % math.tau) * (64 / math.tau)
        i = int(index)
        return self.table[i % 64] + (index - i) * (
            self.table[(i + 1) % 64] - self.table[i % 64]
        )

    def reset(self, seed=0, phase=0):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:3] = (0, 0, RADIUS + DROP)
        d.qpos[self.joints] = self.pose(phase)
        d.qpos[self.crank] = phase
        d.qpos[self.joints[self.mouth]] = 0.193
        d.joint("rear-1").qpos[:] = 1.6 * phase
        self.bam.reset(d.qpos)
        self.bam.last_ts = 0.0
        self.delay = motor.BamCommandDelay(3, 6, seed)
        self.delay.reset(d.qpos[self.joints])
        mj.mj_forward(m, d)

    def step(self, target):
        self.apply_servos(target)

    def upright(self):
        _, x, y, _ = self.d.sensor("orientation").data
        return 1 - 2 * (x * x + y * y)

    def apply_servos(self, target):
        self.delay.command = target
        for _ in range(4):
            self.delay.apply(self.bam)
            self.bam.update()
            # Keep each BAM update at 5 ms. Resolve fast falls
            # in smaller physics steps so thin parts cannot skip over the floor.
            if self.upright() < 0.86:
                dt = self.m.opt.timestep
                try:
                    self.m.opt.timestep = dt / 5
                    mj.mj_step(self.m, self.d, nstep=5)
                finally:
                    self.m.opt.timestep = dt
            else:
                mj.mj_step(self.m, self.d)


def load_policy():
    path = HERE / "policy.onnx"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    return session


class RideCommands:
    """Signed speed and yaw requests, shared by console, viewer and headless runs."""

    def __init__(self, ride, speed, yaw, mouth=0.0):
        self.ride = ride
        self.max_speed = 0.8
        self.max_yaw = 1.2
        self.yaw_step = 0.1
        self.initial_mouth = mouth
        self.initial = speed, yaw
        self.restart()

    def restart(self):
        self.speed, self.yaw = self.initial
        self.mouth = self.initial_mouth
        self.memory = np.zeros(7)
        self.estimates = np.zeros(3)

    def key(self, key):
        if key in ("up", "down"):
            self.speed = round(
                float(
                    np.clip(
                        self.speed + (0.1 if key == "up" else -0.1),
                        -self.max_speed,
                        self.max_speed,
                    )
                ),
                3,
            )
        elif key in ("left", "right", "a", "d"):
            delta = self.yaw_step if key in ("left", "a") else -self.yaw_step
            self.yaw = round(
                float(np.clip(self.yaw + delta, -self.max_yaw, self.max_yaw)), 3
            )
        elif key in ("o", "k", "[", "]"):
            low, high = self.ride.limits[self.ride.mouth]
            if key in ("o", "k"):
                self.mouth = high if key == "o" else low
            else:
                self.mouth = np.clip(
                    self.mouth + math.radians(5 if key == "]" else -5), low, high
                )
        elif key == "c":
            self.yaw = 0.0
        elif key == " ":
            self.speed = self.yaw = 0.0
        else:
            return False
        return True

    def status(self):
        actual = self.ride.d.qpos[self.ride.joints[self.ride.mouth]]
        actual = np.rint(actual * (4096 / math.tau)) * (math.tau / 4096)
        active = (
            f"policy speed={self.memory[1]:+.2f} m/s yaw={self.memory[2]:+.2f} rad/s  "
            f"est speed={self.estimates[0]:+.2f} m/s yaw={self.estimates[1]:+.2f} rad/s  "
        )
        return (
            f"cmd speed={self.speed:+.2f} m/s  yaw={self.yaw:+.2f} rad/s  "
            f"{active}jaw cmd/actual={math.degrees(self.mouth):+.1f}/{math.degrees(actual):+.1f} deg"
        )

    def step(self):
        r = self.ride
        # All control, including start-up, steering, and preload,
        # is in ONNX. Carry memory forward verbatim, once per 20 ms tick.
        if r.policy is None:
            r.policy = load_policy()
        targets, self.memory, self.estimates = r.policy.run(
            None,
            {
                "sensors": sensors(r),
                "command": np.array(
                    [self.speed, self.yaw, self.mouth], dtype=np.float64
                ),
                "memory": self.memory,
            },
        )
        r.step(targets)


def view(ride, seed, cmd):
    keys = queue.SimpleQueue()

    def keypress(code):
        key = {262: "right", 263: "left", 264: "down", 265: "up"}.get(code)
        if key is None and 32 <= code < 127:
            key = chr(code).lower()
        if key:
            keys.put(key)

    print(f"Riding {ride.kind} | P pause/resume | R restart | Q quit")
    print(
        f"Up/down +/-0.10 m/s | Left/right or A/D +/-{cmd.yaw_step:.2f} rad/s | C center | Space stop"
    )
    print(cmd.status())
    print("O open mouth | K close mouth | [ / ] adjust jaw by 5 degrees")
    paused = False
    d = ride.d
    with (
        mj.viewer.launch_passive(
            ride.m, d, key_callback=keypress, show_left_ui=False, show_right_ui=False
        ) as viewer,
    ):
        viewer.cam.distance = 0.69
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0, 0, 0.15]
        ticks = 0
        while viewer.is_running():
            start = time.perf_counter()
            while not keys.empty():
                key = keys.get()
                if key == "q":
                    return
                if key == "r":
                    ride.reset(seed)
                    cmd.restart()
                    paused, ticks = False, 0
                elif key == "p":
                    paused = not paused
                elif cmd.key(key):
                    print(cmd.status())
            if not paused:
                cmd.step()
                ticks += 1
                if ticks % 50 == 0:
                    print(f"{d.time:5.1f}s  {cmd.status()}")
            viewer.cam.lookat[:2] = d.qpos[:2]
            viewer.sync()
            time.sleep(max(0, 0.02 - (time.perf_counter() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--turn", type=float, default=0.0, help="Initial steering, -1 right to +1 left"
    )
    parser.add_argument(
        "--reverse", action="store_true", help="Start with negative speed"
    )
    parser.add_argument("--speed", type=float, help="Initial signed speed in m/s")
    parser.add_argument("--yaw", type=float, help="Initial signed yaw rate in rad/s")
    parser.add_argument(
        "--mouth",
        type=float,
        default=0.0,
        help="Mouth servo target in radians (-0.087 to 0.524)",
    )
    parser.add_argument(
        "--seconds", type=float, help="Run headlessly for this duration"
    )
    args = parser.parse_args()
    if not -1 <= args.turn <= 1:
        parser.error("--turn must be in [-1,1]")
    if args.yaw is not None and args.turn:
        parser.error("Choose --yaw or --turn")
    if args.speed is None:
        args.speed = 0.3
    speed = -abs(args.speed) if args.reverse else args.speed
    if args.seconds is not None and (
        not math.isfinite(args.seconds) or args.seconds <= 0
    ):
        parser.error("--seconds must be finite and positive")
    ride = Ride()
    ride.reset(args.seed)
    lo, hi = ride.limits[ride.mouth]
    if not lo <= args.mouth <= hi:
        parser.error(f"--mouth must be between {lo:.6f} and {hi:.6f} radians")
    cmd = RideCommands(ride, speed, args.yaw, args.mouth)
    if args.yaw is None:
        cmd.yaw = args.turn * cmd.max_yaw
        cmd.initial = (speed, cmd.yaw)
    if not abs(speed) <= cmd.max_speed or not abs(cmd.yaw) <= cmd.max_yaw:
        parser.error(
            f"Speed must be within +/-{cmd.max_speed} m/s and yaw within +/-{cmd.max_yaw} rad/s"
        )
    if args.seconds is None:
        view(ride, args.seed, cmd)
    else:
        d = ride.d
        for tick in range(math.ceil(50 * args.seconds)):
            cmd.step()
            if tick % 50 == 49:
                print(f"{d.time:5.1f}s  {cmd.status()}", flush=True)
            if ride.upright() < 0.7:
                raise SystemExit(f"Fell at {d.time:.2f}s")


if __name__ == "__main__":
    main()
