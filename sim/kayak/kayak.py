"""MicroDuck kayak. Only passive water loads are computed outside the ONNX policy."""

import argparse
import io
import contextlib
import math
from pathlib import Path
import queue
import time
import motor
import mujoco as mj
import mujoco.viewer
import numpy as np
import onnxruntime as ort
from cycle_sensors import sensors

HERE = Path(__file__).resolve().parent

# Height of the seated trunk above the keel and initial waterline.
SEAT = 0.087
DRAFT = 0.0135
HALF = 0.36
WIDTH = 0.134
VIEW_SCALE = 1.5
FAR_CLIP = 50.0
POSE = np.array(
    [0, -0.05, -1.53, 0.56, 1.5, 0.349066, 0.349066, 0, 0, 0.193, 0, 0.05, 1.53, -0.56, -1.5]
)
BLADE = 0.227
LENGTH = 0.104
HEIGHT = 0.058
BEND = 0.29
GRIP = np.array([0.022, 0, 0])
AXIS = np.array([math.cos(BEND), 0, -math.sin(BEND)])
GOLD = "1 .55 .035 1"
INK = ".018 .05 .09 1"
WHITE = ".95 .99 .96 1"
TEAL = ".02 .62 .59 1"


def section(x):
    return WIDTH * (1 - (x / HALF) ** 2) + 0.003, 0.059 + 0.028 * (x / HALF) ** 4


class Water:
    """Still fresh water, z=0. Integrate the wetted hull and blade in body coordinates."""

    def __init__(self, m):
        self.ids = [m.body(name).id for name in ("kayak", "paddle")]
        # Vertical columns from flared bottom to sheer. Interpolate the same
        # stations as the mesh, so volume and center of buoyancy move with heel.
        stations = np.linspace(-HALF, HALF, 13)
        x = np.repeat((np.arange(24) + 0.5) * HALF / 12 - HALF, 12)
        width, rim = [np.interp(x, stations, a) for a in section(stations)]
        u = np.tile((np.arange(12) + 0.5) / 6 - 1, 24)
        self.bottom = np.maximum(0, (abs(u) - 0.71) / 0.29) * rim
        self.top = rim
        self.hull = np.column_stack((x, width * u, self.bottom))
        self.area = width * HALF / 72
        # Integrate the blade's elliptic face, not a vertical rectangle.
        along, across = np.meshgrid((np.arange(10) + 0.5) / 5 - 1, (np.arange(6) + 0.5) / 3 - 1)
        keep = along**2 + across**2 < 1
        a, b = along[keep], across[keep]
        wide = np.array([math.sin(BEND), 0, math.cos(BEND)])
        face = GRIP + (BLADE + a[:, None] * LENGTH / 2) * AXIS + b[:, None] * HEIGHT / 2 * wide
        self.n = len(a)
        self.blades = np.vstack(
            [face, GRIP + np.arange(0.02, 0.18, 0.04)[:, None] * AXIS, [-0.003, 0, 0]]
        )
        self.panel_area = math.pi * LENGTH * HEIGHT / (4 * self.n)
        thickness = np.sqrt(1 - a * a - b * b)
        self.volumes = np.r_[
            thickness / thickness.sum() * self.n * self.panel_area * 0.004,
            [2e-6] * 4,
            (0.024 * 0.088 * 0.008),
        ]
        self.vel = np.empty(6)

    def apply(self, m, d):
        for i, points in zip(self.ids, (self.hull, self.blades)):
            rot = d.xmat[i].reshape(3, 3)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, i, self.vel, 0)
            arm = points @ rot.T
            z = d.xpos[i, 2] + arm[:, 2]
            if i == self.ids[0]:
                # Clip each column to the horizontal waterline, integrating
                # upward from the bottom (downward from the deck if inverted).
                height = self.top - self.bottom
                slope = rot[2, 2]
                if slope < 0:
                    z += height * slope
                depth = np.clip(-z / max(abs(slope), 1e-9), 0, height)
                center = depth * 0.5 if slope >= 0 else height - depth * 0.5
                arm += center[:, None] * rot[:, 2]
                velocity = self.vel[3:] + np.cross(self.vel[:3], arm)
                v = velocity @ rot
                # Passive skin, cross-flow and heave resistance.
                loads = -(v * np.abs(v) * [0.63, 10, 0] + v * [0.15, 0.6, 0])
                forces = (loads * (depth * self.area / 0.00136)[:, None]) @ rot.T
                forces[:, 2] += self.area * (
                    9810 * depth - 720 * np.minimum(depth / 0.009, 1) * velocity[:, 2]
                )
            else:
                velocity = self.vel[3:] + np.cross(self.vel[:3], arm)
                # Smooth partial immersion across a panel near the interface.
                wet = np.clip(0.5 - z / 0.008, 0, 1)
                n = rot[:, 1]
                vn = velocity[: self.n] @ n
                area = wet[: self.n] * self.panel_area
                # Semi-implicit normal pressure prevents impulse blowup on release.
                pressure = 580 * vn * abs(vn) / (1 + 580 * area.sum() * abs(vn) * m.opt.timestep / 0.011)
                tangent = velocity[: self.n] - vn[:, None] * n
                forces = np.empty_like(velocity)
                forces[: self.n] = -area[:, None] * (
                    pressure[:, None] * n + 9 * tangent * np.abs(tangent)
                )
                forces[self.n :] = (
                    -(wet[self.n :] * [0.16, 0.16, 0.16, 0.16, 0.4])[:, None]
                    * velocity[self.n :]
                    * abs(velocity[self.n :])
                )
                forces[:, 2] += 9810 * wet * self.volumes
            d.xfrc_applied[i, :3] = forces.sum(axis=0)
            d.xfrc_applied[i, 3:] = np.cross(arm + (d.xpos[i] - d.xipos[i]), forces).sum(axis=0)


def ripple_texture(m):
    """Seamless surface highlights for the viewer only."""
    tex = m.texture("groundplane")
    size = int(m.tex_width[tex.id])
    y, x = np.indices((size, size)) * (math.tau / size)
    rng = np.random.default_rng(825)
    wave = np.zeros_like(x)
    for _ in range(32):
        wave += np.sin(rng.integers(-12, 13) * x + rng.integers(6, 54) * y + rng.uniform(0, math.tau))
    wave /= wave.std()
    light = np.clip((wave - 1.35) * 0.45, 0, 0.9) ** 2
    colors = np.array([26, 118, 148]) + wave[:, :, None] * [4, 8, 8] + light[:, :, None] * [120, 108, 92]
    offset = m.tex_adr[tex.id]
    m.tex_data[offset : offset + colors.size] = np.clip(colors, 0, 255).astype(np.uint8).ravel()


class Kayak:
    kind = "kayak"
    uni = False

    def __init__(self):
        with contextlib.redirect_stdout(io.StringIO()):
            path = HERE / "kayak.xml"
            bam = motor.load_bam_model(motor.BAM_KP_FW, 7.4, None)
            self.m, self.d, self.bam, self.names = motor.load_mujoco_with_bam(
                str(path), bam, 0.005, 0.1, motor.BAM_VIN_MIN
            )
        # BAM recompiles the scene and infers its scale from the water panels.
        # Keep camera clipping relative to the boat instead.
        self.m.stat.extent = VIEW_SCALE
        self.m.vis.map.zfar = FAR_CLIP
        # MuJoCo shadows the ripple plane with the transparent surface,
        # leaving a dark square at the edge of the directional shadow map.
        self.m.light_castshadow[:] = False
        self.m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        self.m.opt.impratio = 50
        self.m.opt.timestep = 0.0025
        self.mouth = self.names.index("mouth")
        self.joints = self.bam.qpos_indexes
        self.limits = self.m.jnt_range[self.bam.joint_indexes]
        self.water = Water(self.m)
        self.surface = self.m.body("water_surface").mocapid[0]
        self.policy = None

    def update_surface(self):
        d = self.d
        x, y, _, w, a, b, c = d.joint("hull_free").qpos
        half = 0.5 * math.atan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c))
        d.mocap_pos[self.surface] = [x, y, 0]
        d.mocap_quat[self.surface] = [math.cos(half), 0, 0, math.sin(half)]

    def reset(self, seed=0):
        d = self.d
        mj.mj_resetData(self.m, d)
        d.qpos[self.joints] = POSE
        self.bam.reset(d.qpos)
        self.bam.last_ts = 0.0
        self.delay = motor.BamCommandDelay(3, 6, seed)
        self.delay.reset(POSE.copy())
        self.update_surface()
        mj.mj_forward(self.m, d)

    def step(self, target):
        self.delay.command = target
        for _ in range(4):
            self.delay.apply(self.bam)
            self.bam.update()
            for _ in range(2):
                self.update_surface()
                mj.mj_step1(self.m, self.d)
                self.water.apply(self.m, self.d)
                mj.mj_step2(self.m, self.d)


def load_policy():
    path = HERE / "policy.onnx"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return session


class RideCommands:
    """Signed speed and yaw requests, shared by console, viewer and headless runs."""

    def __init__(self, ride, speed, yaw, mouth=0.0):
        self.ride = ride
        self.max_speed = 0.4 if ride.uni else 0.8
        self.max_yaw = 1.2 if ride.kind == "tricycle" else 0.5
        self.speed_step = self.yaw_step = 0.1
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
                        self.speed + (self.speed_step if key == "up" else -self.speed_step),
                        -self.max_speed,
                        self.max_speed,
                    )
                ),
                3,
            )
        elif key in ("left", "right", "a", "d"):
            delta = self.yaw_step if key in ("left", "a") else -self.yaw_step
            self.yaw = round(float(np.clip(self.yaw + delta, -self.max_yaw, self.max_yaw)), 3)
        elif key in ("o", "k", "[", "]"):
            low, high = self.ride.limits[self.ride.mouth]
            if key in ("o", "k"):
                self.mouth = high if key == "o" else low
            else:
                self.mouth = np.clip(self.mouth + math.radians(5 if key == "]" else -5), low, high)
        elif key == "c":
            self.yaw = 0.0
        elif key == " ":
            self.speed = self.yaw = 0.0
        else:
            return False
        return True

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
                "command": np.array([self.speed, self.yaw, self.mouth], dtype=np.float64),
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
    print(f"Up/down +/-0.05 m/s | Left/right or A/D +/-{cmd.yaw_step:g} rad/s | C center | Space stop")
    print(cmd.status())
    print("O open mouth | K close mouth | [ / ] adjust jaw by 5 degrees")
    paused = False
    d = ride.d
    with (
        mj.viewer.launch_passive(
            ride.m, d, key_callback=keypress, show_left_ui=False, show_right_ui=False
        ) as viewer,
    ):
        viewer.cam.distance = 1.08
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -26
        viewer.cam.lookat[:] = [0, 0, 0.09]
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


class PaddleCommands(RideCommands):
    def __init__(self, ride, speed, yaw, mouth=0.0):
        super().__init__(ride, speed, yaw, mouth)
        self.max_speed = 0.15
        self.max_yaw = 0.10
        self.speed_step = 0.05
        self.yaw_step = 0.025

    def status(self):
        actual = self.ride.d.qpos[self.ride.joints[self.ride.mouth]]
        return (
            f"cmd speed={self.speed:+.2f} m/s yaw={self.yaw:+.3f} rad/s  "
            f"filtered gyro yaw={self.estimates[1]:+.3f} rad/s  "
            f"jaw cmd/actual={math.degrees(self.mouth):.1f}/{math.degrees(actual):.1f} deg"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vehicle", nargs="?", choices=["kayak"], default="kayak")
    parser.add_argument("--speed", type=float, default=0.15)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--mouth", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, help="Run headless for this many seconds")
    args = parser.parse_args()
    r = Kayak()
    r.reset(args.seed)
    cmd = PaddleCommands(r, args.speed, args.yaw, args.mouth)
    if not (
        abs(args.speed) <= cmd.max_speed
        and abs(args.yaw) <= cmd.max_yaw
        and r.limits[r.mouth, 0] <= args.mouth <= r.limits[r.mouth, 1]
    ):
        parser.error(
            "Use speed within +/-0.15 m/s, yaw within +/-0.10 rad/s and jaw within -0.087 to 0.523 rad"
        )
    if args.seconds is None:
        ripple_texture(r.m)
        view(r, args.seed, cmd)
    else:
        if not 0 < args.seconds < math.inf:
            parser.error("Duration must be positive and finite")
        for i in range(math.ceil(args.seconds * 50)):
            cmd.step()
            if i % 50 == 49:
                print(f"{r.d.time:5.1f}s  {cmd.status()}", flush=True)


if __name__ == "__main__":
    main()
