"""MicroDuck pedal-driven vehicles. Run with the production simulator environment."""

import argparse
import contextlib
import io
import itertools
import math
import os
import queue
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np
import onnxruntime as ort

from cycle_sensors import sensors

HERE = Path(__file__).resolve().parent
if os.name == "nt":
    import infer_win

    RL = Path(infer_win.RL)
else:
    RL = Path(os.environ.get("MICRODUCK_RL", Path.cwd())).resolve()
sys.path[:0] = [str(RL / "scripts"), str(RL / "src")]
import infer_policy as motor

ASSETS = RL / "src/mjlab_microduck/robot/microduck"
KINDS = ("unicycle", "beam", "bicycle", "tricycle")
RADIUS, DROP, THROW, TRACK = 0.056, 0.094, 0.014, 0.043
TEAL, GOLD, DARK, SILVER = "0.02 .53 .53 1", "1 .51 .04 1", ".035 .04 .06 1", ".66 .76 .81 1"


def xyz(v):
    return " ".join(str(float(x)) for x in v)


def wheel_radius(kind):
    # Shorter wheel and longer crank for more leverage during reversals.
    return 0.046 if kind == "beam" else RADIUS


def scene(kind):
    """Free frame, friction saddle, passive bearings, bilateral pedal and mouth attachments."""
    robot = ET.parse(ASSETS / "robot_walk.xml").getroot()
    robot.find("compiler").set("meshdir", (ASSETS / "assets").as_posix())
    walk = ET.parse(ASSETS / "scene_walk.xml").getroot()
    for tag in ("visual", "asset", "worldbody"):
        robot.append(walk.find(tag))
    trunk = robot.find(".//body[@name='trunk_base']")
    eq = robot.find("equality")
    uni = kind in ("unicycle", "beam")
    tri = kind == "tricycle"
    sensor = robot.find("sensor")
    for channel in list(sensor):
        if channel.get("name") not in ("orientation", "imu_ang_vel"):
            sensor.remove(channel)
    sub = ET.SubElement

    # The walking model omits most fall contacts. Use the CAD mesh hulls for
    # the floor (bit 8), without enabling robot self-contact. A loose beam
    # (bit 4) can hit the body below the beak, but only the pads grip it.
    for body in trunk.iter("body"):
        existing = {geom.get("mesh") for geom in body.findall("geom[@class='collision']")}
        for geom in body.findall("geom[@class='visual']"):
            if geom.get("mesh") in existing:
                continue
            geom.set("conaffinity", "8" if body.get("name") in ("bottom_head_shell", "jaw") else "12")
            geom.set("solref", ".01 1")

    def rod(body, a, b, radius=0.003, color=TEAL, mass=0.004):
        sub(
            body,
            "geom",
            type="capsule",
            fromto=xyz((*a, *b)),
            size=str(radius),
            rgba=color,
            mass=str(mass),
            contype="0",
            conaffinity="12" if mass > 0 and color != "0 0 0 0" else "0",
            solref=".01 1",
        )

    def bearing(parent, name, pos, steer=False):
        body = sub(parent, "body", name=name, pos=xyz(pos))
        j = sub(
            body,
            "joint",
            name=name,
            type="hinge",
            axis="0 0 1" if steer else "0 1 0",
            armature="0",
            damping=".001" if steer else ".0001",
            frictionloss="0",
        )
        if steer:
            j.set("range", "-.45 .45")
        return body

    # Approximate the torsional friction radius of the beam rig's rubber
    # contact patch. Keep the same narrow geometry and sliding coefficient.
    friction = "1 .0015 .0001" if kind == "beam" else "1 .0001 .0001"

    radius_m = wheel_radius(kind)

    def tire(body):
        # One smooth convex contact with the plane, with no flat supporting edge.
        width = 0.010
        sub(
            body,
            "geom",
            type="ellipsoid",
            size=xyz((radius_m, radius_m, width / 2)),
            quat="1 1 0 0",
            rgba="0 0 0 0",
            mass=".075" if kind == "beam" else ".052",
            contype="2",
            conaffinity="4",
            condim="4",
            friction=friction,
            priority="2",
            solref=".015 1",
        )

        # Separate the smooth collision surface and wheel inertia from the open rim.
        def point(i, radius):
            angle = i * math.tau / 48
            return (radius * math.cos(angle), 0, radius * math.sin(angle))

        for i in range(48):
            for radius, section, color in (
                (radius_m - width / 2, width / 2, DARK),
                (radius_m - 0.011, 0.0016, SILVER),
            ):
                rod(body, point(i, radius), point(i + 1, radius), section, color, 0)
        for i in range(12):
            rod(body, (0, 0, 0), point(i * 4, radius_m - 0.011), 0.0008, GOLD if not i else SILVER, 0)
        # Preserve the hub and spoke mass distribution used in the balance trials.
        for s in (-1, 1):
            y = s * (width / 2 + 0.0003)
            sub(
                body,
                "geom",
                type="cylinder",
                size=".044 .0004",
                pos=xyz((0, y, 0)),
                quat="1 1 0 0",
                rgba="0 0 0 0",
                mass=".002",
                contype="0",
                conaffinity="0",
            )
            for i in range(6):
                t = i * math.pi / 3
                rod(
                    body,
                    (0, y, 0),
                    (0.041 * math.cos(t), y, 0.041 * math.sin(t)),
                    0.0015,
                    "0 0 0 0",
                    0.0003,
                )

    floor = robot.find(".//geom[@name='floor']")
    # Use a short contact time constant for rigid floor impacts. Preserve the
    # original compliant tire/ground mix (15 ms) via the tire's higher priority.
    floor.set("priority", "1")
    floor.set("solref", ".002 1")
    floor.set("solimp", ".98 .999 .001")
    floor.set("contype", "9")
    floor.set("conaffinity", "3")
    # Match the narrow contact patch for torsional friction. Three-dimensional
    # robot contacts only use the sliding coefficient.
    floor.set("friction", friction)
    frame = sub(
        robot.find("worldbody"), "body", name="saddle", pos=xyz((0, 0, wheel_radius(kind) + DROP))
    )
    sub(frame, "freejoint", name="vehicle")
    # Same two 23 x 8 mm friction pads and sockets for all four vehicles.
    # Only the lower struts follow the vehicle-specific crank location.
    cx = 0.006 if uni else 0.016
    for side, name in ((1, "yaw2roll"), (-1, "yaw2roll_2")):
        hip = robot.find(f".//body[@name='{name}']")
        hip.find("geom[@mesh='xl330_pg']").set("conaffinity", "44")
        sub(
            frame,
            "geom",
            name=f"seat{side}",
            type="box",
            pos=xyz((0.007, side * 0.0175, -0.0435)),
            size=".0115 .004 .0015",
            mass=".0005",
            rgba=DARK,
            contype="32",
            conaffinity="8",
            priority="2",
            condim="4",
            friction="1.1 .0005 .0001",
            solref=".01 1",
            solimp=".99 .999 .001",
        )
        sub(
            frame,
            "geom",
            type="cylinder",
            size=".004 .0045",
            pos=xyz((0.007, side * 0.0175, -0.0495)),
            rgba=DARK,
            mass=".0004",
            contype="0",
            conaffinity="8",
        )
        rod(frame, (0.007, side * 0.0175, -0.054), (cx, side * 0.0175, -DROP), 0.0025, SILVER, 0.004)
    rod(frame, (cx, -0.0175, -DROP), (cx, 0.0175, -DROP), 0.0025, SILVER, 0.002)
    crank = bearing(frame, "crank", (cx, 0, -DROP))
    if uni:
        tire(crank)
    else:
        rear, front = -0.108, 0.143
        rod(frame, (rear, 0, -DROP), (cx, 0, -0.05), 0.005)
        rod(frame, (rear, 0, -DROP), (cx, 0, -DROP), 0.004)
        rod(frame, (cx, 0, -DROP), (front, 0, -0.012), 0.005)
        rod(frame, (cx, 0, -0.05), (front, 0, -0.012), 0.004)
        rod(frame, (cx, 0, -0.05), (cx, 0, -DROP), 0.004)
        # Visual chain and sprockets follow the passive 1.6:1 joint coupling.
        for x, radius in ((rear, 0.01), (cx, 0.016)):
            sub(
                frame,
                "geom",
                type="cylinder",
                size=xyz((radius, 0.0015)),
                pos=xyz((x, -0.015, -DROP)),
                quat="1 1 0 0",
                rgba=SILVER,
                mass="0",
                contype="0",
                conaffinity="0",
            )
        for s in (-1, 1):
            rod(
                frame,
                (cx, -0.015, -DROP + s * 0.016),
                (rear, -0.015, -DROP + s * 0.01),
                0.0012,
                DARK,
                0,
            )
        for side in (-1, 1) if tri else (0,):
            y = 0.094 * side
            wheel = bearing(frame, f"rear{side}", (rear, y, -DROP))
            tire(wheel)
            if side:
                rod(frame, (rear, 0, -DROP), (rear, y, -DROP), 0.004, SILVER)
            # Drive one rear hub. The other tricycle wheel freewheels through turns.
            if side <= 0:
                sub(
                    eq,
                    "joint",
                    joint1=f"rear{side}",
                    joint2="crank",
                    polycoef="0 1.6 0 0 0",
                    solref=".01 1",
                )
        fork = bearing(frame, "steer", (front, 0, -DROP), True)
        tire(bearing(fork, "front", (0, 0, 0)))
        for side in (-1, 1):
            rod(fork, (0, 0.014 * side, 0), (0, 0, 0.075), 0.003, GOLD)
        grip = (0.058 - front, -0.0001, 0.0995 + DROP)
        rod(fork, (0, 0, 0.075), (0, 0, grip[2]), 0.004, SILVER, 0.012)
        rod(fork, (0, 0, grip[2]), grip, 0.0035, GOLD)
        # The fork and neck turn about different centers. A passive pivot
        # and sliding stem let the crossbar follow both arcs without binding.
        slider = sub(fork, "body", name="slider", pos=xyz(grip))
        handle = sub(slider, "body", name="handle")
        sub(
            slider,
            "joint",
            name="reach",
            armature="0",
            frictionloss="0",
            type="slide",
            axis="1 0 0",
            range="-.028 .003",
            stiffness="35",
            damping=".45",
        )
        sub(
            handle,
            "joint",
            name="swivel",
            armature="0",
            frictionloss="0",
            type="hinge",
            axis="0 0 1",
            range="-1.3 1.3",
            damping=".0003",
            stiffness=".001",
        )
        sub(handle, "site", name="grip", size=".001")
        rod(slider, (0, 0, 0), (0.032, 0, 0), 0.0025, SILVER, 0.002)
    if kind != "unicycle":
        head = robot.find(".//body[@name='bottom_head_shell']")
        jaw = robot.find(".//body[@name='jaw']")
        # Contact pads follow the two soft beak meshes in their local frames.
        # The lower pair moves with the mouth servo. Only the shaft contacts them.
        mask = "4" if uni else "16"
        contact = {
            "friction": "1.3 .0003 .0001",
            "solref": ".01 1",
            "solimp": ".98 .999 .001",
            "condim": "4",
        }
        for side in (-1, 1):
            sub(
                head,
                "geom",
                name=f"upper_pad{side}",
                type="box",
                pos=xyz((side * 0.035, 0.0083, -0.061)),
                size=".006 .001 .010",
                mass="0",
                rgba=DARK,
                contype="0",
                conaffinity=mask,
                **contact,
            )
            # Rounded edge of the liner resists forward creep. The underside
            # stays open so the shaft can drop freely when the jaw opens.
            sub(
                head,
                "geom",
                name=f"pad_edge{side}",
                type="capsule",
                fromto=xyz((side * 0.029, 0.00935, -0.0675, side * 0.041, 0.00935, -0.0675)),
                size=".001",
                mass="0",
                rgba=DARK,
                contype="0",
                conaffinity=mask,
                **contact,
            )
            sub(
                jaw,
                "geom",
                name=f"lower_pad{side}",
                type="box",
                pos=xyz((-0.045, -0.0118, side * 0.035 - 0.0401)),
                size=".010 .001 .006",
                mass="0",
                rgba=DARK,
                contype="0",
                conaffinity=mask,
                **contact,
            )
        sub(head, "site", name="bite", pos="0 .0133 -.064", size=".001", rgba="0 0 0 0")
        if not uni:
            sub(
                handle,
                "geom",
                name="handlebar",
                type="capsule",
                fromto="0 -.057 0 0 .057 0",
                size=".004",
                rgba=DARK,
                mass=".009",
                contype=mask,
                conaffinity="8",
                **contact,
            )
    if kind == "beam":
        bar = sub(robot.find("worldbody"), "body", name="beam", pos=".058 -.0001 .2395")
        sub(bar, "freejoint", name="beam_free")
        sub(
            bar,
            "geom",
            type="capsule",
            name="shaft",
            fromto="0 -.31 0 0 .31 0",
            size=".004",
            rgba=GOLD,
            mass=".036",
            contype="4",
            conaffinity="1",
            **contact,
        )
        for side in (-1, 1):
            sub(
                bar,
                "geom",
                type="capsule",
                fromto=xyz((0, side * 0.29, 0, 0, side * 0.31, 0)),
                size=".011",
                mass=".018",
                rgba=TEAL,
                contype="4",
                conaffinity="1",
                **contact,
            )
    for side, name in ((1, "left"), (-1, "right")):
        ankle = robot.find(f".//body[@name='ankle_{name}']")
        sole = ankle.find(f"site[@name='{name}_foot']")
        origin = np.fromstring(sole.get("pos"), sep=" ")
        matrix = np.zeros(9)
        mj.mju_quat2Mat(matrix, np.fromstring(sole.get("quat"), sep=" "))
        # The clip pivots around the pedal pin. Draw its shoe strap on the foot.
        strap = [
            (0.017, -0.021, -0.001),
            (0.017, -0.021, 0.015),
            (0.017, 0, 0.022),
            (0.017, 0.021, 0.015),
            (0.017, 0.021, -0.001),
            (0.017, -0.021, -0.001),
        ]
        points = origin + np.asarray(strap) @ matrix.reshape(3, 3).T
        for a, b in itertools.pairwise(points):
            rod(ankle, a, b, 0.0022, TEAL, 0)
        y = side * TRACK
        pin = (side * (0.0155 if kind == "beam" else THROW), y, 0)
        rod(crank, (0, 0, 0), (0, 0.024 * side, 0), 0.0035, SILVER)
        rod(crank, (0, 0.024 * side, 0), (pin[0], 0.024 * side, 0), 0.003, GOLD)
        rod(crank, (pin[0], 0.024 * side, 0), (pin[0], y * 1.32, 0), 0.003, DARK)
        sub(crank, "site", name=name + "_pin", pos=xyz(pin), size=".002", rgba=GOLD)
        sub(
            eq,
            "connect",
            name=name + "_clip",
            site1=name + "_pin",
            site2=name + "_foot",
            solref=".01 1",
            solimp=".98 .999 .001",
        )
    return ET.tostring(robot, encoding="unicode")


class Ride:
    def __init__(self, kind, *, scene_xml=None):
        self.kind = kind
        self.uni = kind in ("beam", "unicycle")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "ride.xml"
            path.write_text(scene(kind) if scene_xml is None else scene_xml, encoding="utf-8")
            bam = motor.load_bam_model(motor.BAM_KP_FW, 7.4, None)
            self.m, self.d, self.bam, self.names = motor.load_mujoco_with_bam(
                str(path), bam, 0.005, 0.1, motor.BAM_VIN_MIN
            )
        # Resolve friction at the two small seat contacts without a weld.
        self.m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        self.m.opt.impratio = 50
        self.pad_ids = {
            i
            for i in range(self.m.ngeom)
            if self.m.geom(i).name.startswith(("upper_pad", "lower_pad", "pad_edge"))
        }
        self.beam_id = self.m.body("beam").id if kind == "beam" else None
        self.mouth = self.names.index("mouth")
        self.crank_dof = self.m.joint("crank").dofadr[0]
        self.crank = self.m.joint("crank").qposadr[0]
        self.joints = self.bam.qpos_indexes
        self.limits = self.m.jnt_range[self.bam.joint_indexes]
        self.policy = None
        self.table = self.kinematics()

    def kinematics(self, shortening=0.0):
        """Solve for level feet at each crank angle, using the actual foot sites."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:3] = [0, 0, wheel_radius(self.kind) + DROP - shortening]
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
        return self.table[i % 64] + (index - i) * (self.table[(i + 1) % 64] - self.table[i % 64])

    def reset(self, seed=0, phase=0):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:3] = (0, 0, wheel_radius(self.kind) + DROP)
        d.qpos[self.joints] = self.pose(phase)
        d.qpos[self.crank] = phase
        if self.kind != "unicycle":
            d.qpos[self.joints[self.mouth]] = 0.193
        if not self.uni:
            d.joint("rear-1" if self.kind == "tricycle" else "rear0").qpos[:] = 1.6 * phase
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
            # Keep each BAM update at 5 ms. Resolve fast falls and beam impacts
            # in smaller physics steps so thin parts cannot skip over the floor.
            if self.upright() < 0.86 or (
                self.beam_id is not None and self.d.qpos[self.joints[self.mouth]] > 0.3
            ):
                dt = self.m.opt.timestep
                try:
                    self.m.opt.timestep = dt / 5
                    mj.mj_step(self.m, self.d, nstep=5)
                finally:
                    self.m.opt.timestep = dt
            else:
                mj.mj_step(self.m, self.d)


def load_policy(kind, model=None):
    path = HERE / "policies" / f"ride-{kind}.onnx"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        model if model is not None else str(path), options, providers=["CPUExecutionProvider"]
    )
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
            r.policy = load_policy(r.kind)
        targets, self.memory, self.estimates = r.policy.run(
            None,
            {
                "sensors": sensors(r),
                "command": np.array([self.speed, self.yaw, self.mouth], dtype=np.float64),
                "memory": self.memory,
            },
        )
        r.step(targets)


def view(ride, seed, cmd, *, camera=None, fog=False, fall_camera=None):
    keys = queue.SimpleQueue()

    def keypress(code):
        key = {262: "right", 263: "left", 264: "down", 265: "up"}.get(code)
        if key is None and 32 <= code < 127:
            key = chr(code).lower()
        if key:
            keys.put(key)

    terminal = infer_win.WindowsInput if os.name == "nt" else motor.TerminalInput
    print(f"Riding {ride.kind} | P pause/resume | R restart | Q quit")
    if cmd.max_yaw:
        print(
            f"Up/down +/-{cmd.speed_step:.2f} m/s | Left/right or A/D +/-{cmd.yaw_step:g} rad/s | C center | Space zero commands"
        )
    else:
        print(f"High wire | Up/down +/-{cmd.speed_step:.2f} m/s | Space stop | R restart crossing")
    print(cmd.status())
    print("O open mouth | K close mouth | [ / ] adjust jaw by 5 degrees")
    paused = False
    d = ride.d
    with (
        terminal() as keyboard,
        mj.viewer.launch_passive(
            ride.m, d, key_callback=keypress, show_left_ui=False, show_right_ui=False
        ) as viewer,
    ):
        viewer.cam.distance = 0.98 if ride.kind == "beam" else 0.69
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0, 0, 0.15]
        if ride.kind == "kayak":
            viewer.cam.distance = 1.08
            viewer.cam.elevation = -26
            viewer.cam.lookat[2] = 0.09
        if camera is not None:
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = camera
            if fall_camera is not None:
                fall_camera.initialize(viewer.cam, ride)
        if fog:
            viewer.user_scn.flags[mj.mjtRndFlag.mjRND_FOG] = 1

        def restart():
            ride.reset(seed)
            cmd.restart()
            if fall_camera is not None:
                fall_camera.restore(viewer.cam)
                fall_camera.update(viewer.cam, ride)
            else:
                viewer.cam.lookat[:2] = d.qpos[:2]

        ticks = 0
        while viewer.is_running():
            start = time.perf_counter()
            for key in keyboard.get_keys():
                keys.put(key)
            while not keys.empty():
                key = keys.get()
                if key == "q":
                    return
                if key == "r":
                    restart()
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
            if fall_camera is None:
                viewer.cam.lookat[:2] = d.qpos[:2]
            elif fall_camera.update(viewer.cam, ride):
                restart()
                ticks = 0
            viewer.sync()
            time.sleep(max(0, 0.02 - (time.perf_counter() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vehicle", type=str.lower, choices=(*KINDS, "unicycle-beam", "unicycle-bare"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--turn", type=float, default=0.0, help="Initial steering, -1 right to +1 left")
    parser.add_argument("--reverse", action="store_true", help="Start with negative speed")
    parser.add_argument("--speed", type=float, help="Initial signed speed in m/s")
    parser.add_argument("--yaw", type=float, help="Initial signed yaw rate in rad/s")
    parser.add_argument(
        "--mouth", type=float, default=0.0, help="Mouth servo target in radians (-0.087 to 0.524)"
    )
    parser.add_argument("--seconds", type=float, help="Run headlessly for this duration")
    args = parser.parse_args()
    kind = {"unicycle": "beam", "unicycle-beam": "beam", "unicycle-bare": "unicycle"}.get(
        args.vehicle, args.vehicle
    )
    if not -1 <= args.turn <= 1:
        parser.error("--turn must be in [-1,1]")
    if args.yaw is not None and args.turn:
        parser.error("Choose --yaw or --turn")
    if args.speed is None:
        args.speed = 0.4 if kind == "bicycle" else 0.3
    speed = -abs(args.speed) if args.reverse else args.speed
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be finite and positive")
    ride = Ride(kind)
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
