"""MicroDuck kayak. Only passive water loads are computed outside the ONNX policy."""

import argparse
import io
import contextlib
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from ride import RideCommands, motor, scene, view, xyz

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


def kayak_scene():
    # Reuse the production robot and the free-beam bite pads. Replace the
    # entire vehicle, pedal constraints and beam weights before compilation.
    root = ET.fromstring(scene("beam"))
    w = root.find("worldbody")
    w.remove(w.find("body[@name='saddle']"))
    root.remove(root.find("equality"))
    water = root.find(".//geom[@name='floor']")
    # Keep the ripple texture world-fixed below the floor. Only the clear
    # surface at z=0 needs a moving cutout to keep the cockpit dry.
    water.attrib.update(name="water", contype="0", conaffinity="0", pos="0 0 -.026")
    ET.SubElement(
        root.find("asset"), "material", name="surface", rgba=".04 .49 .63 .17", reflectance=".15"
    )
    surface = ET.SubElement(w, "body", name="water_surface", mocap="true")
    x, y = 0.126, 0.084
    # Keep the outer edges beyond the view even when zoomed out.
    extent = 3 * VIEW_SCALE * FAR_CLIP
    for i, (cx, cy, dx, dy) in enumerate(
        [
            (0, (extent + y) / 2, extent, (extent - y) / 2),
            (0, -(extent + y) / 2, extent, (extent - y) / 2),
            ((extent + x) / 2, 0, (extent - x) / 2, y),
            (-(extent + x) / 2, 0, (extent - x) / 2, y),
        ]
    ):
        attrs = dict(
            water.attrib,
            name=f"water_{i}",
            contype="0",
            conaffinity="0",
            pos=xyz((cx, cy, 0)),
            size=xyz((dx, dy, extent / 32)),
            mass="0",
            material="surface",
        )
        ET.SubElement(surface, "geom", **attrs)
    tex = root.find(".//texture[@name='groundplane']")
    tex.attrib.update(width="512", height="512", rgb1=".07 .43 .58", rgb2=".06 .4 .54", mark="none")
    root.find(".//material[@name='groundplane']").attrib.update(
        texrepeat=".85 .85", reflectance="0", rgba="1 1 1 1"
    )
    sub = ET.SubElement
    trunk = w.find("body[@name='trunk_base']")
    trunk.set("pos", xyz((0, 0, SEAT - DRAFT)))
    # Independent hull and rider. Only unilateral contact transmits forces.
    hull = sub(w, "body", name="kayak", pos=xyz((0, 0, -DRAFT)))
    sub(hull, "freejoint", name="hull_free")
    for g in trunk.iter("geom"):
        # Use the existing CAD hulls once per part, including sole contacts.
        if g.get("class") == "visual" and g.get("conaffinity"):
            g.set("conaffinity", str((int(g.get("conaffinity")) & 4) | 8))
        elif g.get("class") == "collision":
            g.set("conaffinity", "9")
    sub(hull, "inertial", pos="0 0 .027", mass=".48", diaginertia=".0028 .013 .015")

    def shape(kind, size, pos, color, solid=False, **kw):
        sub(
            hull,
            "geom",
            type=kind,
            size=size,
            pos=xyz(pos),
            rgba=color,
            mass="0",
            contype="8" if solid else "0",
            conaffinity="4" if solid else "0",
            friction="1.05 .0005 .0001",
            solref=".008 1",
            solimp=".97 .995 .001",
            **kw,
        )

    def rail(start, end, color, r):
        sub(
            hull,
            "geom",
            type="capsule",
            fromto=xyz((*start, *end)),
            rgba=color,
            size=str(r),
            mass="0",
            contype="0",
            conaffinity="0",
        )

    asset = root.find("asset")

    def panel(name, points):
        sub(asset, "mesh", name=name, vertex=xyz(np.ravel(points)))
        sub(
            hull,
            "geom",
            type="mesh",
            mesh=name,
            rgba=TEAL,
            mass="0",
            contype="8",
            conaffinity="4",
            solref=".008 1",
        )

    for j, x in enumerate(np.linspace(-HALF, HALF, 13)[:-1]):
        pts = []
        for xx in (x, x + HALF / 6):
            y, rim = section(xx)
            for sign in (-1, 1):
                pts.extend([(xx, sign * 0.71 * y, 0), (xx, sign * y, rim)])
        if 4 <= j < 8:
            # Hollow cockpit between the fore and aft decks.
            for i in (0, 2):
                outer = [pts[k] for k in (i, i + 1, i + 4, i + 5)]
                panel(f"chine{j}_{i}", outer + [(x, np.sign(y) * 0.082, z) for x, y, z in outer])
            # The floor's lower face is also the exterior hull. Only the
            # separate foam pads above it should have the dark lining color.
            shape("box", ".03 .082 .006", (x + 0.03, 0, 0.006), TEAL, True)
        else:
            panel(f"hull{j}", pts)
        for i in (1, 3):
            rail(pts[i], pts[i + 4], INK, 0.003)
            rail(np.array(pts[i]) - [0, 0, 0.008], np.array(pts[i + 4]) - [0, 0, 0.008], WHITE, 0.002)
    # Thin nonslip lining and cockpit edging, visual only.
    shape("box", ".1199 .0819 .0001", (0, 0, 0.0121), ".28 .42 .45 1")
    for sign in (-1, 1):
        rail((-0.12, sign * 0.082, 0.059), (0.12, sign * 0.082, 0.059), INK, 0.002)
        rail((sign * 0.12, -0.082, 0.059), (sign * 0.12, 0.082, 0.059), INK, 0.002)
    # Open foam seat, low backrest and horizontal heel pad. No clips or pins.
    shape("box", ".039 .029 .0158", (-0.012, 0, 0.0278), INK, True, name="seat")
    shape("box", ".009 .05 .034", (-0.059, 0, 0.060), INK, True, name="backrest")
    shape("box", ".047 .079 .0028", (-0.002, 0, 0.0148), INK, True, name="mat")
    shape("box", ".031 .078 .0058", (0.083, 0, 0.0178), INK, True, name="heel_pad")
    for sign in (-1, 1):
        shape("cylinder", ".044 .004", (sign * 0.208, 0, 0.067), INK, True)
        shape("cylinder", ".037 .004", (sign * 0.208, 0, 0.069), GOLD)
        for side in (-1, 1):
            rail((sign * 0.269, side * 0.04, 0.072), (sign * 0.31, -side * 0.022, 0.078), INK, 0.0017)
    paddle = w.find("body[@name='beam']")
    paddle.attrib.update(name="paddle", pos=xyz((0.058, -0.0001, SEAT - DRAFT + 0.0995)))
    paddle.find("freejoint").set("name", "paddle_free")
    # Flat T-grip between two pairs of compliant rubber pads. No weld.
    for body in trunk.iter("body"):
        for g in body.findall("geom"):
            name = g.get("name", "")
            if name.startswith(("pad_edge", "upper_pad", "lower_pad")):
                g.set("solref", ".005 1")
            if name.startswith("pad_edge"):
                side = float(g.get("fromto").split()[0]) / 0.029
                g.set("fromto", xyz((side * 0.027, 0.0133, -0.075, side * 0.043, 0.0133, -0.075)))
                g.set("size", ".0015")
                # Low retaining ridges on the upper liner leave the bottom
                # entirely open. The handle drops free when the jaw opens.
                for label, ends in [
                    ("back", (side * 0.027, 0.0133, -0.047, side * 0.043, 0.0133, -0.047)),
                    ("outer", (side * 0.046, 0.0133, -0.074, side * 0.046, 0.0133, -0.048)),
                ]:
                    attrs = dict(g.attrib, name=label + name, fromto=xyz(ends))
                    sub(body, "geom", **attrs)
            elif name.startswith("upper_pad"):
                g.set("size", ".008 .001 .013")
            elif name.startswith("lower_pad"):
                g.set("size", ".013 .001 .008")
                g.set("euler", "0 0 -.193")
                g.set("pos", xyz((-0.048, -0.0134, float(g.get("pos").split()[2]))))
    shaft = paddle.find("geom[@name='shaft']")
    del shaft.attrib["fromto"]
    shaft.attrib.update(
        name="handle", type="box", pos="-.003 0 0", size=".012 .044 .004", mass=".012", rgba=INK
    )
    for g in paddle.findall("geom"):
        if g is not shaft:
            paddle.remove(g)

    def rod(a, b, mass, radius, color):
        sub(
            paddle,
            "geom",
            type="capsule",
            fromto=xyz((*a, *b)),
            size=str(radius),
            mass=str(mass),
            rgba=color,
            contype="4",
            conaffinity="1",
        )

    rod([0, 0, 0], GRIP, 0.002, 0.004, INK)
    rod(GRIP, GRIP + AXIS * BLADE, 0.012, 0.004, INK)
    rod(GRIP + AXIS * 0.157, GRIP + AXIS * 0.174, 0.001, 0.0045, WHITE)
    sub(
        paddle,
        "geom",
        name="blade",
        type="ellipsoid",
        size=xyz((LENGTH / 2, 0.003, HEIGHT / 2)),
        pos=xyz(GRIP + AXIS * BLADE),
        euler=xyz((0, BEND, 0)),
        mass=".009",
        rgba=GOLD,
        contype="4",
        conaffinity="1",
    )
    return ET.tostring(root, encoding="unicode")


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
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "kayak.xml"
            path.write_text(kayak_scene(), encoding="utf8")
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
