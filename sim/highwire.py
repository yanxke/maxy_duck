"""Rooftop crossing on one flexible steel cable. All riding control lives in ONNX."""

import argparse
import math
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from ride import Ride, RideCommands, scene, view, load_policy, xyz, DARK, SILVER, GOLD

START, FINISH = 0.22, 2.92
CABLE = 0.008
SPEED = 0.0
DEMO_SPEED = 0.1
CAMERA = (2.55, 99, -4)


LINKS = 12
SAG = 0.05
DAMPING = 4.0
TREAD_HALF = 0.01
TWIST_FRICTION = 0.0035


def add_cable(root, world, wire):
    """Inextensible links with distributed mass and free pitch and side swing."""
    wire.set("fromto", xyz((-1, 0, -CABLE, START, 0, -CABLE)))
    ET.SubElement(
        world, "geom", **dict(wire.attrib, name="landing", fromto=xyz((FINISH, 0, -CABLE, 5, 0, -CABLE)))
    )
    # Extra length sets the initial sag. Tension emerges from gravity, the
    # two end supports and wheel contact. No wheel position enters this model.
    dx = (FINISH - START) / LINKS
    z = -CABLE - 4 * SAG * np.linspace(0, 1, LINKS + 1) * np.linspace(1, 0, LINKS + 1)
    delta = np.array([START, 0, -CABLE])
    node = world
    for i in range(LINKS):
        node = ET.SubElement(node, "body", name=f"strand{i}", pos=xyz(delta))
        for axis in ("0 1 0", "0 0 1"):
            ET.SubElement(
                node,
                "joint",
                type="hinge",
                axis=axis,
                damping=str(DAMPING),
                armature="0",
                frictionloss="0",
            )
        delta = np.array([dx, 0, z[i + 1] - z[i]])
        # Approximate steel rope line density of 1 kg/m.
        ET.SubElement(
            node,
            "geom",
            **dict(
                wire.attrib,
                name=f"segment{i}",
                fromto=xyz([0, 0, 0, *delta]),
                mass=str(np.linalg.norm(delta)),
                contype="8",
                conaffinity="2",
            ),
        )
        for u in np.arange(0.006, dx, 0.017):
            a = delta * (u / dx)
            ET.SubElement(
                node,
                "geom",
                type="capsule",
                size=".00055",
                fromto=xyz((*[a[0], -0.005, a[2] + 0.006], a[0] + 0.005, 0.005, a[2] + 0.006)),
                rgba=SILVER,
                contype="0",
                conaffinity="0",
                mass="0",
            )
    ET.SubElement(node, "site", name="end", pos=xyz(delta), size=".001")
    ET.SubElement(world, "site", name="anchor", pos=xyz((FINISH, 0, -CABLE)), size=".001")
    ET.SubElement(
        root.find("equality"),
        "connect",
        site1="end",
        site2="anchor",
        solref=".01 1",
        solimp=".999 .9999 .001",
    )


def rubber_tire(root):
    """Revolve a rounded rubber cross-section around the wheel axle."""
    wheel = root.find(".//body[@name='crank']")
    tire = wheel.find("geom[@type='ellipsoid']")
    # One smooth ungrooved rolling contact. Preserve the original outer radius.
    tire.attrib.update(
        name="tread",
        type="cylinder",
        size=xyz((0.046, TREAD_HALF)),
        friction=xyz((1, TWIST_FRICTION, 0.0001)),
    )
    for part in wheel.findall("geom[@size='0.005']"):
        wheel.remove(part)
    vertices = []
    faces = []
    n, k = 128, 24
    for i in range(n):
        a = math.tau * i / n
        for j in range(k):
            b = math.tau * j / k
            r = 0.0405 + 0.0055 * math.cos(b)
            vertices.extend([r * math.cos(a), TREAD_HALF * math.sin(b), r * math.sin(a)])
            v = i * k + j
            w = i * k + (j + 1) % k
            faces.extend([v, w, (v + k) % (n * k), w, (w + k) % (n * k), (v + k) % (n * k)])
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "mesh",
        name="round_rubber",
        vertex=xyz(vertices),
        face=" ".join(map(str, faces)),
        smoothnormal="true",
    )
    ET.SubElement(
        asset, "material", name="rubber", rgba=".046 .052 .062 1", specular=".24", shininess=".18"
    )
    ET.SubElement(
        wheel,
        "geom",
        type="mesh",
        mesh="round_rubber",
        material="rubber",
        mass="0",
        contype="0",
        conaffinity="0",
    )


def highwire_scene():
    root = ET.fromstring(scene("beam"))
    world = root.find(".//geom[@name='floor']/..")
    wire = world.find("geom[@name='floor']")
    wire.attrib.pop("material")
    wire.attrib.pop("pos")
    wire.attrib.update(
        name="wire",
        type="capsule",
        size=str(CABLE),
        rgba=".32 .39 .45 1",
        fromto=xyz((-1, 0, -CABLE, 5, 0, -CABLE)),
    )
    add_cable(root, world, wire)
    rubber_tire(root)

    def box(pos, size, color, solid=False, **kw):
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=xyz(pos),
            size=xyz(size),
            rgba=color,
            contype="9" if solid else "0",
            conaffinity="3" if solid else "0",
            **kw,
        )

    for edge_x, s in ((START, -1), (FINISH, 1)):
        x = edge_x + 1.5 * s
        box((x, 0, -27.009), (1.5, 1.6, 27), ".42 .49 .53 1", True)
        for y in (-0.055, 0.055):
            box((x, y, -0.008), (1.5, 0.043, 0.001), SILVER)
        for y in (-0.38, 0.38):
            box((x, y, -0.008), (1.5, 0.009, 0.001), GOLD)
        for j in range(40):
            box(
                (edge_x + s * 0.035, (j - 19.5) * 0.08, -0.007),
                (0.035, 0.04, 0.002),
                GOLD if j % 2 else DARK,
            )
        for y in (-1.35, 1.35):
            box((x, y, 0.025), (1.5, 0.035, 0.034), SILVER)
            for i in range(4):
                box((edge_x + s * (0.12 + 0.75 * i), y, 0.19), (0.016, 0.016, 0.18), DARK)
            box((x, y, 0.36), (1.5, 0.012, 0.012), SILVER)
    city(root, world, box)
    return ET.tostring(root, encoding="unicode")


def city(root, world, box):
    # Visual skyline. Only the two roofs, the cable and street are colliders.
    sub = ET.SubElement
    root.find(".//texture[@type='skybox']").attrib.update(rgb1=".19 .41 .64", rgb2=".86 .92 .95")
    root.find("visual/rgba").set("haze", ".76 .85 .9 1")
    root.find(".//light").attrib.update(dir=".35 -.3 -1", diffuse=".46 .44 .41", castshadow="false")
    asset = root.find("asset")
    for i in range(4):
        name = f"glass{i}"
        sub(asset, "texture", name=name, type="cube", builtin="flat", width="256", height="1536")
        sub(asset, "material", name=name, texture=name, specular=".18", shininess=".35")
    rng = np.random.default_rng(457)
    box((0, 0, -54.12), (90, 90, 0.1), ".13 .18 .22 1", True)
    for j in range(-5, 6):
        for k in range(-5, 6):
            if j == 0 and k == 0:
                continue
            x, y = 10 * j + 1.5, 10 * k
            h = rng.uniform(15, 52)
            if abs(j) + abs(k) == 1:
                h = rng.uniform(36, 48)
            if (j, k) in [(-1, 1), (1, -1), (-2, -1), (0, 2), (2, 1)]:
                h = rng.uniform(55, 62)
            a, b = rng.uniform(2.1, 3.8, 2)
            z = h - 54
            material = f"glass{rng.integers(4)}"
            n = math.ceil(h / 7)
            for level in range(n):
                box((x, y, z - h * (level + 0.5) / n), (a, b, h / (2 * n)), "1 1 1 1", material=material)
            box((x, y, z), (a + 0.07, b + 0.07, 0.09), ".44 .50 .55 1")
            box((x - 0.3, y, z + 0.38), (a * 0.54, b * 0.55, 0.35), ".31 .4 .48 1")
            for s in (-1, 1):
                box((x + s * a * 0.34, y, z + 0.88), (0.36, 0.68, 0.19), ".65 .71 .73 1")
            if (j + k) % 3 == 0:
                box((x, y, z + 1.8), (0.045, 0.045, 1.2), DARK)
                box((x, y, z + 3), (0.075, 0.075, 0.1), "1 .12 .04 1")
    for i in range(-5, 6):
        for k in range(-5, 6):
            box((10 * i + 6.5, 10 * k, -54), (0.06, 4, 0.01), GOLD)
            box((10 * i + 1.5, 10 * k + 5, -54), (4, 0.06, 0.01), GOLD)
    # Glass curtain walls under the rooftop ledges.
    for edge, s in ((START, -1), (FINISH, 1)):
        for level in range(18):
            box(
                (edge + s * 1.5, 0, -1.62 - 3 * level), (1.515, 1.615, 1.5), "1 1 1 1", material="glass1"
            )
        box((edge + s * 1.5, 0, -0.082), (1.52, 1.62, 0.035), DARK)
        for y in (-0.93, 0.93):
            box((edge + s * 0.12, y, 0.051), (0.07, 0.07, 0.06), DARK)
            sub(
                world,
                "geom",
                type="cylinder",
                pos=xyz((edge + s * 0.12, y, 0.145)),
                size=".037 .035",
                rgba="1 .13 .03 1",
                contype="0",
                conaffinity="0",
            )


def windows(m):
    """Fill cube faces with deterministic glass, mullions and lit offices."""
    rng = np.random.default_rng(701)
    for i, color in enumerate([[46, 79, 105], [35, 57, 83], [73, 103, 121], [90, 107, 118]]):
        tex = m.texture(f"glass{i}")
        pixels = np.empty((6, 256, 256, 3), dtype=np.uint8)
        for face in pixels:
            tint = rng.uniform(0.77, 1.24, (8, 16, 1)) * color
            tint *= np.linspace(1.3, 0.67, 8)[:, None, None]
            tint[rng.random((8, 16)) < 0.08] = [229, 183, 116]
            face[:] = tint.repeat(32, 0).repeat(16, 1)
            face[:, ::16] = [27, 43, 58]
            face[::32] = [25, 39, 51]
            face[1::32] = [120, 140, 155]
        start = m.tex_adr[tex.id]
        m.tex_data[start : start + pixels.size] = pixels.ravel()
    m.vis.map.fogstart = 1.5
    m.vis.map.fogend = 21
    m.vis.rgba.fog[:] = [0.73, 0.83, 0.9, 1]
    m.vis.headlight.ambient[:] = 0.42
    m.vis.headlight.diffuse[:] = 0.42


class WireRide(Ride):
    def __init__(self, reverse):
        self.reverse_start = reverse
        super().__init__("beam", scene_xml=highwire_scene())
        self.m.opt.timestep = 0.005 / 3
        # BAM writes friction and damping into the model, which survives mj_resetData.
        # Initialize those rows before the first solve and restore them on restart.
        super().reset()
        self.bam.update()
        self.friction = self.m.dof_frictionloss.copy()
        self.damping = self.m.dof_damping.copy()

    def step(self, target):
        # Resolve cable contacts at 600 Hz while keeping the 200 Hz motor loop.
        self.delay.command = target
        for _ in range(4):
            self.delay.apply(self.bam)
            self.bam.update()
            mj.mj_step(self.m, self.d, nstep=3)

    def reset(self, seed=0, phase=0):
        self.m.dof_frictionloss[:] = self.friction
        self.m.dof_damping[:] = self.damping
        super().reset(seed, phase)
        if self.reverse_start:
            # Start on the far roof facing +X. Changing speed never resets the rig.
            for name in ("vehicle", "trunk_base_freejoint", "beam_free"):
                self.d.joint(name).qpos[0] += START + FINISH
            mj.mj_forward(self.m, self.d)


def make_ride(speed=SPEED):
    r = WireRide(speed < 0)
    r.policy = load_policy("highwire")
    r.m.stat.extent = 1.5
    windows(r.m)
    return r


class FallCamera:
    """Keep the eye fixed while aiming at the falling trunk."""

    def __init__(self):
        self.started = None

    def initialize(self, cam, ride):
        cam.lookat[2] = 0.22
        self.update(cam, ride)

    def restore(self, cam):
        if self.started is not None:
            cam.distance, cam.azimuth, cam.elevation, cam.lookat[2] = self.previous
            self.started = None

    def update(self, cam, ride):
        d = ride.d
        trunk = d.qpos[:3]
        if self.started is None:
            if ride.upright() >= 0.8 and trunk[2] >= 0.06:
                # Keep both anchors in the shot while following part of the ride.
                cam.lookat[:2] = (0.75 * (START + FINISH) / 2 + 0.25 * trunk[0], trunk[1])
                return False
            self.started = d.time
            self.previous = cam.distance, cam.azimuth, cam.elevation, cam.lookat[2]
            az, el = np.radians([cam.azimuth, cam.elevation])
            forward = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
            self.eye = cam.lookat - cam.distance * forward

        # MuJoCo derives the eye from lookat and distance. Adjust both as
        # the duck drops, keeping the same world-space camera position.
        dx, dy, dz = trunk - self.eye
        cam.lookat[:] = trunk
        cam.distance = math.hypot(dx, dy, dz)
        cam.azimuth = math.degrees(math.atan2(dy, dx))
        cam.elevation = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        return d.time < self.started or d.time - self.started >= 2.0 - 1e-8


class Crossing(RideCommands):
    def __init__(self, ride, speed=SPEED):
        super().__init__(ride, speed, 0)
        self.max_speed = 0.25
        self.speed_step = 0.05
        self.max_yaw = 0

    def status(self):
        return (
            f"Request {self.speed:.3f} m/s | estimated speed {self.estimates[0]:+.3f} m/s"
            f" | estimated offset {self.memory[6]:.2f} m"
        )


def trial(seed=0, record=None, speed=DEMO_SPEED, *, policy=None, wait_ticks=0, gap_ticks=0):
    """Run a launch or replay two up-arrow presses after balancing at rest."""
    delayed = bool(wait_ticks or gap_ticks)
    if delayed and (speed != 0.1 or min(wait_ticks, gap_ticks) < 0):
        raise ValueError("Two up-arrow presses require +0.10 m/s and nonnegative delays")
    r = make_ride(speed)
    if policy is not None:
        r.policy = policy
    r.reset(seed)
    cmd = Crossing(r, 0.0 if delayed else speed)
    d = r.d
    peak = 0
    arrival = None
    wire_ids = {r.m.geom(f"segment{i}").id for i in range(LINKS)}
    sag = 0
    tread_id = r.m.geom("tread").id
    contacts = 0
    grip = 0
    settled = []
    steps = 500 if speed == 0 else max(1100, int(50 * (6 + 3.2 / abs(speed))))
    steps += wait_ticks + gap_ticks
    start_x = d.body("crank").xpos[0]
    drift = 0
    for i in range(steps):
        if delayed:
            if i == wait_ticks:
                cmd.key("up")
            if i == wait_ticks + gap_ticks:
                cmd.key("up")
        cmd.step()
        x, y, z = d.body("crank").xpos
        drift = max(drift, abs(x - start_x))
        sag = max(sag, -d.body(f"strand{LINKS // 2}").xpos[2] - CABLE)
        if START < x < FINISH:
            contacts += any(tread_id in ct.geom and wire_ids.intersection(ct.geom) for ct in d.contact)
        grip = max(grip, np.linalg.norm(d.body("beam").xpos - d.site("bite").xpos))
        if i >= steps - 100:
            settled.append(x)
        peak = max(peak, abs(y))
        if record is not None:
            record(r, i)
        if r.upright() < 0.8 or z < -0.10 or abs(y) > 0.03 or abs(d.time - 0.02 * (i + 1)) > 0.001:
            break
        if (x <= START if speed < 0 else x >= FINISH) and arrival is None:
            arrival = d.time
    print(
        f"seed {seed} elapsed {d.time:.2f}s arrival {arrival or 0:.2f}s x {x:.3f} m max lateral {peak * 1000:.2f} mm estimated {cmd.memory[6]:.3f} m upright {r.upright():.3f}",
        flush=True,
    )
    print(
        f"Midpoint sag {1000 * sag:.1f} mm | loaded wire ticks {contacts} | peak grip offset {1000 * grip:.2f} mm | final 2s travel range {np.ptp(settled) if settled else 0:.4f} m"
    )
    if speed == 0:
        print(f"Stationary test | peak displacement {1000 * drift:.1f} mm")
        return bool(
            len(settled) == 100 and drift < 0.05 and peak < 0.005 and grip < 0.005 and r.upright() > 0.9
        )
    return bool(
        arrival is not None
        and len(settled) == 100
        and (max(settled) < START if speed < 0 else min(settled) > FINISH)
        and np.ptp(settled) < 0.05
        and peak < 0.005
        and contacts > 400
        and grip < 0.005
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("vehicle", nargs="?", choices=["highwire"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test", action="store_true")
    p.add_argument(
        "--speed", type=float, default=SPEED, help="Initial m/s, negative starts on the far roof"
    )
    args = p.parse_args()
    if not -0.25 <= args.speed <= 0.25:
        p.error("Use --speed between -0.25 and 0.25 m/s")
    if args.test:
        raise SystemExit(0 if trial(args.seed, speed=args.speed) else 1)
    ride = make_ride(args.speed)
    ride.reset(args.seed)
    view(ride, args.seed, Crossing(ride, args.speed), camera=CAMERA, fog=True, fall_camera=FallCamera())
