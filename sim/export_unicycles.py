"""Offline export of the complete unicycle controllers, including state estimation."""

import math
import numpy as np
import onnx
from onnx import helper as h
from export_cycles import Graph
from ride import Ride, HERE, wheel_radius

# Roll, roll rate, head yaw and rate, trim, head roll feedback, previous
# target, body yaw rate, then four pedal gains (bias, pitch, pitch rate, speed).
REVERSE = {
    "unicycle": np.array(
        [
            -43.918159715187755,
            -14.764573815963963,
            2.388836011958864,
            0.07501100601363565,
            -0.2637179750575838,
            0.05728834930752169,
            -0.26658335772078745,
            -1.1295580928771938,
            0.08974259067979314,
            15.334016815412268,
            1.2009915026500373,
            4.991629020304256,
        ]
    ),
}


BEAM_PEDAL = [
    0.1394249258367463,
    1.900968077708252,
    11.218597057680881,
    1.07633766521924,
    5.459512939060977,
    -0.20306254247835248,
    -0.10841740621724864,
    0.02644949713008357,
    -0.6357842758859084,
    0.08895868907860209,
    0.004623782868718236,
]
BEAM_BALANCE = [
    80.76543734804218,
    0.1395456697848553,
    -6.788455158258698,
    -0.37965070572523907,
    0.25042789080636696,
    -0.033821786799318514,
    -1.492142579890083,
    0.07913285353590095,
    0.0051386512674401336,
    0.00010241896933853127,
    -0.2028005025437467,
    -0.06360675838782844,
    -0.016213775119090675,
]
BARE_PEDAL = [
    -0.8869398646309813,
    9.145452802780772,
    0.7639932396177511,
    4.102237108870806,
    -0.06285002626521531,
    -0.1183691989290298,
]
BARE_BALANCE = [
    104.31446154974071,
    11.733051577384781,
    -0.6233947460095343,
    -0.22175226910851198,
    -0.038812498132998655,
    -0.4427078069940753,
    0.4663737634515858,
    0.32,
]


WIRE_FORWARD = (0.09, 0.16, -0.5)
WIRE_REVERSE = (0.06, 0.12, 0.0)
# Head roll and roll-rate gains, then the pedal distance to start shifting weight.
WIRE_HIPS = ((0.06, 0.004, 1.60), (0.06, 0.004, 2.35), (0.12, -0.004, 2.35))


def build(r, *, highwire=False, forward=WIRE_FORWARD, reverse=WIRE_REVERSE, hips=WIRE_HIPS):
    g = Graph()

    # Scalar/vector expressions below only emit graph nodes during export.
    class Expr:
        def __init__(self, name):
            self.name = name

        def __add__(self, x):
            return op("Add", self, x)

        __radd__ = __add__

        def __mul__(self, x):
            return op("Mul", self, x)

        __rmul__ = __mul__

        def __sub__(self, x):
            return op("Sub", self, x)

        def __rsub__(self, x):
            return op("Sub", x, self)

        def __neg__(self):
            return op("Neg", self)

        def __truediv__(self, x):
            return op("Div", self, x)

        def __abs__(self):
            return op("Abs", self)

        def __lt__(self, x):
            return op("Less", self, x)

        def __gt__(self, x):
            return op("Greater", self, x)

        def __getitem__(self, i):
            return Expr(g.pick(self.name, i))

    def op(kind, *xs, **kw):
        return Expr(g.op(kind, *[x.name if isinstance(x, Expr) else x for x in xs], **kw))

    def choose(cond, a, b):
        return op("Where", cond, a, b)

    def clip(x, lo, hi):
        return op("Max", lo, op("Min", x, hi))

    def sat(x, lim):
        return clip(x, -lim, lim)

    def unit(x):
        return clip(x, 0, 1)

    def cat(*args, **kw):
        return op("Concat", *args, axis=0, **kw)

    def wrap(x, period):
        return x - period * op("Round", x / period)

    def rounded(x):
        return Expr(g.rounded(x.name))

    # The final slots hold reference phase and hold time for the beam,
    # or previous yaw target, filtered yaw and heading error without it.
    ticks, v, rate, last, m4, m5, m6 = [Expr("memory")[i] for i in range(7)]
    speed, yaw, jaw = [Expr("command")[i] for i in range(3)]
    sensors = Expr("sensors")
    pitch, roll, up, wx, wy, wz = [sensors[i] for i in range(6)]
    pitch = -pitch
    y, b, dy, db = [sensors[i] for i in (13, 14, 28, 29)]
    yaw_rate = (roll * wy + up * wz) / op("Max", 0.1, roll * roll + up * up)
    obs = Expr(g.observer(r.kind))
    phase = Expr(g.atan2(obs[0].name, obs[1].name))
    crank = last + wrap(phase - last, math.tau)
    crank_rate, actual = obs[2], obs[3]
    sine, cosine = [op("Cast", op(k, op("Cast", 2 * phase, to=1)), to=11) for k in ("Sin", "Cos")]
    table = g.constant(np.vstack([r.table, r.table[:2]]))

    def lookup(a):
        return Expr(g.lookup(table, a.name))

    pose = rounded(lookup(phase))
    tangent = rounded((lookup(phase + 0.11) - lookup(phase - 0.11)) / 0.22)
    neck = pose[5]
    if highwire:
        # Direct drive: unwrap pedal phase inferred from the duck's encoders.
        # Stop on either roof, but allow a new request back across the span.
        assert r.kind == "beam"
        # Use the unused steering memory to latch the midpoint head encoder.
        # Offset by one to distinguish all joint angles from the unset zero.
        midpoint = choose(m6 < 1.57, 0, choose(rate < 0.5, b + 1, rate))
        rate = rate * 0
        # The initial signed request selects the launch roof. Integrate
        # signed crank motion rather than reading the simulated wheel.
        origin = choose(ticks < 1, choose(speed < 0, 3.14, 0), m6)
        m6 = origin + (crank - last) * wheel_radius(r.kind)
        speed = clip(speed, choose(m6 < -0.08, 0, -0.25), choose(m6 > 3.0, 0, 0.25))
        yaw = yaw * 0
    if r.kind == "beam":
        # Launch, speed reversals and steering envelope.
        pull = 1.5 + 0.5 * unit((-v - 0.24) / 0.18)
        goal = speed * choose(speed < 0, 1.2 + 0.2 * unit((-speed - 0.2) / 0.1), 1.25)
        goal = clip(
            goal, -0.56 + 0.14 * unit((abs(yaw) - 0.08) / 0.42), 0.5 - 0.125 * unit(abs(yaw) / 0.1)
        )
        delta = goal - v
        direction = op("Sign", delta)
        ramp = choose(
            ticks < 113,
            0.006,
            clip(0.0074 - 0.4 * ((pitch + 0.017) * direction - 0.025), -0.008, 0.0074),
        )
        v = v + direction * op("Min", abs(delta), ramp)
        rate = rate + choose(ticks < 91, 0, sat(yaw - rate, 0.5 / 95))
        A, B, C, D, E, F, G, H, J, K, L = BEAM_PEDAL
        lead = sat(
            A - B * v + C * pitch + D * wy + E * actual + F * sine + G * cosine + H * crank_rate, 3
        )
        neck = neck + sat(J * pitch + K * wy + L * (actual - v), 0.28)
        a, l, hb, j, k, c, e, f, n, t, u, m, o = BEAM_BALANCE
        tight = unit((abs(rate) - 0.16) / 0.14)
        phi = roll - 0.123 * b - 0.047 * y + 0.0019
        bank = sat(-a * (phi + l * obs[4]) + hb * b + j * db + k * wz + c * dy + e * y, 0.4)
        blend = choose(v < 0, unit((abs(rate) - 0.08) / 0.42), abs(rate) * 2)
        offset = (
            -choose(v < 0, 0.39, 0.46)
            * (1 + tight * (choose(v < 0, 1.05, 0.95) - 1))
            * 2
            * rate
            * sat(v / 0.18, 1)
        )
        steer = sat(rate / 0.08, 1) * 2.3 * unit(-v / 0.2) + 0.35 * unit(-v / 0.4)
        correction = steer * (f + n * sine + t * cosine + u * pitch + m * wy)
        head = sat(o * b + choose(v < 0, (1 - blend) * correction + blend * offset, offset), 0.6)
        bank = sat(bank + 0.5 * blend * y, 0.4)

        if highwire:
            # Estimate the grade from pedal odometry. Fade out on both roofs.
            bias, slope, feedback = (choose(v < 0, rev, fwd) for rev, fwd in zip(reverse, forward))
            span = unit((m6 - 0.12) * 4) * unit((3.02 - m6) * 4)
            grade = span * sat((m6 - 1.57) * 0.8, 1)
            correction = bias + slope * grade + feedback * (actual - v * 0.81)
            # Dampen pitch oscillations on the forward climb, then hand off to the stop.
            climb = unit((m6 - 1.55) * 2) * (-1 * (actual - 0.14) + 4 * pitch + 0.3 * wy)
            correction = correction + choose(v > 0, climb * unit((3 - m6) * 6), 0)
            lead = sat(lead + unit(ticks / 80) * unit(abs(v) * 15) * correction, 3)

        # Capture a nearby stationary pedal phase and ease into the hold gains.
        capture = choose(m6 > 3, 0.10, 0.06) if highwire else 0.06
        holding = op("And", abs(speed) + abs(v) < 1e-8, op("Or", m5 > 0, abs(actual) < capture))
        m4 = choose(m5 > 0, m4, crank)
        m5 = choose(holding, m5 + 1, 0)
        travel = (crank - m4 - wrap(-0.25 - m4, math.pi) * unit(m5 / 80)) * wheel_radius(r.kind)
        hold = (
            0.129467
            + 14.183959 * pitch
            + 0.660157 * wy
            + 10.743311 * actual
            + 0.089209 * sine
            - 0.012667 * cosine
            + 0.016745 * crank_rate
            + 9.271885 * travel
        )
        lead = lead + unit(m5 / 12) * (sat(hold, 2) - lead)
        neck = neck + unit(m5 / 12) * (
            pose[5] + sat(-0.595735 * pitch + 0.073435 * wy + 0.047019 * actual, 0.28) - neck
        )
    else:
        v = choose(
            ticks < 1, choose(speed < 0, -0.3, 0.3), v + choose(ticks > 60, sat(speed - v, 0.0012), 0)
        )
        rev = v < 0
        pull = choose(rev, 0.5, 0.34990810980491277)
        rate = rate + choose(
            ticks < choose(rev, 70, 45), 0, sat(yaw - rate, choose(rev, 0.5 / 60, 0.5 / 30))
        )
        m5 = m5 + 0.06 * (y - m5)
        m6 = m6 + choose(rev, 0.002 * rate, 0) - 0.02 * yaw_rate
        error = op("Cast", op("Sin", op("Cast", m6, to=1)), to=11)
        z = unit((ticks - 35) / 55)
        a, b1, c, e, f, hb, k, j, bias, p, q, s = REVERSE["unicycle"].tolist()
        reverse_lead = (
            bias
            - 0.048269913 * z
            + p * pitch
            + q * wy
            + s * actual
            - 0.03 * sine
            - 0.049 * cosine
            + 0.006 * crank_rate
        )
        reverse_head = (
            a * roll
            + b1 * wx
            + (c + 0.141572214 * z) * y
            + e * dy
            + f
            + (0.22912336 + 0.1 * (error - 0.17 * y)) * z
            + m4 * k
            + (j + 0.054401955 * z) * wz
        )
        reverse_bank = hb * wx + z * (-0.19620155 - 0.10934301 * y)
        bias, p, q, s, sn, cs = BARE_PEDAL
        forward_lead = (
            bias + p * pitch + q * wy + s * actual + sn * sine + cs * cosine + 0.006 * crank_rate
        )
        a, b1, c, e, hb, k, j, gain = BARE_BALANCE
        forward_head = (
            a * roll
            + b1 * wx
            + c * y
            + e * dy
            + 0.16220516194351264
            + 0.3356956767746163 * m5
            - 1.25 * gain * rate
            + m4 * k
            + j * wz
        )
        head = m4 = sat(choose(rev, reverse_head, forward_head), 1.5)
        bank = sat(choose(rev, reverse_bank, hb * wx), 0.38)
        lead = choose(rev, sat(reverse_lead, 1.4), sat(forward_lead, 2)) + 1.65 * (
            choose(rev, -0.3, 0.3) - v
        )

    legs = pose + tangent * lead
    if highwire:
        kp, kd, onset = (
            choose(midpoint < 1.08, low, choose(midpoint < 1.09, mid, high))
            for low, mid, high in zip(*hips)
        )
        lean = choose(v > 0, unit((m6 - onset) * 3) * (kp * b + kd * db), 0)
        legs = legs + lean * np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], float)
        rate = midpoint
    target = cat(legs[range(5)], neck, pose[6], head, bank, jaw, legs[range(10, 15)])
    trim = r.kinematics(0.002) - r.table
    preload = Expr(g.lookup(g.constant(np.vstack([trim, trim[:2]])), phase.name))
    op("Max", r.limits[:, 0], op("Min", r.limits[:, 1], target + pull * preload), name="targets")
    cat(ticks + 1, v, rate, crank, m4, m5, m6, name="next_memory")
    cat(actual, yaw_rate, phase, name="estimates")

    def vi(name, n):
        return h.make_tensor_value_info(name, 11, [n])

    graph = h.make_graph(
        g.nodes,
        r.kind,
        [vi("sensors", 36), vi("command", 3), vi("memory", 7)],
        [vi("targets", 15), vi("next_memory", 7), vi("estimates", 3)],
        g.params,
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=8)
    onnx.checker.check_model(model)
    return model.SerializeToString()


if __name__ == "__main__":
    for kind in ("beam", "unicycle"):
        (HERE / f"policies/ride-{kind}.onnx").write_bytes(build(Ride(kind)))
    (HERE / "policies/ride-highwire.onnx").write_bytes(build(Ride("beam"), highwire=True))
