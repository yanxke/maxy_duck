"""Build self-contained handlebar policies. Only needed for offline export.
Run with the simulator Python plus onnx. All runtime inputs are double vectors.
"""

import math
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
from ride import HERE, Ride
from cycle_parameters import BIKE_BALANCE, BIKE_SLOW, TRIKE_STEER

# High-speed feedback fitted with delayed servos, alternating left and right.
HIGH = [
    50.21221256480578,
    6.7255619668394075,
    -0.4724417608135328,
    -0.19832749512192338,
    0.06242502287362315,
    1.2328474615908867,
    -0.5862425161525945,
    0.1920325579360761,
    0.7576646066586454,
    1.4613151882884012,
]
REVERSE = [
    -39.16494006859264,
    -4.6448511873478555,
    1.4603976773711156,
    0.06486467929485504,
    -0.02287520354327121,
    1.0,
    0.588783402150233,
    1.6766224438986104,
    -0.07038753271982219,
    -0.24278005467601638,
]


class Graph:
    def __init__(self):
        self.nodes = []
        self.params = []

    def constant(self, value):
        name = f"c{len(self.params)}"
        self.params.append(nh.from_array(np.asarray(value), name))
        return name

    def op(self, kind, *args, name=None, **kw):
        inputs = [
            a if isinstance(a, str) else self.constant(np.atleast_1d(a).astype(np.float64)) for a in args
        ]
        out = name or f"v{len(self.nodes)}"
        self.nodes.append(h.make_node(kind, inputs, [out], **kw))
        return out

    def pick(self, x, i):
        return self.op("Gather", x, self.constant(np.atleast_1d(i).astype(np.int64)), axis=0)

    def cat(self, *args, name=None):
        return self.op("Concat", *args, axis=0, name=name)

    def as_float(self, x):
        return self.op("Cast", x, to=1)

    def rounded(self, x):
        return self.op("Cast", self.as_float(x), to=11)

    def atan2(self, y, x):
        # atan2 via quadrant reduction. Only use Atan on [-1,1].
        op = self.op
        a, b = op("Abs", x), op("Abs", y)
        ratio = op("Div", op("Min", a, b), op("Max", a, b, 1e-15))
        angle = op("Cast", op("Atan", self.as_float(ratio)), to=11)
        angle = op("Where", op("Greater", b, a), op("Sub", math.pi / 2, angle), angle)
        angle = op("Where", op("Less", x, 0), op("Sub", math.pi, angle), angle)
        return op("Where", op("Less", y, 0), op("Neg", angle), angle)

    def observer(self, kind):
        with np.load(HERE / f"policies/ride-{kind}-observer.npz") as data:
            z = self.op("Div", self.op("Sub", "sensors", data["mean"]), data["scale"])
            z = self.op("Max", -8, self.op("Min", 8, z))
            pair = self.op("Mul", self.pick(z, data["i"]), self.pick(z, data["j"]))
            return self.op("MatMul", self.cat(1, z, pair), data["weights"])

    def lookup(self, table, phase):
        # Repeated end point permits continuous interpolation over the phase wrap.
        op = self.op
        index = op(
            "Mul", op("Where", op("Less", phase, 0), op("Add", phase, math.tau), phase), 64 / math.tau
        )
        base = op("Floor", index)
        frac = op("Sub", index, base)

        def row(i):
            return op(
                "Reshape",
                op("Gather", table, op("Cast", i, to=7), axis=0),
                self.constant(np.array([15], np.int64)),
            )

        return op("Add", row(base), op("Mul", frac, op("Sub", row(op("Add", base, 1)), row(base))))


def build(r):
    bike = r.kind == "bicycle"
    g = Graph()
    op, pick, cat = g.op, g.pick, g.cat

    def add(*args):
        return op("Sum", *args)

    def sub(x, y):
        return op("Sub", x, y)

    def mul(x, y):
        return op("Mul", x, y)

    def div(x, y):
        return op("Div", x, y)

    def low(*args):
        return op("Min", *args)

    def high(*args):
        return op("Max", *args)

    def absval(x):
        return op("Abs", x)

    def choose(cond, a, b):
        return op("Where", cond, a, b)

    def clip(x, lo, hi):
        return high(lo, low(x, hi))

    def sat(x, b):
        return clip(x, op("Neg", b), b)

    def sensor(i):
        return pick("sensors", i)

    cmd, yaw, jaw = [pick("command", i) for i in range(3)]
    ticks, v, rate, integral, prev, heading, estimated = [pick("memory", i) for i in range(7)]
    if bike:
        # Launch upright before accelerating. Slow down progressively for turns.
        forward = op("Greater", cmd, 0)
        initial = choose(forward, low(cmd, 0.4), cmd)
        v = choose(op("Equal", ticks, 0), initial, v)
        corner = sub(0.65, mul(0.19, low(1, div(absval(yaw), 0.20))))
        ramp = add(0.4, mul(0.21, high(0, sub(div(ticks, 50), 1.2))))
        goal = choose(forward, low(cmd, corner, ramp), cmd)
        v = add(v, choose(forward, clip(sub(goal, v), -0.0035, 0.005), sat(sub(goal, v), 0.014)))
    else:
        v = add(v, sat(sub(cmd, v), 0.014))
    reverse = op("Less", v, 0)
    speed = absval(v)
    obs = g.observer(r.kind)
    if bike:
        obs = choose(reverse, g.observer("bicycle-reverse"), obs)
    phase = g.atan2(pick(obs, 0), pick(obs, 1))
    actual = pick(obs, 2)
    yaw_rate = div(
        add(mul(sensor(1), sensor(4)), mul(sensor(2), sensor(5))),
        high(0.1, add(mul(sensor(1), sensor(1)), mul(sensor(2), sensor(2)))),
    )
    estimated = add(estimated, div(yaw_rate, 50))
    err = sub(v, g.rounded(actual))
    integral = choose(op("Greater", speed, 0.02), sat(add(integral, mul(0.03, err)), 0.14), 0)
    lead = sat(add(mul(1.3, v), mul(0.15, sat(div(v, 0.08), 1)), integral, mul(0.85, err)), 1.4)
    table = g.constant(np.vstack([r.table, r.table[0]]))
    pos = g.lookup(table, phase)
    tangent = div(sub(g.lookup(table, add(phase, 0.11)), g.lookup(table, sub(phase, 0.11))), 0.22)
    targets = add(g.rounded(pos), mul(g.rounded(tangent), lead))
    if bike:
        slow = op("Less", v, 0.36)
        gains = choose(reverse, REVERSE, choose(slow, BIKE_SLOW, BIKE_BALANCE))
        gains = mul(
            gains,
            choose(op("And", slow, op("Not", reverse)), [1, 0.9] + [1] * 8, [0.96, 0.95] + [1] * 8),
        )
        mix = clip(div(sub(v, 0.43), 0.32), 0, 1)
        gains = add(mul(gains, sub(1, mix)), mul(HIGH, mix))
        a, b, c, e, f, h1, k, j, l, o = [pick(gains, i) for i in range(10)]
        limit = mul(0.65, speed)
        bound = choose(reverse, low(limit, 0.095), low(mul(0.45, v), 0.20))
        step = div(limit, choose(reverse, 55, 80))
        rate = choose(
            op("GreaterOrEqual", ticks, 51), add(rate, sat(sub(sat(yaw, bound), rate), step)), rate
        )
        heading = add(heading, div(rate, 50))
        delta = sub(heading, estimated)
        error = sub(delta, mul(math.tau, op("Round", div(delta, math.tau))))
        roll = add(mul(a, g.rounded(sensor(1))), mul(b, g.rounded(sensor(3))))
        lean = mul(roll, op("Pow", div(0.45, high(speed, 0.32)), h1))
        prev = sat(
            add(
                lean,
                mul(c, sensor(13)),
                mul(e, sensor(28)),
                f,
                mul(prev, k),
                mul(j, g.rounded(yaw_rate)),
                mul(l, rate),
                mul(o, error),
            ),
            0.85,
        )
    else:
        rate = add(rate, sat(sub(yaw, rate), 0.05))
        curvature = sat(div(rate, high(speed, 0.07)), 1.45)
        gain, cubic, deadband, trim = TRIKE_STEER
        angle = add(
            mul(curvature, add(gain, mul(cubic, mul(curvature, curvature)))),
            mul(deadband, op("Tanh", mul(10, curvature))),
        )
        wanted = sub(trim, mul(sat(angle, 0.88), sat(div(v, 0.07), 1)))
        prev = add(prev, sat(sub(wanted, prev), 0.03))
    targets = cat(pick(targets, range(7)), prev, pick(targets, 8), jaw, pick(targets, range(10, 15)))
    trim = r.kinematics(0.002) - r.table
    preload = g.lookup(g.constant(np.vstack([trim, trim[0]])), phase)
    op(
        "Max",
        r.limits[:, 0],
        low(r.limits[:, 1], add(targets, mul(2.5 if bike else 2.0, preload))),
        name="targets",
    )
    cat(add(ticks, 1), v, rate, integral, prev, heading, estimated, name="next_memory")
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
    for kind in ("bicycle", "tricycle"):
        (HERE / f"policies/ride-{kind}.onnx").write_bytes(build(Ride(kind)))
