"""Combine the web pivot and velocity actors into a single simulator policy."""

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

# fit_walk.py final elite means, forward, backward, left, right.
GAITS = [
    [0.42994, 0.01236, 0.0906],
    [-0.39679, 0.04214, 0.12758],
    [-0.001, 0.77988, -0.15643],
    [-0.05501, -0.70801, -0.28639],
]


def combine(pivot, walker):
    nodes, weights = [], []

    def op(kind, *args, **kwargs):
        inputs = []
        for a in args:
            if isinstance(a, str):
                inputs.append(a)
            else:
                name = f"const{len(weights)}"
                weights.append(
                    nh.from_array(
                        np.asarray(a, np.int64 if kind == "Gather" else np.float32),
                        name,
                    )
                )
                inputs.append(name)
        out = f"v{len(nodes)}"
        nodes.append(h.make_node(kind, inputs, [out], **kwargs))
        return out

    def get(x, *idx):
        return op("Gather", x, idx, axis=1)

    def actor(model, prefix, x):
        graph = onnx.compose.add_prefix(model, prefix).graph
        for node in graph.node:
            for i, v in enumerate(node.input):
                if v == graph.input[0].name:
                    node.input[i] = x
        nodes.extend(graph.node)
        weights.extend(graph.initializer)
        return graph.output[0].name

    def limit(x):
        return op("Clip", x, 0.0, 1.0)

    def mul(x, y):
        return op("Mul", x, y)

    def add(x, y):
        return op("Add", x, y)

    def where(c, a, b):
        return op("Where", c, a, b)

    def command(twist):
        return op(
            "Concat", get("obs", *range(48)), twist, get("obs", *range(51, 61)), axis=1
        )

    vx, vy, w, roll = [get("obs", i) for i in (48, 49, 50, 42)]
    # Full keyboard yaw is exact. Filtered waypoint yaw approaches 1 from below.
    full = op("Equal", op("Abs", w), 1.0)
    stationary = op("And", op("Equal", vx, 0.0), op("Equal", vy, 0.0))
    spin = op("And", full, stationary)
    chord = op("And", full, op("Not", stationary))
    c = limit(mul(vx, 4.0))
    side = op("Min", op("Sqrt", limit(op("Sub", 1.0, mul(c, c)))), op("Abs", w))
    rear = op("And", op("Less", vx, 0.0001), op("Greater", op("Abs", w), 0.95))
    fwd = where(chord, 0.0, c)
    back = where(rear, 1.0, limit(mul(vx, -5.0)))
    lateral = where(
        chord, w, add(mul(vy, 6.0), where(rear, 0.0, mul(side, op("Sign", w))))
    )
    yaw = where(full, 0.0, mul(w, where(rear, 0.38, 1.1)))
    mix = op("Concat", fwd, back, limit(lateral), limit(op("Neg", lateral)), axis=1)
    twist = add(op("MatMul", mix, GAITS), mul(yaw, [0, 0, 1]))
    walk = actor(walker, "walk_", command(twist))
    turn = actor(
        onnx.load_from_string(pivot),
        "spin_",
        command(mul(where(spin, w, 0.0), [0, 0, 1])),
    )
    # Reserve the tiny interval (0, 54 micro-radians] for counting brake ticks
    # via the previous roll action. Roll is masked in the pivot network.
    mag = op("Abs", roll)
    timer = op("And", op("Greater", roll, 0.0), op("Less", roll, 0.000055))
    braking = op("Or", timer, op("Greater", mag, 0.03))

    def with_roll(y, r):
        return op("Concat", get(y, *range(8)), r, get(y, *range(9, 14)), axis=1)

    wr = op("Clip", get(walk, 8), -0.029, 0.029)
    walk = with_roll(walk, where(op("Less", op("Abs", wr), 0.000056), 0.0, wr))
    count = where(timer, op("Max", 0.0, op("Sub", roll, 0.000001)), 0.000050)
    brake = with_roll(turn, where(op("Greater", mag, 0.055), get(turn, 8), count))
    where(spin, turn, where(braking, brake, walk))
    nodes[-1].output[0] = "actions"
    graph = h.make_graph(
        nodes,
        "Mad Spin",
        list(walker.graph.input),
        [h.make_tensor_value_info("actions", 1, [1, 14])],
        weights,
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=8)
    onnx.checker.check_model(model)
    return model.SerializeToString()
