# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "onnx"]
# ///
"""Rebuild the Mad Spin web actor from the local ten-frame pivot policy.

Run with uv run sim/mad_spin/export.py OUTPUT.onnx. No Hub access required.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h
from onnx import numpy_helper as nh

# Each term in the original observation was stacked independently. Map
# all ten frames to the current frame and insert zero for each mouth slot.

index = np.r_[0:15, -1, 15:29, -1, 29:43, -1, 43:61, -1]
idx = np.concatenate(
    [np.tile(t, 10) for t in np.split(index, [3, 6, 21, 36, 51, 54, 58, 64])]
)
order = np.r_[9:14, 5:9, 0:5]
sg = np.float32([-1] * 5 + [1, 1, -1, -1] + [-1] * 5)
mi = np.r_[0:6, order + 6, order + 20, order + 34, 48:61]
sign = np.float32(
    np.r_[
        [-1, 1, -1, 1, -1, 1],
        sg,
        sg,
        sg,
        [1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1],
    ]
)

# Generation 10 of the cross-entropy search, with brake slew selected
# separately in the web runtime. Both turn directions share the same actor.
GAINS = [
    15.491428276349739,
    15.741514622489017,
    0.031795637845605,
    0.04,
    1.0184567603653865,
    0.9831991174702748,
    0.9195778312556663,
    0.9951203157388673,
    1.0004401371892016,
    0.9974302157476957,
    0.9823614162578523,
    0.9802511809798682,
    0.9876250906355686,
    0.979733078076944,
    -0.030973602991269757,
    0.03839706612283082,
]


def fold(source):
    g = onnx.load(source).graph
    a = {t.name: nh.to_array(t) for t in g.initializer}
    w = a["mlp.0.weight"].astype(float) / a["onnx::Div_24"]
    b = a["mlp.0.bias"] - w @ a["obs_normalizer._mean"][0]
    # Fold input normalization and the repeated-frame projection into the first affine layer.
    w = w @ np.eye(62)[idx, :61]
    weights = [w, b] + [
        a[f"mlp.{i}.{s}"] for i in [2, 4, 6] for s in ["weight", "bias"]
    ]
    weights[-2] = np.delete(weights[-2], 9, 0)
    weights[-1] = np.delete(weights[-1], 9, 0)
    return weights


def build(base, v):
    (
        left,
        right,
        up,
        down,
        gyro,
        grav,
        vel,
        prev,
        yaw,
        roll,
        pitch,
        knee,
        ankle,
        head,
        lean,
        stride,
    ) = v
    nodes = []
    params = []

    def op(kind, *args, **kw):
        name = "v" + str(len(nodes))
        inputs = []
        for i, t in enumerate(args):
            if isinstance(t, str):
                inputs.append(t)
            else:
                label = name + "_" + str(i)
                params.append(
                    nh.from_array(
                        np.asarray(
                            t,
                            dtype=np.int64
                            if kind == "Gather" and i == 1
                            else np.float32,
                        ),
                        label,
                    )
                )
                inputs.append(label)
        nodes.append(h.make_node(kind, inputs, [name], **kw))
        return name

    def get(x, i):
        return op("Gather", x, i, axis=1)

    cmd = get("obs", [50])
    # Slew-limit the turn request via the previous head roll action.
    prevroll = get("obs", [42])
    desired = op("Mul", cmd, 0.15)
    delta = op("Sub", desired, prevroll)
    step = op("Where", op("Greater", op("Abs", desired), op("Abs", prevroll)), up, down)
    state = op("Add", prevroll, op("Max", op("Neg", step), op("Min", delta, step)))
    neg = op("Less", state, 0.0)
    x = op("Where", neg, op("Mul", get("obs", mi), sign), "obs")
    active = op("Div", op("Abs", state), 0.15)
    x = op(
        "Concat",
        get(x, list(range(48))),
        op("Mul", get(x, [48, 49]), 0.0),
        op("Mul", active, op("Where", neg, right, left)),
        get(x, list(range(51, 61))),
        axis=1,
    )
    scale = np.ones(61)
    scale[:3] = gyro
    scale[3:6] = grav
    scale[20:34] = vel
    scale[34:48] = prev
    scale[42] = 0
    weights = [t.copy() for t in base]
    weights[0] *= scale
    for i in range(4):
        x = op("Gemm", x, weights[i * 2], weights[i * 2 + 1], transB=1)
        if i < 3:
            x = op("Elu", x)
    pair = [yaw, roll, pitch, knee, ankle]
    x = op("Mul", x, pair + [head] * 3 + [0] + pair)
    x = op(
        "Add",
        x,
        op("Mul", active, [0, lean, stride, 0, 0, 0, 0, 0, 0, 0, lean, -stride, 0, 0]),
    )
    x = op("Where", neg, op("Mul", get(x, order), sg), x)
    x = op("Add", x, op("Mul", state, np.eye(14)[8]))
    nodes[-1].output[0] = "actions"

    def vi(n, s):
        return h.make_tensor_value_info(n, 1, [1, s])

    model = h.make_model(
        h.make_graph(nodes, "Mad Spin", [vi("obs", 61)], [vi("actions", 14)], params),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=8,
    )
    return model.SerializeToString()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    policy = Path(__file__).resolve().parents[1] / "policies/turn-pivot-50.onnx"
    from combine import combine

    gains = GAINS.copy()
    gains[3] = 0.024  # brake slew for the return to standing
    model = combine(build(fold(policy), gains), onnx.load(policy.with_name("velstand.onnx")))
    onnx.checker.check_model(model)
    args.output.write_bytes(model)
