"""Fit rhythmic paddling policies by cross-entropy search and export to ONNX."""

import argparse
import math
import multiprocessing as mp
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h
from ride import RideCommands, load_policy
from kayak import Kayak, POSE
from export_cycles import Graph
from evaluate_kayak import seat_motion

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "policies/ride-kayak.onnx"
# Frequency, yaw amplitude, neck, recovery pitch, pitch amplitude, phase lead,
# lateral roll, third yaw harmonic.
INITIAL = np.array(
    [[0.32, 1.45, 0.12, -0.53, 1.73, 0.40, 0, 0], [0.32, 1.45, 0.12, -0.53, 1.73, -0.40, 0, 0]]
)
# Fitted on the single-blade prototype, followed by steering calibration.
FITTED = np.array(
    [
        [
            0.35978015561446586,
            1.5113874753044396,
            0.18977030477127993,
            -0.34602192413553085,
            1.9610345687796866,
            0.680018055875711,
            0.14941110442689193,
            -0.02141761296632549,
        ],
        [
            0.49417389270722495,
            1.556848156800184,
            0.2898927920191371,
            -0.3518565523606725,
            1.8332713548225004,
            -0.7389039100514294,
            0.11386329605575735,
            0.08593844172106047,
        ],
    ]
)
SIGMA = np.array([0.05, 0.14, 0.105, 0.14, 0.19, 0.17, 0.125, 0.09])
LOW = [0.21, 1.0, -0.19, -0.94, 1.05, -0.96, -0.39, -0.21]
HIGH = [0.58, 1.9, 0.45, -0.2, 2.3, 0.96, 0.39, 0.21]


# Pivot: ordinary stroke coefficients plus lead trim, roll bias and depth bias.
PIVOT = np.array(
    [
        0.42814248278683964,
        1.592896299639357,
        0.362628807852086,
        -0.4116648618242246,
        1.5849507883614988,
        0.5826576903255336,
        0.1924912379229408,
        0.13119956985338244,
        0.04774826704404753,
        -0.09377748964537067,
        -0.14358152548295836,
    ]
)
# Paired strokes: frequency, amplitude, neck, pitch, depth, lead, roll,
# same-side recovery reach, recovery pitch offset and sweep correction.
PAIRS = np.array(
    [
        [
            0.46309634604367544,
            1.623970339126463,
            0.17877633230166448,
            -0.32253337339767596,
            1.9344823389551866,
            0.7233308933231261,
            0.23577422982229268,
            0.5649740221228875,
            -0.15498186561733995,
            -0.01365584415241792,
        ],
        [
            0.5252539876319852,
            1.5154808207491364,
            0.3448590204317494,
            -0.26035764960844254,
            1.6972056626281644,
            -0.6088056747383404,
            0.18945161984683406,
            0.4112290207467962,
            0.2251921356126145,
            0.0341815014466202,
        ],
    ]
)


def build(r, params, steering=2.0, feedback=0.28, pivot=PIVOT, pairs=PAIRS):
    g = Graph()
    op = g.op

    def add(*a):
        return op("Sum", *a)

    def mul(a, b):
        return op("Mul", a, b)

    def sub(a, b):
        return op("Sub", a, b)

    def clamp(x, lo, hi):
        return op("Min", hi, op("Max", lo, x))

    def trig(kind, x):
        return op("Cast", op(kind, g.as_float(x)), to=11)

    def sin(x):
        return trig("Sin", x)

    def slew(old, new, limit):
        return add(old, clamp(sub(new, old), -limit, limit))

    ticks, v, w, phase, gain, heading, filtered = [g.pick("memory", i) for i in range(7)]
    speed, yaw, jaw = [g.pick("command", i) for i in range(3)]
    up_y, up_z, gy, gz = [g.pick("sensors", i) for i in (1, 2, 4, 5)]
    gyro = op(
        "Div", add(mul(up_y, gy), mul(up_z, gz)), op("Max", 0.1, add(mul(up_y, up_y), mul(up_z, up_z)))
    )
    filtered = add(filtered, mul(0.02, sub(gyro, filtered)))
    v = slew(v, speed, 0.003)
    w = slew(w, yaw, 0.005)
    heading = clamp(add(heading, mul(0.02, sub(mul(0.70, w), gyro))), -0.6, 0.6)
    turn = clamp(add(mul(steering, w), mul(feedback, heading)), -0.34, 0.34)
    reverse = clamp(sub(0.5, mul(v, 12.5)), 0, 1)
    freq, amp, neck, low, depth, lead, roll, harmonic = [
        add(x, mul(reverse, y - x)) for x, y in zip(*params)
    ]
    strength = clamp(mul(op("Abs", v), 1 / 0.15), 0, 1)
    ready = clamp(mul(ticks, 0.02), 0, 1)
    moving = op("Greater", strength, 0.001)
    # Fade between cruising and opposing strokes as the speed request passes zero.
    blend = mul(clamp(sub(1, mul(25, op("Abs", v))), 0, 1), clamp(mul(50, op("Abs", w)), 0, 1))

    def mix(cruise, spin):
        return add(cruise, mul(blend, sub(spin, cruise)))

    drive_request = op("Or", moving, op("Greater", op("Abs", w), 0.001))
    gain = slew(gain, op("Where", drive_request, 1.0, 0.0), 0.035)
    freq = mul(freq, add(0.51, mul(0.49, strength)))
    pf, pa, pn, pl, pd, pp, pr, ph, trim, tilt, bias = pivot
    direction = clamp(mul(w, 50), -1, 1)
    intensity = clamp(mul(op("Abs", w), 10), 0, 1)
    # Faster reversals at full yaw can walk the handle out of the beak.
    freq = mix(freq, mul(pf, clamp(add(0.1, mul(0.74, intensity)), 0, 0.84)))
    amp, neck, low, depth, roll, harmonic = [
        mix(x, y) for x, y in zip((amp, neck, low, depth, roll, harmonic), (pa, pn, pl, pd, pr, ph))
    ]
    # Clock saturates after launch. States 50 and 51 identify ordinary
    # and paired strokes. Switch only across the bow, never mid-pull.
    request = op("And", op("Greater", op("Abs", speed), 0.125), op("Less", op("Abs", yaw), 0.0625))
    if pairs is None:  # Train the single-stroke baseline separately.
        pairs = PAIRS
        request = op("Less", ticks, -1.0)
    crossing = op("Less", op("Abs", sub(phase, math.tau)), 0.07)
    boundary = op("Or", op("Or", op("Less", phase, 0.078), crossing), op("Less", gain, 0.001))
    paired = op("Where", boundary, op("Cast", request, to=11), op("Max", 0, sub(ticks, 50)))
    next_clock = op("Where", op("Less", ticks, 49), add(ticks, 1), add(50, paired))

    def select(x, y):
        return op("Where", op("Greater", paired, 0.5), y, x)

    # Start at the fitted neck pose for the chosen direction, without
    # sweeping through the other pose during the initial speed ramp.
    backing = op("Where", op("Less", ticks, 50), op("Cast", op("Less", speed, 0.0), to=11), reverse)
    cf, ca, cn, cl, cd, cp, cr, rest, offset, shift = [
        op("Where", op("Greater", backing, 0.9999), y, add(x, mul(backing, y - x)))
        for x, y in zip(*pairs)
    ]
    freq, amp, neck, low, depth, lead, roll = [
        select(x, y)
        for x, y in zip((freq, amp, neck, low, depth, lead, roll), (cf, ca, cn, cl, cd, cp, cr))
    ]
    phase = op("Where", op("Less", gain, 0.001), 0, phase)
    phase = add(phase, op("Where", op("Less", ticks, 50), 0.0, mul(0.02 * math.tau, mul(freq, gain))))
    period = select(math.tau, 2 * math.tau)
    phase = sub(phase, mul(period, op("Floor", op("Div", phase, period))))
    stroke = sin(phase)
    # Paired reach has two peaks with a shorter, same-side recovery between.
    half = sin(mul(0.5, phase))
    recovery = mul(half, half)
    reach = mul(half, add(rest, mul(sub(math.sqrt(2), rest), mul(2, sub(1, recovery)))))
    side = select(stroke, reach)
    drive = mul(ready, gain)
    sweep = mul(
        drive, add(mul(amp, side), select(mul(harmonic, sin(mul(3, phase))), mul(shift, stroke)))
    )
    # Reduce immersion on the inside of the turn without overdriving the opposite blade.
    power = clamp(sub(lead, mul(turn, side)), -0.76, 0.72)
    power = mul(power, clamp(add(0.18, mul(strength, 0.91)), 0, 1))
    # Back-paddle on the inside, pull forward on the outside. The
    # asymmetric entry timing cancels residual forward impulse.
    power = mix(power, add(trim, mul(mul(-pp, direction), clamp(mul(1.6, side), -1, 1))))
    depth = add(depth, mul(blend, mul(bias, mul(direction, side))))
    low = add(low, select(0, mul(offset, recovery)))
    pitch = add(
        low, mul(mul(drive, drive), add(mul(depth, mul(stroke, stroke)), mul(power, sin(mul(2, phase)))))
    )

    def launch(x):
        return add(0.349066, mul(ready, sub(x, 0.349066)))

    bank = mul(sub(mul(2, reverse), 1), clamp(add(mul(1.32, w), mul(0.12, heading)), -0.155, 0.155))
    bank = mix(bank, mul(tilt, direction))
    # Lift the blade clear of the deck to release it over the port side.
    release = clamp(mul(5, sub(jaw, 0.28)), 0, 1)
    pitch = add(pitch, mul(release, sub(-0.3, pitch)))
    sweep = add(sweep, mul(release, sub(1.0, sweep)))
    target = g.cat(
        POSE[:5],
        launch(neck),
        launch(pitch),
        sweep,
        mul(drive, add(mul(roll, side), bank)),
        jaw,
        POSE[10:],
    )
    op("Max", r.limits[:, 0], op("Min", r.limits[:, 1], target), name="targets")
    g.cat(next_clock, v, w, phase, gain, heading, filtered, name="next_memory")
    g.cat(phase, filtered, gyro, name="estimates")

    def vec(name, n):
        return h.make_tensor_value_info(name, 11, [n])

    graph = h.make_graph(
        g.nodes,
        "kayak",
        [vec("sensors", 36), vec("command", 3), vec("memory", 7)],
        [vec("targets", 15), vec("next_memory", 7), vec("estimates", 3)],
        g.params,
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=8)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def init():
    global rig
    rig = Kayak()


def trial(job):
    group, params, seed, speed, yaw, steps = job
    if group == "pivot":
        graph = build(rig, FITTED, pivot=params)
    elif group == "pairs":
        graph = build(rig, FITTED, pairs=[params, params])
    else:
        graph = build(rig, [params, params], 0, 0, pairs=None)
    r = rig
    r.reset(seed)
    r.policy = load_policy("kayak", graph)
    cmd = RideCommands(r, speed, yaw)
    d = r.d
    gap = lean = distance = angle = 0.0
    hits = np.zeros(2)
    entries = []
    last = -100
    peak = slip = 0.0
    headings = []
    for i in range(steps):
        cmd.step()
        h = d.body("kayak")
        rot = h.xmat.reshape(3, 3)
        slip, seated = seat_motion(d, h, rot, slip)
        if not seated:
            break
        distance += 0.02 * (rot[:, 0] @ d.joint("hull_free").qvel[:3])
        angle += 0.02 * d.joint("hull_free").qvel[5]
        gap = max(gap, np.linalg.norm(d.body("paddle").xpos - d.site("bite").xpos))
        lean = max(lean, abs(rot[2, 1]))
        blade = d.geom("blade").xpos
        peak = max(peak, np.linalg.norm(h.xpos[:2]))
        headings.append(np.arctan2(rot[1, 0], rot[0, 0]))
        if blade[2] < np.linalg.norm(d.geom("blade").xmat[6:9] * r.m.geom("blade").size):
            if i - last > 5:
                entries.append(int((blade - h.xpos) @ rot[:, 1] > 0))
            last = i
        if blade[2] < 0.01:
            hits[int((blade - h.xpos) @ rot[:, 1] > 0)] += 1
        if gap > 0.005 or rot[2, 2] < 0.84 or abs(d.time - (i + 1) * 0.02) > 0.001:
            break
    seconds = steps * 0.02
    score = (
        distance * np.sign(speed)
        - 0.18 * abs(angle - seconds * yaw)
        - 0.15 * lean
        - 12 * gap
        + 0.002 * min(40, min(hits))
    )
    if group != "cruise" and len(headings) > 1:
        t = np.arange(len(headings)) * 0.02
        a = np.unwrap(headings)
        rate = np.polyfit(t, a, 1)[0]
        if group == "pivot":
            score = -peak - 1.55 * abs(rate - yaw) - 4 * gap
        else:
            correct = sum(entry == int(j % 4 < 2) for j, entry in enumerate(entries))
            score = (
                distance * np.sign(speed)
                - 0.25 * np.ptp(a - yaw * t)
                - 2.8 * abs(rate - yaw)
                - 25 * gap
                - 0.3 * (correct != len(entries))
                - 0.4 * (correct < 4)
            )
    score -= 4 * slip
    if (
        not seated
        or i + 1 < steps
        or (group == "cruise" and min(hits) == 0)
        or gap > 0.005
        or rot[2, 2] < 0.84
    ):
        score = -2 + i / steps
    return np.array([score, distance, angle, 1000 * gap, lean, d.time, *hits])


def train(pool, args):
    rng = np.random.default_rng(args.seed)
    # Search one shared bidirectional pivot or separate forward/reverse strokes.
    if args.group == "pivot":
        mu = PIVOT[None, :].copy()
        sigma = np.array([0.03, 0.06, 0.055, 0.065, 0.09, 0.08, 0.065, 0.04, 0.065, 0.055, 0.06])
        low = LOW[:5] + [0.3, -0.37, -0.18, -0.35, -0.35, -0.45]
        high = HIGH[:5] + [1.0, 0.37, 0.18, 0.35, 0.35, 0.45]
    elif args.group == "pairs":
        mu = PAIRS.copy()
        sigma = np.array([0.04, 0.09, 0.08, 0.095, 0.12, 0.09, 0.08, 0.11, 0.1, 0.09])
        low = [0.30, 1.25, -0.05, -0.68, 1.48, -0.94, -0.25, 0.25, -0.38, -0.25]
        high = [0.59, 1.83, 0.45, -0.24, 2.16, 0.94, 0.37, 0.78, 0.26, 0.25]
    else:
        mu = INITIAL.copy()
        sigma, low, high = SIGMA, LOW, HIGH

    def candidate(i, j, v):
        if args.group == "pivot":
            return (args.group, v, gen + 4, 0, 0.1 * (-1) ** (gen + j), 500)
        w = (-0.025, 0.025, 0)[(gen + j) % 3] if args.group == "pairs" else 0.0
        return (args.group, v, gen, 0.15 * (-1) ** i, w, 450 if args.group == "pairs" else 360)

    n, width = mu.shape
    best = mu.copy()
    scores = np.full(n, -np.inf)
    for gen in range(args.generations):
        samples = np.clip(
            mu[:, None, :] + rng.normal(size=(n, args.population, width)) * sigma * (0.85**gen),
            low,
            high,
        )
        samples[:, 0] = best
        jobs = [candidate(i, j, v) for i, row in enumerate(samples) for j, v in enumerate(row)]
        results = np.array(pool.map(trial, jobs, chunksize=1)).reshape(n, args.population, -1)
        for i in range(n):
            order = np.argsort(-results[i, :, 0])
            mu[i] = samples[i, order[: max(2, args.population // 4)]].mean(axis=0)
            j = order[0]
            if results[i, j, 0] > scores[i]:
                best[i] = samples[i, j]
                scores[i] = results[i, j, 0]
            print(gen, i, results[i, j].round(3), best[i].round(4), flush=True)
        result = best[0] if args.group == "pivot" else best
        np.save(args.output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["cruise", "pairs", "pivot"], default="cruise")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--population", type=int, default=14)
    parser.add_argument("--output", type=Path, default=Path("kayak.npy"))
    parser.add_argument(
        "--export", type=Path, help="Use an existing fitted parameter array instead of refitting"
    )
    parser.add_argument("--model", type=Path, default=OUTPUT)
    parser.add_argument(
        "--rebuild", action="store_true", help="Rebuild the shipped model from the fitted strokes"
    )
    args = parser.parse_args()
    if min(args.generations, args.workers, args.population) < 1:
        parser.error("Counts must be positive")
    groups = {"cruise": FITTED, "pairs": PAIRS, "pivot": PIVOT}
    if args.rebuild:
        params = groups[args.group]
    elif args.export:
        params = np.load(args.export, allow_pickle=False)
    else:
        with mp.Pool(args.workers, init) as pool:
            params = train(pool, args)
    if params.shape != groups[args.group].shape or not np.isfinite(params).all():
        parser.error("Unexpected parameter shape or nonfinite values")
    groups[args.group] = params
    args.model.write_bytes(
        build(Kayak(), groups["cruise"], pairs=groups["pairs"], pivot=groups["pivot"])
    )
