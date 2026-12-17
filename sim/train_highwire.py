"""Fit ONNX gains using immediate launches and two-key starts from rest."""

import argparse
import multiprocessing as mp
from pathlib import Path

from export_unicycles import Ride, WIRE_FORWARD, WIRE_HIPS, WIRE_REVERSE, build
from highwire import load_policy, trial


# (wait, key spacing) at 50 Hz. Include quick taps in a single policy interval.
STARTS = [
    (0, 0),
    (50, 0),
    (75, 8),
    (100, 10),
    (125, 10),
    (175, 15),
    (225, 5),
    (250, 0),
    (275, 10),
    (300, 10),
    (350, 20),
    (400, 10),
]


def evaluate(job):
    speed, seed, wait, gap, kw = job
    policy = load_policy("highwire", build(Ride("beam"), highwire=True, **kw))
    return trial(seed, speed=speed, policy=policy, wait_ticks=wait, gap_ticks=gap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument(
        "--hips", action="store_true", help="Compare hip feedback gains on delayed starts"
    )
    parser.add_argument("--output", type=Path, default=Path("highwire-candidate.onnx"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Provide at least one delay seed")
    best = {}
    with mp.Pool(args.workers) as pool:
        searches = (
            ("forward", 0.1, WIRE_FORWARD),
            ("reverse", -0.1, WIRE_REVERSE),
        )
        if args.hips:
            searches = [("hips", 0.1, WIRE_HIPS)]
        for direction, speed, initial in searches:
            candidates = [initial]
            if args.hips:
                for gains in (*WIRE_HIPS, (0.06, 0.004, 1.75), (-0.06, 0.004, 1.9), (0, 0, 1.75)):
                    candidates.append((gains,) * 3)
            else:
                for i, delta in enumerate((0.01, 0.02, 0.25)):
                    for sign in (-1, 1):
                        gains = list(initial)
                        gains[i] += sign * delta
                        candidates.append(tuple(gains))
            starts = STARTS if speed > 0 else [(0, 0)]
            jobs = [
                (speed, seed, wait, gap, {direction: gains})
                for gains in candidates
                for seed in range(args.seeds)
                for wait, gap in starts
            ]
            results = pool.map(evaluate, jobs, chunksize=1)
            scores = []
            count = args.seeds * len(starts)
            for i, gains in enumerate(candidates):
                runs = results[i * count : (i + 1) * count]
                print(direction, gains, sum(runs), "/", count)
                scores.append((runs[0], sum(runs)))
            # Keep the default launch working, then maximize the number of successful stops.
            best[direction] = candidates[max(range(len(scores)), key=scores.__getitem__)]
    args.output.write_bytes(build(Ride("beam"), highwire=True, **best))
    print(args.output, best)
