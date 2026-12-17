"""Cross-entropy tuning and held-out command sweeps for the 15-servo riding controller."""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import ride
import cycle_parameters

# Standard deviations of the feedback gains explored in each generation.
SEARCH = {
    "TRIKE_STEER": ("tricycle", [0.07, 0.04, 0.03, 0.012]),
    "BIKE_SLOW": ("bicycle", [6, 0.9, 0.2, 0.035, 0.02, 0.2, 0.1, 0.06, 0.22, 0.28]),
    "BEAM_BALANCE": (
        "beam",
        [2, 0.003, 0.2, 0.012, 0.04, 0.016, 0.15, 0.007, 0.003, 0.003, 0.05, 0.02, 0.018],
    ),
    "BARE_BALANCE": ("unicycle", [6, 0.6, 0.15, 0.015, 0.02, 0.05, 0.04, 0.04]),
}


def setup(kind):
    global rig
    rig = ride.Ride(kind)


def trial(job):
    name, w, seed, speed, turn, steps = job
    if name:
        if rig.uni:
            import export_unicycles as compiler
        else:
            # Rebuild the candidate offline. Runtime uses only the saved graph.
            import export_cycles as compiler
        setattr(compiler, name, list(w))
        rig.policy = ride.load_policy(rig.kind, compiler.build(rig))
    rng = np.random.default_rng(seed)
    rig.reset(seed, phase=rng.uniform(-0.08, 0.08))
    d = rig.d
    cmd = ride.RideCommands(rig, speed, turn)
    score = 0.0
    gap = 0.0
    distance = 0.0
    heading = 0.0
    for i in range(steps):
        cmd.step()
        if d.xmat[1, 8] < 0.82 or not np.isfinite(d.qpos).all():
            return score / steps, False, False
        if not rig.uni:
            gap = max(gap, np.linalg.norm(d.site("bite").xpos - d.site("grip").xpos))
        elif rig.kind == "beam":
            gap = max(gap, np.linalg.norm(d.site("bite").xpos - d.body("beam").xpos))
        rot = d.xmat[1].reshape(3, 3)
        v = rot[:, 0] @ d.qvel[:3]
        distance += v
        heading += d.qvel[5]
        score += (
            1
            + 0.25 * np.exp(-abs(v - speed) * 6)
            + 0.15 * np.exp(-abs(rot[2, 1]) * 20)
            - min(0.8, 50 * gap)
        )
    # Average the yaw over multiple crank rotations to suppress body oscillations.
    err = abs(heading / steps - turn)
    ok = gap < 0.005
    tracking = (
        ok
        and abs(distance / steps - speed) < max(0.09, 0.3 * abs(speed))
        and err < max(0.025, 0.4 * abs(turn))
    )
    return score / steps + 0.4 * np.exp(-err / (0.04 if rig.uni else 0.12)), ok, tracking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=SEARCH)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()
    kind, sigma = SEARCH[args.group]
    rng = np.random.default_rng(args.seed)
    parameters = cycle_parameters
    if kind in ("beam", "unicycle"):
        import export_unicycles as parameters
    mean = np.array(getattr(parameters, args.group))
    sigma = np.array(sigma)
    uni = kind in ("beam", "unicycle")
    with mp.Pool(args.workers, initializer=setup, initargs=(kind,)) as pool:
        if args.sweep:
            limit = 4 if uni else 8
            ymax, step = (1.2, 0.1) if kind == "tricycle" else (0.5, 0.1)
            jobs = [
                (None, None, 10000 + args.seed + 100 * i + j, i / 10, j * step, args.steps)
                for i in range(-limit, limit + 1)
                for j in range(-round(ymax / step), round(ymax / step) + 1)
            ]
            for job, (_, ok, tracking) in zip(jobs, pool.imap(trial, jobs)):
                print(kind, job[3], round(job[4], 2), int(ok), int(tracking), flush=True)
            return
        for epoch in range(args.epochs):
            pop = mean + sigma * rng.normal(size=(24, len(mean)))
            pop[0] = mean
            cases = []
            for sign in (-1, 1):
                speed = rng.integers(1, 5 if uni else 9) / 10
                if kind == "bicycle":
                    speed = [0.2, 0.25, 0.3, 0.35][epoch % 4]
                elif kind == "unicycle":
                    speed = 0.3 if epoch % 2 else 0.4
                else:
                    speed *= sign
                yaw = (
                    sign
                    * rng.uniform(0.05, 1)
                    * (
                        0.5
                        if uni
                        else min(0.65 * speed, 0.5)
                        if kind == "bicycle"
                        else min(1.2, 1.45 * abs(speed))
                    )
                )
                cases.append((100 * epoch + sign + 1, speed, yaw))
            jobs = [(args.group, w, *case, args.steps) for w in pop for case in cases]
            results = pool.map(trial, jobs, chunksize=1)
            score = np.asarray(results)[:, 0].reshape(len(pop), -1).mean(axis=1)
            elite = pop[score.argsort()[-5:]]
            mean = 0.25 * mean + 0.75 * elite.mean(axis=0)
            sigma = 0.4 * sigma + 0.6 * elite.std(axis=0)
            print(epoch, score.max(), score.mean(), json.dumps(pop[score.argmax()].tolist()), flush=True)


if __name__ == "__main__":
    main()
