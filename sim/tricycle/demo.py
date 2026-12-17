"""Replay the featured maneuver headlessly and optionally save the trajectory."""

import argparse
import math
import numpy as np
from ride import Ride, RideCommands

# Duration (s), signed velocity request (m/s), yaw request (rad/s)
PROGRAM = [(4, 0.3, 0), (5, -0.3, 0), (6, 0.35, 0.45), (6, 0.35, -0.45), (3, 0, 0)]


def run(seed=0):
    ride = Ride()
    ride.reset(seed)
    d = ride.d
    cmd = RideCommands(ride, 0.0, 0.0)
    states = []
    for seconds, v, w in PROGRAM:
        cmd.speed, cmd.yaw = v, w
        for _ in range(seconds * 50):
            cmd.step()
            gap = np.linalg.norm(d.site("grip").xpos - d.site("bite").xpos)
            if d.xmat[1, 8] < 0.82 or gap > 0.005:
                raise RuntimeError(
                    f"Lost balance or grip at {d.time:.2f} s, gap {gap:.5f} m, upright {d.xmat[1, 8]:.3f}"
                )
            states.append(
                [
                    d.time,
                    v,
                    w,
                    d.xmat[1].reshape(3, 3)[:, 0] @ d.qvel[:3],
                    math.atan2(d.xmat[1, 3], d.xmat[1, 0]),
                    gap,
                    d.xmat[1, 8],
                    *d.qpos,
                ]
            )
        a = np.array(states[-seconds * 50 :])
        print(
            f"{d.time:5.2f}s  request {v:+.2f} m/s {w:+.2f} rad/s  xy {d.qpos[:2].round(3)} m  heading {np.degrees(a[-1, 4]):.1f} deg  peak grip error {1000 * a[:, 5].max():.2f} mm"
        )
    return np.array(states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", help="Optional .npy trajectory path")
    args = parser.parse_args()
    states = run(args.seed)
    if args.save:
        np.save(args.save, states)
