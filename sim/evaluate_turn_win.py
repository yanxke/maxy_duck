"""Exercise max-turn keyboard commands headlessly. Write one CSV row per trial."""

import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path
from unittest.mock import patch

import infer_win
import mujoco.viewer
import numpy as np

HZ = 50


def trial(model, rate, seed, key, interval, hold=7, pivot=False):
    # Two seconds at rest, a staircase command, a hold at full rate,
    # then four seconds to observe braking. Timings use simulation ticks.
    stop = (2 + hold) * HZ + (rate - 1) * interval
    events = [(2 * HZ + i * interval, key) for i in range(rate)] + [(stop, " ")]
    samples = []

    class Input(contextlib.AbstractContextManager):
        def get_keys(self):
            keys = []
            while events and events[0][0] <= len(samples):
                keys.append(events.pop(0)[1])
            return keys

        def __exit__(self, *args):
            pass

    class Viewer(contextlib.AbstractContextManager):
        def __init__(self, model, data, **kwargs):
            self.data = data

        def is_running(self):
            return len(samples) < stop + 4 * HZ

        def sync(self):
            data = self.data
            if data.time == 0:  # Initial viewer refresh before the control loop.
                return
            w, x, y, z = data.qpos[3:7]
            heading = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
            tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x*x + y*y), -1, 1)))
            samples.append((data.qvel[5], np.linalg.norm(data.qvel[:2]), tilt, heading, *data.qpos[:2]))

        def __exit__(self, *args):
            pass

    configure = infer_win.configure_running_timing

    def seeded_timing(mod, **kwargs):
        class Delay(mod.BamCommandDelay):
            def __init__(self, low, high):
                super().__init__(low, high, seed=seed)

        mod.BamCommandDelay = Delay
        configure(mod, **kwargs)

    preset = "pivot-turn" if pivot else "max-turn"
    argv = ["infer_win.py", preset, "--walking", str(model), "--max-turn-speed", str(rate)]
    with (
        patch.object(sys, "argv", argv),
        patch.object(infer_win, "WindowsInput", Input),
        patch.object(infer_win, "configure_running_timing", seeded_timing),
        patch.object(mujoco.viewer, "launch_passive", Viewer),
        patch("time.sleep", lambda _: None),
        contextlib.chdir(infer_win.RL),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        infer_win.main()

    trace = np.asarray(samples)
    yaw, speed, tilt, heading = trace.T[:4]
    rest = slice(HZ, 2 * HZ - 1)
    ready = np.abs(yaw[rest]).mean() < .15 and speed[rest].mean() < .05
    # sync() records the state after each step, including the last full-rate step.
    angles = np.unwrap(heading[stop - 5 * HZ - 1:stop]) * (1 if key == "a" else -1)
    mean = (angles[-1] - angles[0]) / 5
    slowest = (angles[HZ:] - angles[:-HZ]).min()
    xy = trace[2 * HZ - 1:stop, 4:]
    drift = np.linalg.norm(xy - xy[0], axis=1).max()
    window = 13
    weights = np.ones(window) / window
    quiet = np.convolve(abs(yaw[stop:]), weights, "valid") < .15
    quiet &= np.convolve(speed[stop:], weights, "valid") < .05
    settled = np.flatnonzero(np.logical_and.accumulate(quiet[::-1])[::-1])
    brake = (settled[0] + window) / HZ if settled.size else None
    ok = ready and tilt.max() < 60 and slowest > 0 and brake is not None and brake <= 3
    # Ignore two seconds of spin-up. Average complete one-second blocks
    # to suppress periodic trunk motion, then fit center velocity in world XY.
    start = stop - (hold - 2) * HZ
    centers = trace[start:stop, 4:].reshape(-1, HZ, 2).mean(axis=1)
    slope = np.polyfit(np.arange(len(centers)), centers, 1)[0]
    excursion = np.linalg.norm(centers - centers[0], axis=1).max()
    turns = np.unwrap(heading[start - 1:stop])
    sustained = (turns[-1] - turns[0]) * (1 if key == "a" else -1) / (hold - 2)
    return [rate, seed, key, int(ok), round(mean, 4), brake, round(drift, 3),
            round(tilt.max(), 1), round(slowest, 3), round(sustained, 4),
            round(np.linalg.norm(slope) * 1000, 2), round(excursion * 1000, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--pivot", action="store_true", help="Enable pivot-turn position feedback")
    parser.add_argument("--rates", type=int, nargs="+", default=[19])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123, 214])
    parser.add_argument("--interval", type=int, default=8, help="50 Hz ticks per keypress, zero for a step")
    parser.add_argument("--hold", type=int, default=7, help="Full-rate seconds, including two for spin-up")
    args = parser.parse_args()
    if args.hold < 7:
        parser.error("--hold must be at least seven seconds")
    if min(args.rates) < 1 or min(args.seeds) < 0 or args.interval < 0:
        parser.error("rates must be positive and seeds and interval nonnegative")
    model = args.model.resolve(strict=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["rate", "seed", "key", "ok", "heading", "stop", "drift", "tilt", "slowest", "sustained", "center_mm_s", "excursion_mm"])
    for rate in args.rates:
        for seed in args.seeds:
            for key in ("a", "e"):
                writer.writerow(trial(model, rate, seed, key, args.interval, args.hold, args.pivot))
                sys.stdout.flush()


if __name__ == "__main__":
    main()
