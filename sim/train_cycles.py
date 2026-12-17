"""Fit onboard state estimators using privileged labels only during offline training."""

import argparse
import math
import multiprocessing as mp
from pathlib import Path
import numpy as np
from ride import Ride, RideCommands, HERE
from cycle_parameters import BIKE_SLOW, BIKE_BALANCE, TRIKE_STEER

from cycle_observer import CycleState, CycleObserver
from cycle_sensors import sensors


class TrainingRide(Ride):
    # Offline demonstrations only. These data sources never run during inference.
    def __init__(self, kind):
        super().__init__(kind)
        self.preload = self.kinematics(0.002) - self.table
        self.pull = 2.5 if kind == "bicycle" else 2.0
        self.observer = self.make_observer(kind)
        self.reverse_observer = self.observer

    def preloaded(self, target, phase):
        a = phase % math.tau * (64 / math.tau)
        i = int(a)
        trim = self.preload[i % 64] * (1 - (a - i)) + self.preload[(i + 1) % 64] * (a - i)
        return np.clip(target + self.pull * trim, *self.limits.T)

    def make_observer(self, name):
        return CycleObserver(HERE / "policies" / f"ride-{name}-observer.npz")

    def cycle_state(self, reverse=False):
        observer = self.reverse_observer if reverse and self.kind == "bicycle" else self.observer
        return observer.estimate(sensors(self))

    def step(self, target, phase):
        self.apply_servos(self.preloaded(target, phase))


class TrainingCommands(RideCommands):
    def restart(self):
        super().restart()
        self.yaw_estimate = 0.0
        self.heading = self.previous = self.velocity = self.rate = self.integral = 0.0

    # Relative to the original simulator-state controller. Refit on
    # synchronized IMU samples with quantized head position and velocity.
    bike_roll_scale = (0.96, 0.95)
    bike_slow_scale = (1.0, 0.9)

    # Backing up changes the sign of the stabilizing steering response.
    reverse_gains = [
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
    reverse_yaw_limit = 0.095

    @staticmethod
    def steering_inputs(state):
        # The feedback gains were tuned on float32 samples with double-precision arithmetic.
        return np.asarray([state.roll, state.roll_rate, state.yaw_rate], dtype=np.float32).tolist()

    def update_heading(self, state):
        self.yaw_estimate += state.yaw_rate / 50

    def step(self, act):
        r = self.ride
        d = r.d
        if d.time < 0.01 and r.kind == "bicycle":
            self.velocity = self.speed
        self.velocity += np.clip(self.speed - self.velocity, -0.014, 0.014)
        v = self.velocity
        state = r.cycle_state(reverse=v < 0)
        phase = state.phase
        p = r.pose(phase).astype(np.float32)
        g = ((r.pose(phase + 0.11) - r.pose(phase - 0.11)) / 0.22).astype(np.float32)
        err = v - np.float32(state.speed)
        self.integral = np.clip(self.integral + 0.03 * err, -0.14, 0.14) if abs(v) > 0.02 else 0.0
        lead = 1.3 * v + 0.15 * np.clip(v / 0.08, -1, 1) + self.integral + 0.85 * err
        target = p + g * np.clip(lead, -1.4, 1.4)
        if r.kind == "tricycle":
            self.rate += np.clip(self.yaw - self.rate, -0.05, 0.05)
            curvature = np.clip(self.rate / max(abs(v), 0.07), -1.45, 1.45)
            gain, cubic, deadband, trim = TRIKE_STEER
            angle = curvature * (gain + cubic * curvature**2) + deadband * np.tanh(10 * curvature)
            wanted = -np.clip(angle, -0.88, 0.88) * np.clip(v / 0.07, -1, 1) + trim
            # A sign change through zero can flip the requested fork angle.
            # Limit head speed so the jaw keeps its grip through the reversal.
            self.previous += np.clip(wanted - self.previous, -0.03, 0.03)
            target[7] = self.previous
        else:
            # Countersteer with the beak to establish lean before turning.
            slow = 0 <= v < 0.36
            gains = self.reverse_gains if v < 0 else (BIKE_SLOW if slow else BIKE_BALANCE)
            a, b, c, e, f, h, k, j, l, o = gains
            tilt_scale, rate_scale = self.bike_slow_scale if slow else self.bike_roll_scale
            a *= tilt_scale
            b *= rate_scale
            limit = 0.65 * abs(v)
            bound = min(limit, self.reverse_yaw_limit) if v < 0 else limit
            request = np.clip(self.yaw, -bound, bound)
            if d.time >= 1.015:
                self.rate += np.clip(request - self.rate, -limit / 55, limit / 55)
            self.heading += self.rate / 50
            self.update_heading(state)
            delta = self.heading - self.yaw_estimate
            error = math.atan2(math.sin(delta), math.cos(delta))
            roll, roll_rate, yaw_rate = self.steering_inputs(state)
            u = (
                (a * roll + b * roll_rate) * (0.45 / max(abs(v), 0.32)) ** h
                + c * state.head
                + e * state.head_rate
                + f
                + self.previous * k
                + j * yaw_rate
                + l * self.rate
                + o * error
            )
            target[7] = self.previous = np.clip(u, -0.85, 0.85)
        target[r.mouth] = self.mouth
        r.step(target, phase)


class Teacher(TrainingRide):
    """Offline reference controller. Read simulation labels only in this script."""

    def make_observer(self, name):
        return None

    def cycle_state(self, reverse=False):
        d = self.d
        rot = d.xmat[1].reshape(3, 3)
        yi = self.joints[7]
        return CycleState(
            d.qpos[self.crank],
            rot[:, 0] @ d.qvel[:3],
            -rot[2, 0],
            rot[2, 1],
            d.qvel[3],
            d.qvel[5],
            d.qpos[yi],
            d.qvel[yi - 1],
        )


class TeacherCommands(TrainingCommands):
    bike_roll_scale = bike_slow_scale = (1.0, 1.0)

    @staticmethod
    def steering_inputs(state):
        # Preserve the original teacher's single-precision steering arithmetic.
        return np.float32([state.roll, state.roll_rate, state.yaw_rate])

    def update_heading(self, state):
        rot = self.ride.d.xmat[1]
        self.yaw_estimate = math.atan2(rot[3], rot[0])


def fit(data, path):
    x, y = data[:, :36], data[:, 36:]
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.005)
    z = np.clip((x - mean) / scale, -8.0, 8.0)
    i, j = np.triu_indices(36)
    # Quadratic position and position-velocity terms, omitting velocity products.
    use = (i < 21) & (i != 2) & (i != 15)
    i, j = i[use], j[use]
    features = np.column_stack([np.ones(len(x)), z, z[:, i] * z[:, j]])
    weights = np.linalg.solve(features.T @ features + 3 * np.eye(features.shape[1]), features.T @ y)
    np.savez(path, mean=mean, scale=scale, i=i, j=j, weights=weights)
    print(
        path.name,
        len(x),
        "training RMSE (sin, cos, speed)",
        np.sqrt(np.mean((features @ weights - y) ** 2, axis=0)),
    )


def collect(job):
    kind, seed = job
    rng = np.random.default_rng(seed)
    r = Teacher(kind)
    r.reset(seed, rng.uniform(-math.pi, math.pi))
    c = TeacherCommands(r, 0.4, 0.0)
    d = r.d
    rows = []
    for i in range(900):
        if i % 180 == 0:
            c.speed = float(
                rng.choice(
                    [0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8]
                    if kind == "bicycle"
                    else np.arange(-8, 9) * 0.1
                )
            )
            c.yaw = float(rng.uniform(-0.5, 0.5) if kind == "bicycle" else rng.uniform(-1.2, 1.2))
            if seed % 5 == 0 and i == 0:
                c.yaw = 0.0
        readings = sensors(r)
        a = d.qpos[r.crank]
        speed = d.xmat[1].reshape(3, 3)[:, 0] @ d.qvel[:3]
        rows.append(np.r_[readings, math.sin(a), math.cos(a), speed])
        c.step(None)
        if d.xmat[1, 8] < 0.94 or np.linalg.norm(d.site("bite").xpos - d.site("grip").xpos) > 0.004:
            break
    return np.asarray(rows)


class ReverseTeacher(TrainingRide):
    def make_observer(self, name):
        # Bootstrap backward trajectories using the forward estimator.
        return super().make_observer("bicycle")


class ReverseCommands(TrainingCommands):
    reverse_gains = [
        -36.9732,
        -4.1234,
        1.4668,
        0.0571,
        -0.0227,
        1.0,
        0.4709,
        1.6819,
        0.0,
        -0.1254,
    ]
    reverse_yaw_limit = 0.5


def reverse_data(seed):
    rng = np.random.default_rng(seed)
    r = ReverseTeacher("bicycle")
    r.reset(seed, rng.uniform(-0.5, 0.5))
    c = ReverseCommands(r, rng.uniform(-0.5, -0.37), rng.uniform(-0.25, 0.25))
    d = r.d
    rows = []
    for _ in range(500):
        readings = sensors(r)
        a = d.qpos[r.crank]
        speed = d.xmat[1].reshape(3, 3)[:, 0] @ d.qvel[:3]
        rows.append(np.r_[readings, math.sin(a), math.cos(a), speed])
        c.step(None)
        if d.xmat[1, 8] < 0.97 or np.linalg.norm(d.site("bite").xpos - d.site("grip").xpos) > 0.003:
            break
    return np.asarray(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with mp.Pool(args.jobs) as pool:
        for kind in ("bicycle", "tricycle"):
            data = np.concatenate(
                pool.map(collect, [(kind, seed) for seed in range(100, 148)], chunksize=1)
            )
            print(kind, data.shape, flush=True)
            np.save(args.output / f"{kind}.npy", data)
            fit(data, HERE / f"policies/ride-{kind}-observer.npz")
        data = np.concatenate(pool.map(reverse_data, range(300, 348), chunksize=1))
        np.save(args.output / "bicycle-reverse.npy", data)
        fit(data, HERE / "policies/ride-bicycle-reverse-observer.npz")
