"""Offline reference estimator for generating training data only."""

import math
from typing import NamedTuple

import numpy as np


class CycleState(NamedTuple):
    phase: float
    speed: float
    pitch: float
    roll: float
    roll_rate: float
    yaw_rate: float
    head: float
    head_rate: float


class CycleObserver:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.mean, self.scale, self.i, self.j, self.weights = (
                data[k] for k in ("mean", "scale", "i", "j", "weights")
            )

    def estimate(self, x):
        z = np.clip((x - self.mean) / self.scale, -8.0, 8.0)
        sine, cosine, speed = np.r_[1.0, z, z[self.i] * z[self.j]] @ self.weights
        # Convert body gyro to heading rate using the IMU up vector.
        rate = (x[1] * x[4] + x[2] * x[5]) / max(0.1, x[1] ** 2 + x[2] ** 2)
        return CycleState(
            math.atan2(sine, cosine),
            speed,
            -x[0],
            x[1],
            x[3],
            rate,
            x[6 + 7],
            x[21 + 7],
        )
