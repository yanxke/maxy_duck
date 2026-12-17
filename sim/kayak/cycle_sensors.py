"""Measurements available on the duck. No wheel, floor or frame sensors."""

import math
import mujoco as mj
import numpy as np


def sensors(r):
    """Only these 36 measurements are available to the estimator and steering."""
    # mj_step leaves sensor values one physics tick behind qpos and qvel.
    # Refresh the IMU at the encoder timestamp without advancing time.
    d = r.d
    mj.mj_step1(r.m, d)
    orientation = np.empty(9)
    mj.mju_quat2Mat(orientation, d.sensor("orientation").data)
    pos = np.rint(d.qpos[r.joints] * (4096 / math.tau)) * (math.tau / 4096)
    vel = np.rint(d.qvel[r.joints - 1] / 0.024) * 0.024
    return np.concatenate((orientation[6:], d.sensor("imu_ang_vel").data, pos, vel))
