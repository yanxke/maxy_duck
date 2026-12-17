# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "onnx", "onnxruntime", "mujoco==3.11.0"]
# ///
"""Fit four velocity projections. Run in scratch and copy final means to combine.GAITS."""

from pathlib import Path
from urllib.request import urlopen
import numpy as np
import mujoco as mj
import onnxruntime as ort
import train_adapter as sim
from train_adapter import root, pose, reset

import multiprocessing as mp


def init():
    global fn, m
    sim.setup()
    m = sim.m
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession(str(root / "sim/policies/velstand.onnx"), opts)

    def fn(x):
        return net.run(None, {"obs": x[None]})[0][0]


def run(job):
    v, k, seed = job
    d = reset()
    last = np.zeros(14)
    a = []
    rng = np.random.default_rng(seed)
    d.qvel[3:6] = rng.normal(0, 0.04, 3)
    for i in range(255):
        x = np.float32(
            np.r_[
                d.sensor("imu_ang_vel").data,
                -d.xmat[1, 6:],
                d.qpos[7:21] - pose,
                d.qvel[6:20],
                last,
                np.zeros(13),
            ]
        )
        if 40 <= i < 205:
            x[48:51] = v
        last = fn(x)
        d.ctrl[:] = pose + last
        mj.mj_step(m, d, 4)
        if d.xmat[1, 8] < 0.78:
            return 100
        if i >= 40:
            a.append([*d.qpos[:2], np.arctan2(d.xmat[1, 3], d.xmat[1, 0]), d.qpos[2]])
    p = np.array(a)
    target = np.array([[0.2, 0], [-0.18, 0], [0, 0.14], [0, -0.14]])[k]
    return (
        np.linalg.norm(p[-1, :2] - 3.3 * target) * 5
        + np.mean(
            np.linalg.norm(
                p[:165, :2] - np.arange(165)[:, None] * 0.02 * target, axis=1
            )
        )
        * 4
        + np.abs(p[:, 2]).mean()
        + abs(p[-1, 2]) * 0.7
        + abs(0.116 - p[-1, 3]) * 10
    )


if __name__ == "__main__":
    with urlopen(sim.URL, timeout=45) as response:
        Path("mad_spin_robot.xml").write_bytes(response.read())
    rng = np.random.default_rng(32)
    mu = np.array([[0.4, 0, 0], [-0.4, 0, 0], [0, 0.65, 0], [0, -0.65, 0]])
    sd = np.tile([0.055, 0.08, 0.16], (4, 1))
    with mp.Pool(12, initializer=init) as pool:
        for ep in range(8):
            w = rng.normal(mu, sd, (16, 4, 3))
            w[0] = mu
            scores = (
                np.array(
                    pool.map(
                        run,
                        [
                            (p[k], k, ep * 2 + s)
                            for p in w
                            for k in range(4)
                            for s in range(2)
                        ],
                        chunksize=1,
                    )
                )
                .reshape(16, 4, 2)
                .mean(2)
            )
            elite = np.array([w[scores[:, k].argsort()[:5], k] for k in range(4)])
            mu = elite.mean(1)
            sd = 0.25 * sd + 0.75 * elite.std(1)
            print(ep, scores.min(0).round(3), mu.round(5).tolist(), flush=True)
