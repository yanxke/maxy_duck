# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "onnx", "onnxruntime", "mujoco==3.11.0"]
# ///
"""Fit the web adapter on flat ground using the simulator's 14-axis XML.

Run from a scratch directory. The robot XML is pinned to the tested Space
revision. Local mesh assets are from the legacy Microduck RL checkout.
Candidate weights and scores are saved per generation. Use the browser
runtime to select a checkpoint and brake slew before updating export.py.
"""

import multiprocessing as mp
from pathlib import Path
from urllib.request import urlopen

import mujoco as mj
import numpy as np
import onnxruntime as ort
from export import build, fold

root = Path(__file__).resolve().parents[2]
URL = "https://huggingface.co/spaces/pollen-robotics/microduck-simulator/resolve/a0d6bdcb515a73dbcae72ef6b5d281f18cf5da7d/app/public/robot/mjlab/robot_allcollisions.xml"
assets = root / "sim/microduck_rl/src/mjlab_microduck/robot/microduck/assets"
pose = np.array(
    [
        0,
        -np.pi / 36,
        -0.457924,
        -0.00494,
        0.452984,
        np.pi / 9,
        np.pi / 9,
        0,
        0,
        0,
        np.pi / 36,
        0.457924,
        0.00494,
        -0.452984,
    ],
    np.float32,
)


def reset():
    d = mj.MjData(m)
    d.qpos[:7] = [0, 0, 0.12, 1, 0, 0, 0]
    d.qpos[q] = d.ctrl[:] = pose
    mj.mj_forward(m, d)
    return d


mu = np.array(
    [
        15.8,
        15.8,
        0.035,
        0.05,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        0.0,
        0.0,
    ]
)
sd = np.array(
    [
        1.0,
        1.0,
        0.022,
        0.025,
        0.07,
        0.05,
        0.04,
        0.04,
        0.03,
        0.04,
        0.035,
        0.03,
        0.03,
        0.03,
        0.04,
        0.04,
    ]
)


def setup():
    global base, m, q
    base = fold(root / "sim/policies/turn-pivot-50.onnx")
    xml = (
        Path("mad_spin_robot.xml")
        .read_text(encoding="utf-8")
        .replace('meshdir="assets"', f'meshdir="{assets.as_posix()}"')
        .replace(
            "</worldbody>",
            '<geom name="floor" type="plane" size="0 0 .05"/></worldbody><option timestep=".005"/>',
        )
    )
    m = mj.MjModel.from_xml_string(xml)
    q = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    assert m.nu == 14 and np.array_equal(q, np.arange(7, 21))
    assert m.sensor("imu_ang_vel").adr[0] == 7


def evaluate(job):
    v, seed, hold = job
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    net = ort.InferenceSession(build(base, v), o)
    rng = np.random.default_rng(seed)
    scores = []
    stats = []
    start = rng.integers(45, 120)
    for side in (1, -1):
        d = reset()
        last = np.zeros(14, np.float32)
        history = []
        d.qvel[3:6] = rng.normal(0, 0.02, 3)
        buf = np.zeros((1, 61), np.float32)
        x = buf[0]
        feed = {"obs": buf}
        for i in range(start + hold + 125):
            x[:3] = d.sensordata[7:10]
            x[3:6] = -d.xmat[1, 6:]
            x[6:20] = d.qpos[7:21] - pose
            x[20:34] = d.qvel[6:20]
            x[34:48] = last
            x[50] = side if start <= i < start + hold else 0
            last = net.run(None, feed)[0][0]
            d.ctrl[:] = pose + last
            mj.mj_step(m, d, 4)
            history.append(
                (np.arctan2(d.xmat[1, 3], d.xmat[1, 0]), *d.qpos[:2], d.xmat[1, 8])
            )
            if d.xmat[1, 8] < 0.57:
                break
        a = np.array(history)
        t = a[start + 60 : start + hold]
        speed = (
            (np.unwrap(t[:, 0])[-1] - np.unwrap(t[:, 0])[0]) * side * 50 / (len(t) - 1)
            if len(t) > 1
            else 0
        )
        dist = np.linalg.norm(t[:, 1:3] - t[:1, 1:3], axis=1).max() if len(t) else 1
        done = len(a) == start + hold + 125 and a[-1, 3] > 0.9
        stop = np.abs(np.diff(np.unwrap(a[-30:, 0]))).mean() * 50 if done else 10
        good = done and stop < 0.5 and speed > 10
        stats.extend([round(float(speed), 3), round(float(dist), 3), int(good)])
        scores.append(
            5 * good
            + min(18, speed)
            - 4 * dist
            - 2 * min(2, stop)
            + 6 * len(a) / (start + hold + 125)
            + 2 * a[:, 3].min()
        )
    return float(
        0.6 * min(scores) + 0.4 * np.mean(scores) - abs(stats[0] - stats[3]) * 0.8
    ), stats


if __name__ == "__main__":
    with urlopen(URL, timeout=45) as response:
        Path("mad_spin_robot.xml").write_bytes(response.read())
    rng = np.random.default_rng(382)
    with mp.Pool(12, initializer=setup) as pool:
        for epoch in range(15):
            pop = rng.normal(mu, sd, (32, len(mu)))
            pop[0] = mu
            pop[:, 2:4] = np.clip(pop[:, 2:4], 0.005, 0.15)
            n = 2 if epoch < 8 else 3
            jobs = [(w, epoch * 10 + s, 315 + 50 * s) for w in pop for s in range(n)]
            res = pool.map(evaluate, jobs, chunksize=1)
            scores = np.array([r[0] for r in res]).reshape(-1, n).mean(1)
            best = pop[np.argsort(scores)[-7:]]
            mu = 0.15 * mu + 0.85 * best.mean(0)
            sd = 0.4 * sd + 0.6 * best.std(0)
            np.savez(f"e{epoch}.npz", mu=mu, best=best[-1], scores=scores)
            print(
                epoch,
                round(scores.max(), 3),
                mu.round(3).tolist(),
                res[n * scores.argmax()][1],
                flush=True,
            )
