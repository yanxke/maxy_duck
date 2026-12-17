"""Cross-entropy policy search using the same CPU MuJoCo/BAM loop as Windows."""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from ride import KINDS, Ride
from train_cycles import TrainingRide


def predict(weights, obs):
    x, pose, tangent = obs
    force, yaw, roll = weights @ x
    targets = pose + np.clip(force, -1.4, 1.4) * tangent
    targets[7] = np.clip(yaw, -0.5, 0.5)
    targets[8] = np.clip(roll, -0.32, 0.32)
    return targets


def prior(kind):
    # Nominal inverted pendulum feedback for the two single-wheel variants.
    w = np.zeros((3, 13), np.float32)
    sigma = np.zeros_like(w)
    if kind in ("beam", "unicycle"):
        w[0, :4] = (-0.35, 12, 1, 5) if kind == "beam" else (-0.8, 8, 0.7, 4)
        sigma[0, :6] = [0.055, 0.9, 0.09, 0.38, 0.045, 0.045]
        sigma[0, 12] = 0.009
        sigma[2, 6:8] = [0.85, 0.06]
    else:
        w[0, 11] = 0.47
        w[1, 8] = -0.25
        sigma[0, [3, 4, 5, 11, 12]] = [0.22, 0.05, 0.05, 0.07, 0.02]
        sigma[1, 6:11] = [0.5, 0.025, 0.07, 0.18, 0.09]
    return w, sigma


def initialize(kind):
    global ride
    ride = Ride(kind)
    ride.preload = ride.kinematics(0.002) - ride.table
    ride.pull = {"bicycle": 2.5, "tricycle": 2.0, "beam": 1.5, "unicycle": 0.5}[kind]


def score(job):
    w, seed, seconds = job
    rng = np.random.default_rng(seed)
    ride.reset(seed, rng.uniform(-0.15, 0.15))
    d = ride.d
    # Mild starting roll and pitch perturbations. No forces after reset.
    d.qvel[3:5] = rng.uniform(-0.04, 0.04, 2)
    sign = 1 if seed % 2 else -1
    total = 0.0
    for i in range(50 * seconds):
        t = i / 50
        turn = 0 if ride.uni or t < 0.8 else sign * (1 if t < seconds * 0.58 else -1)
        drive = 1.0 if ride.uni or t < seconds - 1 else 0.0
        a = d.qpos[ride.crank]
        rot = d.xmat[1].reshape(3, 3)
        x = np.float32(
            [
                1,
                -rot[2, 0],
                d.qvel[4],
                rot[:, 0] @ d.qvel[:3],
                np.sin(2 * a),
                np.cos(2 * a),
                rot[2, 1],
                d.qvel[3],
                turn,
                0.0 if ride.uni else d.joint("steer").qpos[0],
                d.qvel[5],
                drive,
                d.qvel[ride.crank_dof],
            ]
        )
        obs = (
            x,
            ride.pose(a).astype(np.float32),
            ((ride.pose(a + 0.11) - ride.pose(a - 0.11)) / 0.22).astype(np.float32),
        )
        x = obs[0]
        target = predict(w, obs)
        ride.step(TrainingRide.preloaded(ride, target, a))
        if d.xmat[1, 8] < 0.82 or d.qpos[2] < 0.12 or not np.isfinite(d.qpos).all():
            return total / (seconds * 50) - 2
        v = 0.26 * drive * min(1, t / 0.85)
        desired_yaw = 0.17 * turn * drive
        total += (
            1.0
            + 1.6 * np.exp(-(((x[3] - v) / 0.078) ** 2))
            + 0.75 * np.exp(-(((x[10] - desired_yaw) / 0.105) ** 2))
            - 4 * (x[1] ** 2 + x[6] ** 2)
            - 0.02 * x[2] ** 2
        )
    return total / (seconds * 50)


def export(w, path):
    import torch

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weights", torch.from_numpy(w))

        def forward(self, state, pose, tangent):
            force, yaw, roll = (state @ self.weights.T).split(1, dim=1)
            q = pose + force.clamp(-1.4, 1.4) * tangent
            return torch.cat((q[:, :7], yaw.clamp(-0.5, 0.5), roll.clamp(-0.32, 0.32), q[:, 9:]), dim=1)

    torch.onnx.export(
        Policy(),
        tuple(torch.zeros(1, n) for n in (13, 15, 15)),
        str(path),
        input_names=["state", "pose", "tangent"],
        output_names=["targets"],
        opset_version=17,
        dynamo=False,
    )


def train(kind, args):
    rng = np.random.default_rng(219)
    mean, scale = prior(kind)
    std = scale.copy()
    candidates = [mean.copy()]
    with mp.Pool(args.workers, initializer=initialize, initargs=(kind,)) as pool:
        for epoch in range(args.epochs):
            pop = mean + std * rng.standard_normal((20, *mean.shape), dtype=np.float32)
            pop[0] = mean
            jobs = [(w, epoch * 2 + s, 5) for w in pop for s in (0, 1)]
            scores = np.array(pool.map(score, jobs, chunksize=1)).reshape(-1, 2).mean(1)
            elite = pop[scores.argsort()[-5:]]
            mean = 0.25 * mean + 0.75 * elite.mean(0)
            std = np.maximum(0.12 * scale, 0.4 * std + 0.6 * elite.std(0))
            candidates.extend([mean.copy(), elite[-1].copy()])
            print(kind, epoch, round(float(scores.max()), 4), flush=True)
        scores = (
            np.array(
                pool.map(score, [(w, s, 8) for w in candidates for s in range(200, 206)], chunksize=1)
            )
            .reshape(-1, 6)
            .mean(1)
        )
    best = int(scores.argmax())
    print(kind, "selected", best, "score", scores[best], "prior", scores[0], flush=True)
    prefix = "legacy-"
    path = args.output / f"{prefix}ride-{kind}.onnx"
    path.with_suffix(".json").write_text(
        json.dumps(
            {"weights": candidates[best].tolist(), "scores": scores.tolist(), "selected": best},
            indent=2,
        )
    )
    export(candidates[best], path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for kind in args.kinds:
        train(kind, args)
