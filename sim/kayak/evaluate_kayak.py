"""Headless tests. Only this scorer uses ground truth to measure kayaking."""

import argparse
import multiprocessing as mp
import numpy as np
import mujoco as mj
from kayak import Kayak, PaddleCommands


def seat_motion(d, h, rot, slip):
    """Score trunk motion in hull coordinates, only for evaluation and training."""
    relative = rot.T @ d.xmat[1].reshape(3, 3)
    offset = (d.xpos[1] - h.xpos) @ rot
    slip = max(slip, np.linalg.norm(offset[:2]))
    seated = (
        slip < 0.035 and 0.065 < offset[2] < 0.112 and relative[2, 2] > 0.90 and relative[0, 0] > 0.87
    )
    return slip, seated


def check_inputs():
    r = Kayak()
    assert r.m.nu == 15 and r.m.neq == 0
    assert {r.m.sensor(i).name for i in range(r.m.nsensor)} == {"orientation", "imu_ang_vel"}
    samples = []
    r.step = lambda targets: samples.append(targets.copy())
    for hidden in (False, True):
        r.reset()
        d = r.d
        if hidden:
            d.qpos[:3] = [1.0, 3.0, 0.4]
            d.qpos[3:7] = [0, 0, 0, 1]
            d.qvel[:3] = [0.4, -0.7, 1.0]
            d.joint("paddle_free").qpos[:3] = [-1.0, 0.7, 2.0]
            d.joint("hull_free").qpos[:3] = [2, 1, 3]
            d.joint("hull_free").qvel[:] = -2
            d.joint("paddle_free").qvel[:] = 0.9
            mj.mj_forward(r.m, d)
        cmd = PaddleCommands(r, 0.15, 0)
        cmd.key("down")
        cmd.key("left")
        assert (cmd.speed, cmd.yaw) == (0.1, 0.025)
        for _ in range(120):
            cmd.step()
        samples.append(cmd.memory.copy())
    for i in range(121):
        np.testing.assert_allclose(samples[i], samples[i + 121], atol=1e-10, rtol=0)
    print("Changing hidden hull and paddle state left all 120 actions and memory unchanged.")


def run(job):
    seed, program = job
    r = Kayak()
    r.reset(seed)
    d = r.d
    cmd = PaddleCommands(r, 0.0, 0.0)
    peak = slip = 0.0
    total = 0
    rows = []
    for duration, v, w in program:
        cmd.speed, cmd.yaw = v, w
        travel = 0.0
        headings = []
        wet = np.zeros(2, dtype=int)
        speeds = []
        for i in range(duration * 50):
            cmd.step()
            total += 1
            h = d.body("kayak")
            rot = h.xmat.reshape(3, 3)
            slip, seated = seat_motion(d, h, rot, slip)
            assert seated, (seed, v, w, d.time, slip)
            speeds.append(rot[:, 0] @ d.joint("hull_free").qvel[:3])
            headings.append(np.arctan2(rot[1, 0], rot[0, 0]))
            travel += 0.02 * speeds[-1]
            peak = max(peak, np.linalg.norm(d.site("bite").xpos - d.body("paddle").xpos))
            blade = d.geom("blade").xpos
            # A shallow stroke can submerge the tip while the blade center
            # stays dry. Project the oriented ellipsoid onto the vertical.
            radius = np.linalg.norm(d.geom("blade").xmat[6:9] * r.m.geom("blade").size)
            if blade[2] < radius and np.linalg.norm(d.xfrc_applied[r.water.ids[1], :3]) > 0.001:
                wet[int((blade - h.xpos) @ rot[:, 1] > 0)] += 1
            assert abs(d.time - total / 50) < 1e-7 and rot[2, 2] > 0.84 and peak < 0.005, (
                seed,
                v,
                w,
                d.time,
                peak,
            )
        turn = np.unwrap(headings)[-1] - headings[0]
        if v:
            assert v * np.mean(speeds[-150:]) > 0 and min(wet) > 0, (seed, v, w, wet, speeds[-1])
        if w:
            assert turn * w > 0, (seed, v, w, turn)
        rows.append((v, w, travel, np.mean(speeds[-150:]), turn, peak * 1000, slip * 1000, *wet))
    return rows


def check_strokes(job):
    """Measure actual water entries, yaw trend and hull excursion from rest."""
    seed, v, w = job
    r = Kayak()
    r.reset(seed)
    d = r.d
    cmd = PaddleCommands(r, v, w)
    headings = []
    entries = []
    last = -100
    peak = gap = slip = 0.0
    distance = 0.0
    for i in range(1000):
        cmd.step()
        h = d.body("kayak")
        rot = h.xmat.reshape(3, 3)
        slip, seated = seat_motion(d, h, rot, slip)
        assert seated, (seed, v, w, d.time, slip)
        headings.append(np.arctan2(rot[1, 0], rot[0, 0]))
        distance += 0.02 * (rot[:, 0] @ d.joint("hull_free").qvel[:3])
        gap = max(gap, np.linalg.norm(d.site("bite").xpos - d.body("paddle").xpos))
        peak = max(peak, np.linalg.norm(h.xpos[:2]))
        assert gap < 0.005 and rot[2, 2] > 0.84 and abs(d.time - (i + 1) * 0.02) < 1e-6, (
            job,
            d.time,
            gap,
        )
        blade = d.geom("blade").xpos
        # Ignore surface chatter and crossings that barely skim the water.
        if (
            blade[2] < np.linalg.norm(d.geom("blade").xmat[6:9] * r.m.geom("blade").size)
            and np.linalg.norm(d.xfrc_applied[r.water.ids[1], :3]) > 0.05
        ):
            if i - last > 14:
                entries.append("L" if (blade - h.xpos) @ rot[:, 1] > 0 else "R")
            last = i
    rate = np.polyfit(np.arange(len(headings)) * 0.02, np.unwrap(headings), 1)[0]
    strokes = "".join(entries)
    if v == 0:
        assert peak < 0.5 and abs(rate - w) < 0.04, (job, peak, rate)
    else:
        assert distance * v > 0 and "LLRRLLRR" in strokes, (job, strokes, distance)
    assert not w or rate * w > 0, (job, rate)
    return f"{seed} speed {v:+.2f} yaw {w:+.3f} measured {rate:+.3f} rad/s, excursion {peak:.3f} m, travel {distance:.2f} m, grip {1000 * gap:.2f} mm, shift {1000 * slip:.2f} mm, {strokes}"


def release():
    r = Kayak()
    r.reset()
    c = PaddleCommands(r, 0.15, 0.0)
    for _ in range(110):
        c.step()
    c.key("o")
    for _ in range(65):
        c.step()
    assert r.d.joint("mouth").qpos[0] > 0.4
    assert np.linalg.norm(r.d.site("bite").xpos - r.d.body("paddle").xpos) > 0.01
    print("Beak release passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--endurance", action="store_true", help="Six one-minute loaded runs at full command")
    p.add_argument("--strokes", action="store_true", help="Verify pivots and paired water entries")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    check_inputs()
    release()
    if args.strokes:
        jobs = [
            (seed, 0, w)
            for seed in range(3)
            for w in [0.025, -0.025, 0.05, -0.05, 0.075, -0.075, 0.1, -0.1]
        ]
        jobs += [
            (seed, v, w)
            for seed in range(3)
            for v in (0.15, -0.15)
            for w in (0, 0.025, -0.025, 0.05, -0.05)
        ]
        with mp.Pool(args.workers) as pool:
            for result in pool.imap(check_strokes, jobs):
                print(result, flush=True)
        raise SystemExit(0)
    jobs = [
        (0, [(9, 0.15, 0), (9, 0.15, 0.1), (9, 0.15, -0.1), (4, 0, 0), (13, -0.15, 0), (14, 0.15, 0)])
    ]
    if args.endurance:
        jobs += [(0, [(60, v, w)]) for v in (0.15, -0.15) for w in (0, 0.1, -0.1)]
    if args.sweep:
        jobs += [
            (seed, [(15, v, w)])
            for v in [0.15, 0.05, -0.15, -0.05]
            for w in [0, 0.1, -0.1]
            for seed in range(3)
        ]
    print(
        "Seed | speed yaw | travel (m), last 3s speed (m/s), heading change (rad), peak grip gap (mm), seat shift (mm), wet ticks R/L"
    )
    with mp.Pool(min(len(jobs), args.workers)) as pool:
        for job, rows in zip(jobs, pool.imap(run, jobs)):
            for row in rows:
                print(job[0], np.round(row, 3), flush=True)
