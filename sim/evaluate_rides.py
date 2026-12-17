"""Validate the mounted controllers on held-out motor delays and pedal phases."""

import argparse
import math

import numpy as np
from ride import KINDS, Ride, RideCommands, mj


def passive_check(ride):
    # With fixed joint targets a small roll disturbance must topple a narrow
    # single-track vehicle. The tricycle has a genuine support polygon.
    ride.reset()
    ride.d.qvel[3] = 0.01
    pose = ride.pose(0.0)
    for i in range(150):
        ride.step(pose)
        if i == 5:
            floor = ride.m.geom("floor").id
            assert sum(floor in contact.geom for contact in ride.d.contact) == (
                1 if ride.uni else 2 if ride.kind == "bicycle" else 3
            )
        if ride.d.xmat[1, 8] < 0.7:
            return ride.kind != "tricycle"
    return ride.kind == "tricycle"


def trial(ride, seed, turn, direction):
    rng = np.random.default_rng(seed)
    ride.reset(seed, phase=rng.uniform(-0.15, 0.15))
    d = ride.d
    d.qvel[3:5] = rng.uniform(-0.04, 0.04, 2)
    cmd = RideCommands(ride, direction * (0.4 if ride.kind == "bicycle" else 0.3), 0.0)
    cmd.yaw = turn * cmd.max_yaw
    heading = 0.0
    start = d.qpos[ride.crank]
    gap = 0.0
    peak = 0.0
    forward = 0.0
    wheel = 0.0
    for i in range(500):
        driving = i < 400 or ride.kind != "tricycle"
        speed = d.xmat[1].reshape(3, 3)[:, 0] @ d.qvel[:3]
        if not driving:
            cmd.key(" ")
        cmd.step()
        if driving:
            heading += math.degrees(d.qvel[5] / 50)
        if d.xmat[1, 8] < 0.82 or not np.isfinite(d.qpos).all():
            return False, forward, 0.0, gap, peak
        for side in ("left", "right"):
            gap = max(gap, np.linalg.norm(d.site(side + "_foot").xpos - d.site(side + "_pin").xpos))
        if not ride.uni:
            peak = max(peak, np.linalg.norm(d.site("grip").xpos - d.site("bite").xpos))
        if driving:
            forward += speed / 50
            wheel = (d.qpos[ride.crank] - start) / math.tau
    correct = turn * heading > (3 if ride.uni else 30) if turn else abs(heading) < 10
    stopped = ride.kind != "tricycle" or np.linalg.norm(d.qvel[:2]) < 0.03
    success = (
        correct
        and stopped
        and direction * forward > 1.5
        and direction * wheel > 2
        and max(gap, peak) < 0.003
    )
    return success, forward, heading, gap, peak


def check_grip_and_fall():
    ride = Ride("beam")
    ride.reset()
    cmd = RideCommands(ride, 0.3, 0.0)
    m, d = ride.m, ride.d
    beam = d.body("beam")
    floor = m.geom("floor").id
    for _ in range(150):
        cmd.step()
    pads = {m.geom(g).name for c in d.contact for g in c.geom if g in ride.pad_ids}
    assert any(name.startswith("upper_pad") for name in pads)
    assert any(name.startswith("lower_pad") for name in pads)
    assert beam.xpos[2] > 0.18
    cmd.key("o")
    for _ in range(32):
        cmd.step()
    jaw = ride.joints[ride.mouth]
    assert d.qpos[jaw] > 0.4 and 0 < beam.xpos[2] < 0.02
    cmd.key("k")
    for _ in range(24):
        cmd.step()
    assert d.qpos[jaw] < 0.05 and beam.xpos[2] < 0.02
    for direction in (-1, 1):
        ride.reset()
        d.qvel[3] = 5 * direction
        head = d.body("bottom_head_shell")
        hit = False
        for _ in range(180):
            ride.step(ride.pose(0))
            assert head.xpos[2] > 0.02
            for c in d.contact:
                if floor in c.geom:
                    hit |= m.geom_bodyid[c.geom.sum() - floor] == head.id
                    assert c.dist > -0.005
        assert hit
    print("Beam grip, release and left/right fall contacts passed")


def check_handlebars():
    for kind in ("bicycle", "tricycle"):
        ride = Ride(kind)
        ride.reset()
        cmd = RideCommands(ride, 0.5, 0.15)
        d = ride.d

        def contacts(ride=ride, d=d):
            return {ride.m.geom(g).name for c in d.contact for g in c.geom if g in ride.pad_ids}

        for _ in range(100):
            cmd.step()
        jaw = ride.joints[ride.mouth]
        assert 0.15 < d.qpos[jaw] < 0.25
        assert any(n.startswith(("upper_pad", "pad_edge")) for n in contacts())
        assert any(n.startswith("lower_pad") for n in contacts())
        assert np.linalg.norm(d.site("bite").xpos - d.site("grip").xpos) < 0.003
        assert abs(d.joint("steer").qpos[0]) > 0.01
        cmd.key("o")
        for _ in range(20):
            cmd.step()
        assert d.qpos[jaw] > 0.4
        assert not any(n.startswith("lower_pad") for n in contacts())
        print(f"{kind} servo grip and release passed")


def check_steering_changes():
    """Exercise the moving grip across speed changes, turns and trike reversals."""
    for kind in ("bicycle", "tricycle"):
        ride = Ride(kind)
        ride.reset(804)
        cmd = RideCommands(ride, 0.4, 0)
        d = ride.d
        route = [(0.4, 0), (0.65, 0.32), (0.8, -0.45), (0.4, 0.21), (0.3, -0.15), (0.5, 0)]
        if kind == "tricycle":
            route.extend([(-0.6, -0.8), (-0.3, 0.2), (0.7, -0.9)])
        peak = 0.0
        for cmd.speed, cmd.yaw in route:
            for _ in range(180):
                cmd.step()
                peak = max(peak, np.linalg.norm(d.site("bite").xpos - d.site("grip").xpos))
                assert d.xmat[1, 8] > 0.82
                assert 0.12 < d.qpos[ride.joints[ride.mouth]] < 0.26
        assert peak < 0.003
        print(f"{kind} changing speed and yaw passed, peak grip offset {peak * 1000:.2f} mm")


def check_fast_bicycle():
    """Launch fast and change steering with the same command increments as the viewer."""
    bike = Ride("bicycle")
    for seed, direction in ((0, 1), (1, -1)):
        bike.reset(seed)
        cmd = RideCommands(bike, 0.8, 0.0)
        d = bike.d
        for sign in (0, direction, -direction, 0):
            cmd.key("c")
            if sign:
                for _ in range(5):
                    cmd.key("left" if sign > 0 else "right")
            speeds, rates = [], []
            for tick in range(300):
                cmd.step()
                assert d.xmat[1, 8] > 0.82, (seed, sign, tick)
                assert np.linalg.norm(d.site("bite").xpos - d.site("grip").xpos) < 0.005
                if tick >= 200:
                    speeds.append(d.xmat[1].reshape(3, 3)[:, 0] @ d.qvel[:3])
                    rates.append(d.qvel[5])
            assert np.mean(speeds) > (0.35 if sign else 0.58), (seed, sign, np.mean(speeds))
            if sign:
                assert sign * np.mean(rates) > 0.12, (seed, sign, np.mean(rates))
            print(
                f"Bicycle turn {sign:+d}, speed {np.mean(speeds):.2f} m/s, yaw {np.mean(rates):+.2f} rad/s"
            )


def check_saddle():
    # All vehicles use the same independent split saddle, even with the
    # handlebar linkage and an additional crank-to-wheel constraint.
    for kind in KINDS:
        rig = Ride(kind)
        rig.reset()
        m, d = rig.m, rig.d
        assert m.body("saddle").parentid[0] == 0
        assert m.neq == (2 if rig.uni else 3)
        for sign, side in ((1, "left"), (-1, "right")):
            pad = m.geom(f"seat{sign}")
            np.testing.assert_allclose(pad.size, [0.0115, 0.004, 0.0015])
            np.testing.assert_allclose(pad.pos, [0.007, sign * 0.0175, -0.0435])
            np.testing.assert_allclose(pad.friction, [1.1, 0.0005, 0.0001])
            d.eq_active[m.equality(side + "_clip").id] = 0
        # Release the jaw as well so the crossbar cannot retain the rider.
        d.qpos[rig.joints[rig.mouth]] = 0.52
        d.qvel[2] = 0.5
        mj.mj_step(m, d, nstep=6)
        assert d.xpos[1, 2] - d.body("saddle").xpos[2] > 0.005, kind
        print(f"{kind} split saddle and independent lift-off passed")


def check_onboard():
    for kind in KINDS:
        rig = Ride(kind)
        assert {rig.m.sensor(i).name for i in range(rig.m.nsensor)} == {"orientation", "imu_ang_vel"}
        targets = []

        def capture(target):
            targets.append(target.copy())

        rig.step = capture
        for hidden in (False, True):
            rig.reset()
            d = rig.d
            d.time = 3.0
            if hidden:
                # Change world pose, ground velocity, crank and handlebar angle,
                # leaving gravity direction, gyro and servo feedback unchanged.
                d.qpos[:3] += [1.0, 2.0, 0.2]
                d.qpos[3:7] = [0.0, 0.0, 0.0, 1.0]
                d.qvel[:3] = [-1.0, 2.0, 0.1]
                d.qpos[rig.crank] += 1.1
                d.qvel[rig.crank_dof] = -7.0
                d.joint("vehicle").qvel[:3] += 0.5
                if kind == "beam":
                    d.joint("beam_free").qpos[0] += 0.3
                if not rig.uni:
                    d.joint("steer").qpos[0] = 0.4
            mj.mj_forward(rig.m, d)
            for speed in (0.4, -0.4):
                cmd = RideCommands(rig, speed, 0.15)
                cmd.memory[0] = 150
                cmd.memory[1] = speed
                cmd.step()
        np.testing.assert_allclose(targets[:2], targets[2:], rtol=0.0, atol=1e-10)
        print(f"{kind} hidden-state independence passed")


def check_stops():
    """Check long-term drift separately from braking distance and balance motion."""
    rig = Ride("beam")
    for speed in (0.0, 0.3, -0.3):
        rig.reset()
        cmd = RideCommands(rig, speed, 0.0)
        if speed:
            for _ in range(200):
                cmd.step()
        if speed > 0:
            for _ in range(3):
                cmd.key("down")
        else:
            cmd.key(" ")
        assert cmd.speed == 0
        samples = []
        for i in range(65 * 50):
            cmd.step()
            assert rig.d.xmat[1, 8] > 0.82, (speed, i)
            if i >= 5 * 50:
                assert cmd.memory[5] > 0
                samples.append(rig.d.qpos[:2].copy())
        centers = np.asarray(samples).reshape(60, 50, 2).mean(axis=1)
        distances = np.linalg.norm(centers - centers[0], axis=1)
        print(
            f"From {speed:+.1f} m/s, 60s drift {distances[-1] * 1000:.1f} mm, "
            f"peak {distances.max() * 1000:.1f} mm"
        )
        assert distances.max() < 0.025
        for _ in range(3):
            cmd.key("down" if speed > 0 else "up")
        for _ in range(200):
            cmd.step()
            assert cmd.memory[5] == 0 and rig.d.xmat[1, 8] > 0.82
        assert np.sign(cmd.speed) * (rig.d.xmat[1].reshape(3, 3)[:, 0] @ rig.d.qvel[:3]) > 0.15


def check_reverse():
    rig = Ride("beam")
    for speed in (-0.1, -0.2, -0.3, -0.4):
        for turn in (0.0, 0.08, -0.08):
            rig.reset()
            cmd = RideCommands(rig, speed, turn)
            d = rig.d
            seat = d.body("saddle")
            travel = 0.0
            for i in range(750):
                cmd.step()
                assert d.xmat[1, 8] > 0.82, (speed, turn, i)
                assert np.linalg.norm(d.xpos[1] - seat.xpos) < 0.003
                if i >= 500:
                    travel += (rig.d.xmat[1].reshape(3, 3)[:, 0] @ rig.d.qvel[:3]) / 250
            assert abs(travel - speed) < 0.05, (speed, turn, travel)
            print(f"Reverse speed {speed:.1f}, yaw {turn:+.2f}, achieved {travel:.3f} m/s")

    for speed in (0.3, -0.3, 0.4, -0.4):
        for tick in (168, 237, 312):
            rig.reset(tick)
            cmd = RideCommands(rig, speed, 0.0)
            for i in range(tick + 440):
                if i in (tick, tick + 197):
                    cmd.speed = -cmd.speed
                cmd.step()
                assert rig.d.xmat[1, 8] > 0.82, (speed, tick, i)
                if i - tick in (190, 430):
                    assert (
                        np.sign(cmd.speed) * (rig.d.xmat[1].reshape(3, 3)[:, 0] @ rig.d.qvel[:3]) > 0.08
                    ), (speed, tick, i)
    print("12 double reversals passed")


def check_beam_turns():
    rig = Ride("beam")
    for speed in (0.3, -0.3):
        for sign in (-1, 1):
            rig.reset()
            cmd = RideCommands(rig, speed, 0.0)
            for _ in range(5):
                cmd.key("left" if sign > 0 else "right")
            assert cmd.yaw == sign * 0.5
            headings = []
            for i in range(600):
                cmd.step()
                assert rig.d.xmat[1, 8] > 0.82, (speed, sign, i)
                if i >= 250:
                    rot = rig.d.xmat[1]
                    headings.append(math.atan2(rot[3], rot[0]))
            # Fit the heading over several crank cycles to reject pedal oscillations.
            rate = np.polyfit(np.arange(len(headings)) / 50, np.unwrap(headings), 1)[0]
            print(f"Beam speed {speed:+.1f}, yaw {cmd.yaw:+.1f}, achieved {rate:+.3f} rad/s")
            assert sign * rate > 0.09


def check_controls():
    """Exercise the same key path as the viewer without launching GLFW."""
    check_saddle()
    check_onboard()
    check_grip_and_fall()
    check_handlebars()
    check_steering_changes()
    check_fast_bicycle()
    check_beam_turns()
    for kind in KINDS:
        ride = Ride(kind)
        cmd = RideCommands(ride, 0.3, 0.0)
        cmd.key("down")
        assert cmd.speed == 0.2
        cmd.key("left")
        assert cmd.yaw == cmd.yaw_step
        cmd.key("right")
        assert cmd.yaw == 0
        if ride.uni:
            for key, sign in (("left", 1), ("right", -1)):
                for _ in range(12):
                    cmd.key(key)
                assert cmd.yaw == sign * 0.5
            cmd.key("c")
            assert cmd.yaw == 0
        for key, sign in (("up", 1), ("down", -1)):
            for _ in range(20):
                cmd.key(key)
            assert cmd.speed == sign * cmd.max_speed
        cmd.key(" ")
        assert cmd.speed == cmd.yaw == 0
        assert ride.m.nu == 15 and passive_check(ride)
    for kind in ("beam", "tricycle"):
        ride = Ride(kind)
        ride.reset()
        cmd = RideCommands(ride, 0.3, 0.0)
        d = ride.d
        for i in range(580):
            if i in (155, 352):
                for _ in range(6):
                    cmd.key("down" if i == 155 else "up")
            cmd.step()
            assert abs(d.time - (i + 1) / 50) < 1e-7
            assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
            assert d.xmat[1, 8] > 0.82, (kind, i)
            if i in (140, 345, 575):
                sign = -1 if i == 345 else 1
                assert sign * (d.xmat[1].reshape(3, 3)[:, 0] @ d.qvel[:3]) > 0.08, (kind, i)
        print(f"{kind} continuous forward / reverse / forward passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument(
        "--cycles",
        action="store_true",
        help="Evaluate both directions on the onboard bicycle and tricycle",
    )
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Check rate keys, passive balance and continuous reversals",
    )
    parser.add_argument(
        "--reverse", action="store_true", help="Run the beam unicycle reverse endurance grid"
    )
    parser.add_argument(
        "--stops", action="store_true", help="Test beam stops and restarts over one minute"
    )
    args = parser.parse_args()
    if args.stops:
        check_stops()
        raise SystemExit(0)
    if args.reverse:
        check_reverse()
        raise SystemExit(0)
    if args.controls:
        check_controls()
        raise SystemExit(0)
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    failed = False
    start_seed = 1100 if args.cycles else 600
    for kind in ("bicycle", "tricycle") if args.cycles else KINDS:
        ride = Ride(kind)
        assert ride.m.nu == 15
        assert passive_check(ride), kind
        for direction in [1, -1] if ride.uni or args.cycles else [1]:
            for turn in [0, 1, -1]:
                results = [
                    trial(ride, seed, turn, direction)
                    for seed in range(start_seed, start_seed + args.seeds)
                ]
                ok, dist, yaw, foot, mouth = np.asarray(results).T
                failed |= not ok.all()
                print(
                    f"{kind:10s} drive={direction:+d} turn={turn:+d}  pass={int(ok.sum())}/{len(ok)}  "
                    f"median travel={np.median(dist):.2f}m  heading={np.median(yaw):+.1f}deg  "
                    f"max pedal gap={max(foot) * 1000:.2f}mm  max grip gap={max(mouth) * 1000:.2f}mm",
                    flush=True,
                )
    raise SystemExit(int(failed))
