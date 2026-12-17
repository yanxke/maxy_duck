"""Integration checks for a live high-wire reversal and passive load response."""

import mujoco as mj
import numpy as np
from highwire import CABLE, CAMERA, FINISH, LINKS, START, Crossing, FallCamera, make_ride, trial


def test_crossings():
    assert trial(speed=0)
    for speed in (0.1, -0.1):
        sag = []

        def sample(ride, tick):
            sag.append(-ride.d.body(f"strand{LINKS // 2}").xpos[2] - CABLE)

        assert trial(speed=speed, record=sample)
        assert 0.049 < sag[70] < 0.052
        assert max(sag) > sag[70] + 0.003


def test_keyboard_launch():
    # Balance for two seconds, then press Up twice, 200 ms apart.
    assert trial(speed=0.1, wait_ticks=100, gap_ticks=10)


def test_reversal():
    ride = make_ride()
    ride.reset()
    cmd = Crossing(ride, 0.2)
    d = ride.d
    middle = d.body(f"strand{LINKS // 2}")
    trail = []
    for tick in range(950):
        if tick == 250:
            for v in (0.15, 0.1, 0.05, 0, -0.05, -0.10):
                cmd.key("down")
                assert cmd.speed == v
        cmd.step()
        assert abs(d.time - (tick + 1) / 50) < 1e-6 and ride.upright() > 0.90
        trail.append((d.body("crank").xpos[0], -middle.xpos[2] - CABLE))
    x, sag = np.array(trail).T
    print(
        f"Reversal reached {x.max():.3f} m, returned to {x[-1]:.3f} m. Unloaded midpoint {sag[70] * 1000:.2f} mm, loaded {sag.max() * 1000:.2f} mm."
    )
    assert x.max() > 0.8 and x[-1] < 0.15
    assert np.ptp(sag[70:]) > 0.001
    np.testing.assert_allclose(d.site("anchor").xpos, d.site("end").xpos, atol=0.001)
    for _ in range(10):
        cmd.key("up")
    assert cmd.speed == 0.25
    for _ in range(12):
        cmd.key("down")
    assert cmd.speed == -0.25
    cmd.key(" ")
    assert cmd.speed == 0


def test_fall_camera():
    ride = make_ride()
    ride.reset(1)
    # Start off the cable over open air so the test works even with a stable policy.
    for name in ("vehicle", "trunk_base_freejoint", "beam_free"):
        ride.d.joint(name).qpos[:2] += (1.3, 0.15)
    mj.mj_forward(ride.m, ride.d)
    cmd = Crossing(ride)
    tracker = FallCamera()
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = CAMERA
    tracker.initialize(cam, ride)
    scene = mj.MjvScene(ride.m, maxgeom=3000)

    def eye():
        mj.mjv_updateCamera(ride.m, ride.d, cam, scene)
        return np.mean([c.pos for c in scene.camera], axis=0)

    for _ in range(1100):
        before = eye()
        cmd.step()
        due = tracker.update(cam, ride)
        if tracker.started is not None:
            break
        assert START < cam.lookat[0] < FINISH
        np.testing.assert_allclose(cam.lookat[1], ride.d.qpos[1])
    assert tracker.started is not None and not due
    for tick in range(101):
        if tick:
            cmd.step()
            due = tracker.update(cam, ride)
        np.testing.assert_allclose(eye(), before, atol=2e-6)
        np.testing.assert_allclose(cam.lookat, ride.d.qpos[:3])
        assert due == (tick == 100)
    assert ride.d.qpos[2] < -10
    tracker.restore(cam)
    assert tracker.started is None
    np.testing.assert_allclose((cam.distance, cam.azimuth, cam.elevation), CAMERA)
    assert cam.lookat[2] == 0.22


if __name__ == "__main__":
    test_reversal()
    test_fall_camera()
    test_crossings()
    test_keyboard_launch()
