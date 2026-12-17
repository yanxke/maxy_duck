"""Check passive loads, loaded equilibrium and contact-only support in still water."""

import mujoco as mj
import numpy as np
from kayak import HALF, Kayak, PaddleCommands, section


def test_water():
    ride = Kayak()
    ride.reset()
    m, d = ride.m, ride.d
    hull, paddle = ride.water.ids
    assert m.neq == 0 and m.body_parentid[hull] == 0
    assert m.joint("hull_free").type[0] == mj.mjtJoint.mjJNT_FREE

    def load(body, z, speed=(0, 0, 0), roll=0.0, spin=0.0):
        j = d.joint("hull_free" if body == hull else "paddle_free")
        j.qpos[:] = [0, 0, z, np.cos(roll / 2), np.sin(roll / 2), 0, 0]
        j.qvel[:] = [*speed, 0, 0, spin]
        mj.mj_forward(m, d)
        ride.water.apply(m, d)
        return d.xfrc_applied[body].copy()

    for body in (hull, paddle):
        assert not load(body, 0.4, (1, 2, 3), spin=2).any()
    # Independent cross-section integral of the trapezoidal hull.
    x = np.linspace(-HALF, HALF, 1201)
    stations = np.linspace(-HALF, HALF, 13)
    width, rim = (np.interp(x, stations, y) for y in section(stations))
    depth = 0.014
    buoyancy = 9810 * np.trapezoid(2 * width * depth * (0.71 + 0.145 * depth / rim), x)
    actual = load(hull, -depth)[2]
    np.testing.assert_allclose(actual, buoyancy, rtol=0.02)
    for sign in (-1, 1):
        assert sign * load(hull, -depth, roll=0.05 * sign)[3] < 0
        assert sign * load(hull, -depth, spin=sign)[5] < 0
        assert sign * load(hull, -depth, (sign, 0, 0))[0] < 0
        assert sign * load(hull, -depth, (0, sign, 0))[1] < 0
    assert 0 < load(paddle, 0.064)[2] < load(paddle, -0.1)[2]
    assert load(paddle, -0.1, (0, 1, 0))[1] < load(paddle, -0.1, (1, 0, 0))[0] < 0
    assert not np.delete(d.xfrc_applied, [hull, paddle], axis=0).any()
    ride.reset()
    cmd = PaddleCommands(ride, 0, 0)
    for _ in range(180):
        cmd.step()
    weight = m.body_subtreemass[0] * 9.81
    np.testing.assert_allclose(d.xfrc_applied[hull, 2], weight, rtol=0.005)

    def support():
        return {m.geom(i).name for c in d.contact for i in c.geom if m.geom_bodyid[i] == hull}

    assert {"seat", "heel_pad"} <= support()
    print(
        f"Buoyancy at 14 mm {actual:.3f} N vs integral {buoyancy:.3f} N. Loaded draft {-1000 * d.xpos[hull, 2]:.2f} mm, weight {weight:.3f} N."
    )
    d.qpos[2] += 0.2
    d.joint("paddle_free").qpos[2] += 0.2
    mj.mj_forward(m, d)
    assert not support()


def test_dry_cockpit():
    """Check the exposed floor behind the seat after translation, yaw and heel."""
    ride = Kayak()
    ride.reset()
    m, d = ride.m, ride.d
    hull = d.joint("hull_free")
    hull.qpos[:3] = [1, -2, -0.014]
    mj.mju_euler2Quat(hull.qpos[3:], np.array([1.3, 0.04, 0.1]), "zyx")
    ride.update_surface()
    mj.mj_forward(m, d)
    for side in (-1, 1):
        floor = hull.qpos[:3] + d.body("kayak").xmat.reshape(3, 3) @ [-0.1, side * 0.075, 0.012]
        assert floor[2] > d.geom("water").xpos[2]
        for i in range(4):
            panel = d.geom(f"water_{i}")
            local = (floor - panel.xpos) @ panel.xmat.reshape(3, 3)
            assert np.any(abs(local[:2]) > m.geom_size[panel.id, :2])


if __name__ == "__main__":
    test_water()
    test_dry_cockpit()
