# /// script
# requires-python = ">=3.11"
# dependencies = ["trimesh>=4.5", "manifold3d", "numpy", "scipy", "networkx"]
# ///
"""Generate two identical print-ready saddle caps in millimeters. Run with uv run."""

from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
LENGTH, WIDTH = 23.0, 8.0
PITCH = 35.0
BASE, SOCKET = 2.4, 9.0
BORE = 5.25  # nominal 5 mm post plus diametral clearance
N = 96


def cap():
    # Flat face on the print bed. Small corner radii keep the full contact span.
    corners = []
    for x in (-LENGTH / 2 + 1, LENGTH / 2 - 1):
        for y in (-WIDTH / 2 + 1, WIDTH / 2 - 1):
            corners.append(
                trimesh.creation.cylinder(radius=1, height=BASE, sections=24).apply_translation(
                    [x, y, BASE / 2]
                )
            )
    plate = trimesh.util.concatenate(corners).convex_hull
    boss = trimesh.creation.cylinder(radius=WIDTH / 2, height=SOCKET + 0.2, sections=N)
    boss.apply_translation([0, 0, BASE + SOCKET / 2 - 0.1])
    hole = trimesh.creation.cylinder(radius=BORE / 2, height=SOCKET + 1, sections=N)
    hole.apply_translation([0, 0, BASE + (SOCKET + 1) / 2])
    return plate.union(boss, engine="manifold").difference(hole, engine="manifold")


if __name__ == "__main__":
    part = cap()
    pair = trimesh.util.concatenate(
        [part.copy().apply_translation([0, sign * PITCH / 2, 0]) for sign in (-1, 1)]
    )
    for name, mesh, count in [("saddle-cap", part, 1), ("saddle-pair", pair, 2)]:
        path = HERE / f"{name}.stl"
        mesh.export(path)
        check = trimesh.load_mesh(path)
        assert check.is_volume and check.is_watertight and check.body_count == count
        assert np.allclose(check.extents, [LENGTH, WIDTH + PITCH * (count - 1), BASE + SOCKET])
        for body in check.split():
            assert body.euler_number == 2
            section = body.section([0, 0, 1], [0, 0, BASE + 4])
            assert len(section.discrete) == 2
            assert np.isclose(min(np.ptp(loop[:, 0]) for loop in section.discrete), BORE)
        print(name, check.extents, round(check.volume, 1), "mm^3")
