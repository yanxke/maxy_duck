"""Render the default high wire crossing as a single tracking shot."""

from pathlib import Path
import math
import argparse

import imageio_ffmpeg
import mujoco as mj
import numpy as np

from highwire import trial, DEMO_SPEED


def render(speed=DEMO_SPEED, keyboard=False):
    poses = []

    def sample(r, i):
        if i % 2 == 0:
            poses.append(r.d.qpos.copy())
        if i == 0:
            rides.append(r)

    rides = []
    launch = dict(wait_ticks=100, gap_ticks=10) if keyboard else {}
    if not trial(record=sample, speed=speed, **launch):
        raise RuntimeError("Crossing failed")
    ride = rides[0]
    m, d = ride.m, ride.d
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 720
    m.vis.quality.offsamples = 4
    cam = mj.MjvCamera()
    name = "highwire-demo.mp4" if speed > 0 else "highwire-reverse.mp4"
    path = Path(__file__).with_name("highwire-keyboard.mp4" if keyboard else name)
    centers = np.convolve(np.pad(np.array(poses)[:, 0], 10, mode="edge"), np.ones(21) / 21, "valid")
    with mj.Renderer(m, height=720, width=1280) as ren:
        video = imageio_ffmpeg.write_frames(
            str(path),
            (1280, 720),
            fps=25,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart", "-threads", "4"],
        )
        video.send(None)
        try:
            for i, pose in enumerate(poses):
                d.qpos[:] = pose
                mj.mj_forward(m, d)
                # Pull back over the drop, then follow the approach to the far roof.
                progress = min(1, abs(centers[i] - centers[0]) / 3.14)
                wide = math.sin(math.pi * progress) ** 8
                close = math.exp(-(((i - 72) / 38) ** 2))
                cam.lookat[:] = [centers[i] + 0.035, 0, 0.14 - 0.10 * wide - 0.034 * close]
                cam.distance = 1.06 + 1.85 * wide - 0.46 * close
                cam.azimuth = 96 + 49 * math.cos(math.pi * progress)
                cam.elevation = -25 + 20 * wide + 10 * close
                ren.update_scene(d, camera=cam)
                ren.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
                video.send(ren.render().tobytes())
        finally:
            video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=DEMO_SPEED)
    parser.add_argument("--keyboard", action="store_true", help="Wait 2 s, then replay two Up presses")
    args = parser.parse_args()
    if args.keyboard and args.speed != DEMO_SPEED:
        parser.error("The keyboard demo uses +0.10 m/s")
    render(args.speed, args.keyboard)
