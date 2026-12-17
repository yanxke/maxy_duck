"""Render a demo.py trajectory with a tracking camera and measured telemetry."""

import sys
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from ride import Ride

r = Ride()
m, d = r.m, r.d
W, H = 1280, 720
m.vis.global_.offwidth = W
m.vis.global_.offheight = H
m.vis.quality.offsamples = 4
m.vis.headlight.ambient[:] = 0.47
m.vis.headlight.diffuse[:] = 0.57
m.light_diffuse[:] = 0.57
m.light_dir[0] = [-0.35, 0.3, -1]
cam = mj.MjvCamera()
cam.distance = 0.65
cam.elevation = -19
cam.azimuth = 235
data = np.load(sys.argv[1], allow_pickle=False)
xy = data[:, 7:9]
scale = min(145, 144 / max(0.001, np.ptp(xy[:, 0])), 108 / max(0.001, np.ptp(xy[:, 1])))
track = (xy - (xy.max(axis=0) + xy.min(axis=0)) / 2) * [scale, -scale] + [1152, 596]


def smooth(values, n):
    return np.convolve(
        np.pad(values, n, mode="edge"), np.ones(2 * n + 1) / (2 * n + 1), "valid"
    )


focus = np.stack([smooth(v, 8) for v in xy.T], axis=1)
speed = smooth(data[:, 3], 10)
heading = np.degrees(np.unwrap(data[:, 4]))


def font(size):
    for family in ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"]:
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


small, medium, large = font(19), font(27), font(37)
aqua = "#67f2db"
gold = "#ffbc43"
ink = (8, 22, 37, 223)


def frame(i):
    t, v, w = data[i, :3]
    d.qpos[:] = data[i, 7:]
    mj.mj_forward(m, d)
    cam.lookat[:] = [*focus[i], 0.145]
    ren.update_scene(d, camera=cam)
    im = Image.fromarray(ren.render())
    pen = ImageDraw.Draw(im, "RGBA")
    pen.rounded_rectangle((32, 28, 342, 127), 17, fill=ink)
    pen.text((53, 39), "MICRODUCK   /   MUJOCO", fill=aqua, font=small)
    pen.text((51, 62), "Tricycle", fill="white", font=large)
    pen.rounded_rectangle((980, 28, 1248, 127), 17, fill=ink)
    label = (
        "TURN RIGHT"
        if w < 0
        else "TURN LEFT"
        if w
        else "REVERSE"
        if v < 0
        else "FORWARD"
        if v
        else "STOP"
    )
    pen.text((1001, 39), "CMD    " + label, font=small, fill=gold)
    pen.text(
        (1000, 70),
        f"{speed[i]:+.2f} m/s    {heading[i]:.0f}\u00b0",
        font=medium,
        fill="white",
    )
    pen.rounded_rectangle((1057, 501, 1248, 667), 16, fill=ink)
    pen.text((1075, 510), "PATH   /   TOP VIEW", font=font14, fill=aqua)
    points = [tuple(point) for point in track[: i + 1 : 3]]
    if len(points) > 1:
        pen.line(points, fill=aqua, width=3)
    x, y = points[-1]
    pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill=gold)
    pen.rounded_rectangle((32, 616, 332, 667), 14, fill=ink)
    pen.text((50, 628), f"REAL TIME    /    {t:05.2f} s", fill="white", font=small)
    pen.rounded_rectangle((32, 687, 1248, 693), 3, fill=(255, 255, 255, 95))
    pen.rounded_rectangle(
        (32, 687, 38 + int(1210 * (i + 1) / len(data)), 693), 3, fill=aqua
    )
    return im


font14 = font(14)
with mj.Renderer(m, height=H, width=W) as ren:
    if len(sys.argv) > 2:
        video = imageio_ffmpeg.write_frames(
            sys.argv[2],
            (W, H),
            fps=50,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart", "-threads", "4"],
        )
        video.send(None)
        try:
            for i in range(len(data)):
                video.send(frame(i).tobytes())
        finally:
            video.close()
    else:
        for i in [46, 409, 850, 1105]:
            frame(i).resize((640, 360)).save(f"view{i}.png")
