from kayak import Kayak, PaddleCommands, ripple_texture, Path, np, mj
from demo import PROGRAM
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

r = Kayak()
r.reset()
m, d = r.m, r.d
ripple_texture(m)
m.vis.global_.offwidth = 1280
m.vis.global_.offheight = 720
m.vis.quality.offsamples = 4
m.vis.headlight.ambient[:] = 0.45
m.vis.headlight.diffuse[:] = 0.6
m.light_diffuse[:] = 0.6
poses = []
labels = []
try:
    font = ImageFont.truetype("segoeuib.ttf", 27)
    small = ImageFont.truetype("segoeui.ttf", 21)
except OSError:
    font = ImageFont.load_default(size=27)
    small = ImageFont.load_default(size=21)
cmd = PaddleCommands(r, 0, 0)
for duration, v, w in PROGRAM:
    cmd.speed, cmd.yaw = v, w
    label = "Pivot" if not v else ("Forward" if v > 0 else "Reverse")
    for i in range(duration * 50):
        cmd.step()
        assert abs(d.time - (len(poses) + 1) / 50) < 1e-6
        assert np.linalg.norm(d.body("paddle").xpos - d.site("bite").xpos) < 0.005
        labels.append((label, v, w))
        poses.append(d.qpos.copy())
cam = mj.MjvCamera()


def smooth(v):
    return np.convolve(np.pad(v, 14, mode="edge"), np.ones(29) / 29, "valid")


points = np.stack([smooth(x) for x in np.array(poses)[:, :2].T], axis=1)
cam.distance = 1.04
cam.azimuth = 175
cam.elevation = -40
with mj.Renderer(m, height=720, width=1280) as ren:
    video = imageio_ffmpeg.write_frames(
        str(Path.cwd() / "replay.mp4"),
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=["-movflags", "+faststart", "-threads", "4"],
    )
    video.send(None)
    try:
        for i in range(0, len(poses), 2):
            d.qpos[:] = poses[i]
            r.update_surface()
            mj.mj_forward(m, d)
            label, v, w = labels[i]
            cam.lookat[:] = [*points[i], 0.09]
            ren.update_scene(d, camera=cam)
            im = Image.fromarray(ren.render())
            pen = ImageDraw.Draw(im, "RGBA")
            pen.rounded_rectangle((32, 30, 505, 122), radius=14, fill=(8, 29, 47, 224))
            pen.text(
                (50, 39),
                f"Microduck    /    {label}",
                font=font,
                fill="white",
            )
            pen.text((472, 43), f"{i / 50:04.1f} s", anchor="ra", font=small, fill="white")
            pen.text((50, 80), f"Command   {v:+.2f} m/s    {w:+.3f} rad/s", font=small, fill="#72f2da")
            video.send(im.tobytes())
    finally:
        video.close()
data = imageio_ffmpeg.read_frames("replay.mp4")
print(next(data)["duration"], sum(1 for _ in data))

