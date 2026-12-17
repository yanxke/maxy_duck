---
pipeline_tag: robotics
tags:
- microduck
- mujoco
- bicycle
- balance
- robotics
- simulation
- onnx
---

# Microduck on a bicycle

A 15-servo Microduck pedals a bicycle and steers by turning its head with the handlebar held in its beak. The jaw closes against the crossbar. The feet are clipped to the pedals, and the duck sits on a split saddle through friction alone. The wheels and fork have no motors.

The **Video Preview** shows one continuous 24-second run. The duck accelerates, steers left, steers right and straightens out. The high-speed request stays at +0.8 m/s. The model reduces its speed target for the turns. The overlay shows the requested maneuver, smoothed measured speed, heading and path. [Download the video](replay.mp4).

## Run locally

Use Python 3.12 and Git. The simulator runs on CPU. Download the complete repository for the vehicle, meshes, robot, servo models and controller. The standard browser simulator lacks this scene and the jaw actuator. These commands use [uv](https://docs.astral.sh/uv/).

~~~sh
uvx hf download bluepanda/microduck-bicycle --local-dir microduck-bicycle
cd microduck-bicycle
uv run --no-project --python 3.12 --with-requirements requirements.txt python demo.py
uv run --no-project --python 3.12 --with-requirements requirements.txt python ride.py
~~~

Alternatively install with python -m pip install -r requirements.txt inside a Python 3.12 virtual environment. Then run python demo.py for the headless test or python ride.py for the interactive viewer. On macOS use mjpython for the viewer. Tested on Windows. A display and OpenGL are needed for the interactive viewer.

Click the viewer to focus it. Start with gentle steering.

| Key | Action |
| --- | --- |
| ↑ / ↓ | Change signed speed by 0.1 m/s per press |
| ← / → | Change yaw request by 0.1 rad/s per press |
| C | Center steering |
| Space | Request zero speed and yaw |
| O / K | Open / close the beak |
| [ / ] | Adjust jaw target by 5 degrees |
| P / R / Q | Pause, restart or quit |

Requests range from −0.8 to +0.8 m/s and −0.5 to +0.5 rad/s. Actual speeds depend on balance and steering. The bicycle starts at up to 0.4 m/s and ramps to a straight-line target of up to 0.65 m/s. At yaw requests of 0.20 rad/s or higher in magnitude, the forward target drops to at most 0.46 m/s. Reverse riding is experimental. The bicycle can fall during reversals, turns or stops.

## Controller

[policy.onnx](policy.onnx) contains the complete controller. Fitted estimators infer pedal motion and speed using only the simulated IMU and servo encoders. The graph handles command ramps, steering, speed regulation, pedal preload, inverse kinematics and joint limits. Python forwards all 15 outputs unchanged to the servos. No wheel, fork, ground contact or world pose measurements enter the controller. The demo and renderer use simulator state for evaluation and display.

**ONNX interface.** Use float64 vectors at 50 Hz. Input `sensors[36]` contains trunk up direction (3), gyro (3), servo positions (15) and velocities (15) in actuator order. Positions are rounded to 4096 steps per revolution and velocities to 0.024 rad/s. Input `command[3]` is signed speed (m/s), yaw (rad/s) and jaw target (rad). Initialize `memory[7]` to zeros on reset and pass `next_memory` through unchanged on each tick. Outputs are `targets[15]` in absolute radians, `next_memory[7]` and `estimates[3]` for speed, yaw rate and crank phase. The model expects the geometry and servo timing in this simulator.

## Environment and replay

- [bicycle.xml](bicycle.xml) and [assets](https://huggingface.co/bluepanda/microduck-bicycle/tree/main/assets) contain the full scene with 39 meshes, a 1.6:1 pedal drive and a passive sliding handlebar stem.
- [ride.py](ride.py) loads the scene, sets up the starting pose, uses [cycle_sensors.py](cycle_sensors.py) for onboard readings, passes the commands and model memory to ONNX Runtime and forwards the resulting targets to BAM. Loading just the XML omits these runtime steps.
- [motor.py](motor.py) and [bam_servos.py](bam_servos.py) configure the [BAM](https://github.com/Rhoban/bam) servo models with a shared 7.4 V supply and random 15–30 ms command delay. The physics step is 5 ms with smaller steps during impacts.
- [demo.py](demo.py) runs the featured sequence with seed 0. To regenerate the preview, install Pillow 13.0.0 and imageio-ffmpeg 0.8.2, run python demo.py --save ride.npy and then python render.py ride.npy replay.mp4. The renderer uses a tracking camera and adds telemetry without changing the simulation.

## Test results and limitations

The featured run used seed 0. We repeated the same commands with servo delay seeds 1–8, checking that the trunk upright cosine stayed at least 0.82 and the beak-to-handlebar gap stayed within 5 mm. 7 of 8 additional runs finished. Seed 7 failed at 13.08 seconds. Peak grip offset in the featured run was 1.91 mm. These tests measure balance and grip on a flat floor. They do not establish tracking accuracy or hardware performance. The IMU is idealized and the contact geometry is simplified.

## Credits

Robot description, unchanged STL meshes, BAM integration and per-joint servo definitions © Pollen Robotics, from [microduck_rl](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf). The robot XML was adapted for the bicycle, handlebar, grip, pedal restraints, sensor channels and collisions. The motor loader is an adapted excerpt of scripts/infer_policy.py. See the [Apache 2.0 license](LICENSE) and [mesh terms](LICENSE-MODELS.md). The meshes and rendered video are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

