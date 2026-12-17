---
pipeline_tag: robotics
tags:
- microduck
- mujoco
- unicycle
- balance
- robotics
- simulation
- onnx
---

# Microduck on a unicycle

**[Watch Microduck ride a high wire between two rooftops](https://huggingface.co/bluepanda/microduck-unicycle-highwire)** and try the crossing in MuJoCo.

A 15-servo Microduck pedals a unicycle while holding a 62 cm balancing beam in its beak. The wheel is unpowered. The rider balances by moving its head, neck and legs. Open the jaw and the beam can fall.

The **Video Preview** shows a continuous 25-second simulation with no resets. The duck rides forward, pedals backward, turns left and brakes. The overlay shows the requested maneuver, smoothed measured speed, heading and path. [Download the video](replay.mp4).

## Run locally

Use Python 3.12 and Git. Both versions simulate Microduck. The [official browser simulator](https://huggingface.co/spaces/pollen-robotics/microduck-simulator/blob/main/app/public/robot/mjlab/robot_allcollisions.xml) controls 14 joints. This setup adds a 15th servo to open and close the beak around the beam. It also includes the unicycle, pedals, saddle and free balancing beam, which the browser scene lacks. This package runs in local MuJoCo on CPU. The commands below use [uv](https://docs.astral.sh/uv/) and download the full repository, including the STL files.

~~~sh
uvx hf download bluepanda/microduck-unicycle --local-dir microduck-unicycle
cd microduck-unicycle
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
| Space | Brake and balance near a stable pedal position |
| O / K | Open / close the beak |
| [ / ] | Adjust jaw target by 5 degrees |
| P / R / Q | Pause, restart or quit |

For a ten-second headless run use python ride.py --speed 0.3 --yaw 0.15 --seconds 10. To start in reverse use python ride.py --speed -0.3. Requests are limited to ±0.4 m/s and ±0.5 rad/s. Actual speed and steering depend on balance. A zero request allows small corrective movements.

## How the rider balances

[policy.onnx](policy.onnx) contains the complete rider. A fitted estimator uses normalized measurements and pairwise products to infer pedal phase, pedal rate, forward speed and roll momentum. The graph includes the feedback laws, command ramps, steering limits, braking, stationary balance, inverse kinematics table, pedal preload and joint limits. It produces all 15 servo targets directly.

**ONNX interface.** Use float64 vectors at 50 Hz. Input `sensors[36]` contains trunk up direction (3), gyro (3), servo positions (15) and velocities (15) in actuator order. Positions are rounded to 4096 steps per revolution and velocities to 0.024 rad/s. Input `command[3]` is signed speed (m/s), yaw (rad/s) and jaw target (rad). Initialize `memory[7]` to zeros on reset and pass `next_memory` through unchanged on each tick. Outputs are `targets[15]` in absolute radians, `next_memory[7]` and `estimates[3]` for speed, yaw rate and crank phase. The model expects the geometry and servo timing in this simulator.

The estimator was trained with simulator labels from 74,133 samples. During riding, there is no direct measurement of crank angle, wheel speed, beam pose, ground contact, global position or body momentum in the control law. The simulation uses world state for physics integration, rendering and test metrics. The IMU orientation and gyro are idealized. This experiment does not establish that real sensor latency, drift, servo filtering or different grip materials will work on hardware.

## Reconstruct the environment

- [unicycle.xml](unicycle.xml) and [assets](https://huggingface.co/bluepanda/microduck-unicycle/tree/main/assets) contain the complete scene and 39 meshes. The 92 mm wheel, 15.5 mm crank arms, passive pedal clips, contact saddle, jaw pads and free beam are in the XML. The 8 mm shaft weighs 36 g with another 18 g at each end. Neither the saddle nor the beam is welded to the duck.
- [ride.py](ride.py) loads the scene, sets up the starting pose, uses [cycle_sensors.py](cycle_sensors.py) for onboard readings, passes the commands and model memory to ONNX Runtime and forwards the resulting targets to BAM. Loading just the XML omits these runtime steps.
- [motor.py](motor.py) and [bam_servos.py](bam_servos.py) configure the [BAM](https://github.com/Rhoban/bam) servo models with a shared 7.4 V supply and random 15–30 ms command delay. The physics step is 5 ms with smaller steps during impacts.
- [demo.py](demo.py) runs the featured sequence with seed 0. To regenerate the preview, install Pillow 13.0.0 and imageio-ffmpeg 0.8.2, run python demo.py --save ride.npy and then python render.py ride.npy replay.mp4. The renderer uses a tracking camera and adds telemetry without changing the simulation.

## Test results and limitations

In the recorded run the duck covered 0.90 m forward along the starting axis, backed up 0.63 m net, then changed heading by about 27° during the turn. Peak beam-center offset from the bite point was 0.24 mm.

**7 of 16** additional runs completed the sequence with varied servo delay seeds (200–215). A run stopped if the trunk upright cosine dropped below 0.82 or the grip offset exceeded 5 mm. Seeds 201, 203, 205, 207, 208, 209, 210, 211 and 215 failed. Turns and reversals can cause falls. The simulator uses simplified contact geometry and a level floor. This is a simulation experiment only.

## Credits

Robot description, unchanged STL meshes, BAM integration and per-joint servo definitions © Pollen Robotics, from [microduck_rl](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf). The robot XML was adapted for the unicycle, beam, grip, pedal restraints, sensor channels and collisions. The motor loader is an adapted excerpt of scripts/infer_policy.py. See the [Apache 2.0 license](LICENSE) and [mesh terms](LICENSE-MODELS.md). The meshes and rendered video are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

