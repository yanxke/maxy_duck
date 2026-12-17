---
pipeline_tag: robotics
tags:
- microduck
- mujoco
- kayak
- robotics
- simulation
- onnx
---

# Microduck in a kayak

A 15-servo Microduck holds a single-bladed paddle in its beak. It looks down to pull through the water, lifts the paddle over the bow and changes sides. The duck sits freely on a padded seat with its heels forward. Contact and friction hold the rider and paddle in place. The kayak has no motor.

The **Video Preview** follows one continuous run. The duck pivots, paddles forward and then reverses without resetting the simulation or controller. [Download the 36-second replay](replay.mp4). The overlay shows elapsed time and the requested speed and turn rate. The table reports measured hull motion. During the reversal, the boat coasts forward before the paddle overcomes its momentum.

| Time | Request | Signed travel along the hull axis | Heading change |
| --- | --- | ---: | ---: |
| 0–12 s | Pivot left at +0.10 rad/s | +0.12 m | +80.4° |
| 12–24 s | Forward at +0.15 m/s, zero yaw | +1.26 m | −1.7° |
| 24–36 s | Reverse at −0.15 m/s, zero yaw | −0.30 m | −14.8° |

## Run locally

Download the complete repository. The standard Microduck browser scene lacks the kayak, water loads and paddle. This standalone MuJoCo scene runs on CPU. The commands below use Python 3.12, Git and [uv](https://docs.astral.sh/uv/).

~~~sh
uvx hf download bluepanda/microduck-kayak --local-dir microduck-kayak
cd microduck-kayak
uv run --no-project --python 3.12 --with-requirements requirements.txt python demo.py
uv run --no-project --python 3.12 --with-requirements requirements.txt python ride.py
~~~

Alternatively, install with `python -m pip install -r requirements.txt` in a Python 3.12 virtual environment. Run `python demo.py` for the headless test or `python ride.py --speed 0 --yaw 0.1` to start with a pivot. The viewer requires a display and OpenGL. On macOS use mjpython for the viewer. Tested on Windows.

Click the viewer to focus it.

| Key | Action |
| --- | --- |
| ↑ / ↓ | Adjust signed speed by 0.05 m/s up to ±0.15 |
| ← / → | Adjust yaw by 0.025 rad/s up to ±0.10 |
| C | Center steering |
| Space | Stop paddling and coast |
| O / K | Open or close the beak. Reset after dropping the paddle |
| [ / ] | Adjust the jaw by 5 degrees |
| P / R / Q | Pause, reset or quit |

At zero speed, the duck pivots by pulling on one side and back-paddling on the other. At ±0.15 m/s with yaw magnitude up to 0.05 rad/s, it takes two strokes per side. Slower speeds or sharper turns use alternating strokes. Pattern changes wait for the paddle to cross the bow.

## Controller and sensors

[policy.onnx](policy.onnx) contains the entire controller. It combines fitted stroke trajectories with command ramps, phase and pattern selection, gyro feedback, steering, jaw release and joint limits. Python passes the operator request and onboard measurements to ONNX, carries memory forward unchanged and sends all 15 outputs directly to the BAM servo simulator. The initial seated pose and passive contact and water forces are part of the environment.

Run the graph at 50 Hz with one-dimensional float64 tensors. Start memory at zero.

| Tensor | Contents |
| --- | --- |
| sensors [36] | Body-frame up direction, gyro in rad/s, 15 encoder positions and 15 velocities |
| command [3] | Signed speed in m/s, yaw in rad/s, jaw angle in radians |
| memory [7] | Previous next_memory |
| targets [15] | Servo angle requests in radians |
| next_memory [7] | Clock, ramped speed and yaw, phase, stroke gain, heading correction and filtered yaw rate |
| estimates [3] | Phase, filtered yaw rate and instantaneous yaw rate |

Only **four IMU channels** affect the graph. These are the Y and Z components of the up direction and angular velocity, at zero-based indices 1, 2, 4 and 5. The IMU orientation is idealized. The encoder slots preserve compatibility with the other riding models. The controller has no boat pose, water speed, paddle position, grip force, contact or external tracking input.

Joint order is left hip yaw, roll, pitch, left knee, left ankle, neck pitch, head pitch, yaw, roll, mouth, right hip yaw, roll, pitch, right knee and right ankle.

## Validation and limits

- Run `python audit.py` to compare all 15 applied targets, memory and diagnostics over 300 ticks with a direct ONNX run using just the four IMU channels. The results matched exactly.
- Run `python evaluate_kayak.py --sweep` for the hidden-state isolation test, beak release, a 58-second reversal sequence and 36 short trials. All passed in the packaged environment. Use `--strokes` or `--endurance` separately for longer checks.
- Run `python test_kayak_water.py` for buoyancy, drag, restoring torque and dry cockpit checks. To regenerate replay.mp4, install Pillow 10.1 or newer and imageio-ffmpeg and run `python render.py`.

Speed and yaw are requests. The kayak can drift during a pivot or a straight run, and individual strokes can outweigh a small turn request over short intervals. The still-water model integrates displaced hull volume and estimates drag and pressure on immersed paddle panels. Waves, wakes, flooding and swimming after ejection are omitted. This simulation has not been validated on hardware.

## Credits

Robot description, unchanged STL meshes, BAM integration and per-joint servo definitions © Pollen Robotics, from [microduck_rl](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf). The XML was adapted for the hull, seat, paddle, beak pads and collisions. The motor loader is adapted from scripts/infer_policy.py. See the [Apache 2.0 license](LICENSE) and [mesh terms](LICENSE-MODELS.md). The meshes and rendered video are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
