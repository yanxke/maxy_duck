---
pipeline_tag: robotics
library_name: onnx
tags:
- microduck
- microduck-policy
- mjlab
- reinforcement-learning
- simulation
- locomotion
- onnx
---

# Mad Spin

[**Play Mad Spin in the official Microduck simulator**](https://pollen-robotics-microduck-simulator.hf.space/?move=bluepanda%2Fmad-spin)

> **Camera tip:** Press **C** to turn off the chase camera before spinning. Drag on empty space to set a side view, then use the mouse wheel to zoom. Press **C** again to resume chase mode.

Click the floor to walk to a target. With no movement command the duck stands upright.

- **↑ / ↓** walk forward or backward.
- **↑ + ← / ↑ + →** strafe left or right. Hold ↑ first and release the sideways key first to avoid starting a spin.
- Hold **←** or **→** for roughly 2½ turns per second. Release to brake. Let the duck settle for about three seconds before changing direction. Try a six-second spin first. If the link opens the default walk, load `bluepanda/mad-spin` as a custom move in the [simulator](https://huggingface.co/spaces/pollen-robotics/microduck-simulator).

The 19-second Video Preview shows a continuous, real-time run with a tracking camera. The duck spins left for six seconds, stops, turns right for six seconds and brakes again. The overlay shows smoothed heading rate. The camera follows the robot, so use the floor grid to judge drift.

## How well does it turn?

The duck completed both turns and stops in **24 of 24** sequences used to tune braking and **11 of 12** additional sequences with new timings. In the tuning set, the median sustained rates were **15.78 rad/s left** and **15.81 rad/s right**, about 151 rpm. One additional run tipped during braking. Leave room for drift of several tenths of a meter.

The duck reached **12 of 12** floor targets at 30° intervals, 65 cm away. It stood at a trunk height of about **116 mm** at rest. Four continuous runs combined walking, stopping, spinning, backing up and strafing without a reset. See [walking and transition results](eval/walking.json).

The simulator sends forward speed and steering for clicks. The policy infers sideways and backward steps from those signals. It may turn along the way because it cannot see the target coordinates. Use the keys above for a specific gait.

The tests used the [official simulator source](https://huggingface.co/spaces/pollen-robotics/microduck-simulator/tree/a0d6bdcb515a73dbcae72ef6b5d281f18cf5da7d) in a headless replay with its custom move loader, robot geometry, flat arena, 50 Hz control loop, MuJoCo WASM 3.11.0 and ONNX Runtime Web 1.27.0. The video renders the recorded WASM joint and base poses with a separate MuJoCo camera and lighting. No speed-up or reset between directions.

- Each test used two opposite turns of 5.5–18 seconds each, with different start times and both orders.
- Heading rates exclude the first second of each turn. A pass required over 12 rad/s in each requested direction, an upright cosine above 0.57 and under 0.5 rad/s mean absolute heading rate in each stop's final half-second.
- [Full results and test protocol](eval/simulator.json) include failures. These are deterministic simulator trials with varied timing.

## Policy

Mad Spin adapts a locally trained PPO pivot-turn actor from [Microduck RL](https://github.com/pollen-robotics/microduck_rl). The original actor used ten observation frames and 15 motors. For the web version, the observation normalizer and repeated-frame projection are folded into the first layer. A cross-entropy search tuned motion gains and direction-specific targets on both turns. The graph mirrors the joints for right turns and uses the previous head-roll target to ramp the turn command and brake.

The walk slot expects one float32 input `obs` of shape `[1,61]` and returns `actions` of shape `[1,14]` at scale 1. The graph combines the pivot actor with the [Pollen Robotics velocity and standing policy](https://huggingface.co/pollen-robotics/microduck-policies) (velstand, © 2026 Pollen Robotics, [Apache 2.0](LICENSE)). The combined model adds a command adapter fitted by cross-entropy search over eight generations, waypoint steering, and a timed return to standing after braking. Both underlying networks retain their learned weights. Only full yaw (±1) with zero translation requests a spin. The current waypoint controller smooths yaw below that threshold.

[Previous spin-only release](https://huggingface.co/bluepanda/mad-spin/tree/72d0ba548cfe66b2792dbc6bda25bf451e2f1855)

**Simulation only.** Mad Spin has not been tested on physical hardware. High-speed turns can drift, topple or fail to brake. Use the standard leg configuration on level ground.

## Credits

Microduck robot meshes © [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl). The rendered preview uses those meshes with custom lighting, camera, floor and telemetry. The video is shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
