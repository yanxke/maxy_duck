# maxy_duck 🦆

**English** · [中文](README.zh-CN.md)

Play with [Pollen Robotics' Microduck](https://github.com/pollen-robotics/microduck) — a 25 cm duck robot that walks with reinforcement-learned policies — on your own Windows PC. Run it in simulation and train it to walk yourself, before the real robot arrives.

- **Simulation runs natively on Windows**: MuJoCo + the same BAM XL330 servo model used in training + Pollen's official ONNX policies, rendered directly by your GPU.
- **Training runs in WSL**: the official [microduck_rl](https://github.com/pollen-robotics/microduck_rl) (mjlab + rsl_rl PPO), 4096 ducks in parallel.
- **Web training monitor**: live learning curves, a reward breakdown and a training-stage readout, plus one click to drive any checkpoint in the simulator.
- **Reinforcement learning course**: follows the Hugging Face Deep RL Course, explaining every concept through the duck you trained yourself.

> The launch scripts' messages, the monitor and the course are written in Chinese.

## My training results

`Mjlab-Velocity-Flat-MicroDuck` on an RTX 4090, 6000 iterations, about 4 h 23 min. Same simulator, same commands:

| Policy | Straight (command 0.30 m/s) | Turning (command 1.5 rad/s) |
|---|---|---|
| Official `alpha_walking` | 0.110 m/s | 0.92 rad/s |
| **Mine, iteration 4500** (`sim/policies/my_walk_4500.onnx`) | **0.163 m/s** | **1.36 rad/s** |
| Mine, final (`sim/policies/my_walk_5999.onnx`) | 0.152 m/s | 1.34 rad/s |

> Tracking commands more closely in simulation ≠ better on the real robot. The official policies are tuned for hardware; these two have never run on a real duck.

## Requirements

- Windows 10/11 with an NVIDIA GPU (needed for training; simulation alone runs without one)
- WSL2 with Ubuntu (distribution named `Ubuntu`), where `nvidia-smi` works
- Git

## Setup

**Windows (simulation)** — in PowerShell, from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File sim\setup_windows.ps1
```

This creates a standalone Python 3.12 environment under `sim\` without PyTorch, installs the production simulator pinned to `5cb94ac`, and downloads the official policies from Hugging Face. The Windows runner models the 15 actuators, including the beak, with metal-gear XL330 models on both hip-pitch joints, both knees, and neck pitch.

**WSL (training)** — inside WSL, from the repository root:

```bash
bash wsl/setup_wsl.sh
```

This installs uv, fetches `microduck_rl` with its GPU dependencies (several GB the first time), and installs the scripts in `wsl/` and the monitor into `~/duck/`.

## Usage

| Double-click | What it does |
|---|---|
| `duck.bat` | `walk50-rough.onnx` when installed, otherwise the stock walk and skills |
| `duck.bat roller` | Roller skating |
| `duck.bat unicycle-beam` | Unicycle with a 62 cm weighted beam held across the beak |
| `duck.bat unicycle` | Same balance-beam rig as `unicycle-beam`, tuned for reversing |
| `duck.bat unicycle-bare` | Original unicycle without a beam |
| `duck.bat bicycle` | Bicycle with beak steering |
| `duck.bat tricycle` | Tricycle with beak steering |
| `duck.bat fast-turn` | Run the locally trained fast in-place turning policy |
| `duck.bat max-turn` | Run the experimental high-speed spin policy with a 19 rad/s command cap |
| `duck.bat running` | Run the [MicroDuck running policy](https://huggingface.co/HannesVonEssen/microduck-running) at a 2.2 m/s command |
| `try-my-duck.bat 4500` | Your own trained policy (the argument is the checkpoint iteration; omit it for the latest) |
| `monitor.bat` | Training monitor at http://localhost:8765 |

### High wire

Run `duck.bat highwire` to start at 0 m/s with a low side view of the span. Press ↑ twice to request +0.10 m/s. Use `duck.bat highwire --speed 0.10` for a [forward crossing](sim/highwire-demo.mp4) or `duck.bat highwire --speed -0.10` for a [backward crossing](sim/highwire-reverse.mp4). Starting with a negative request places the rider on the far roof. ↑ and ↓ change signed speed by 0.05 m/s within ±0.25 m/s. Pass through zero to reverse without resetting. Space requests a stop, P pauses, R restarts and Q quits.

If the duck falls, the camera pivots in place to follow it. After two seconds of simulation time the ride restarts and the previous camera angle and distance return. Pausing also pauses the countdown.

The 92 mm wheel has a rounded 20 mm rubber tire and a single cylindrical contact approximation with no groove or guides. Twelve moving links represent a 16 mm steel rope across the 2.7 m gap. Gravity and wheel contact act on the links, which can swing sideways and vertically. The two roof sections are fixed. The model assumes 1 kg/m, damped joints and negligible axial stretch. Midpoint sag measured 50.5 mm unloaded and 55.4 mm during a +0.10 m/s crossing. These are simulation settings, not measured cable properties.

The ONNX policy uses onboard measurements to estimate travel from the pedals, adjust for the climb and brake near the roof. The physics solver runs at 600 Hz, motors at 200 Hz and the policy at 50 Hz. Actual speed can differ from the request. Both explicit ±0.10 m/s launches crossed and stopped on seed 0. Delayed starts, speed changes and reversals can cause falls, especially during landing.

The [keyboard demo](sim/highwire-keyboard.mp4) starts at rest for 2 seconds, then requests +0.05 and +0.10 m/s 200 ms apart. The policy selects hip feedback from the head-roll encoder near the estimated midpoint. This sequence was used for tuning. On 32 separate delayed starts, the duck reached the roof 29 times and passed the full crossing-and-stop test once. For a reproducible crossing, use the explicit speed commands above.

With ONNX installed, `sim/train_highwire.py` searches nearby pedal gains in both directions and saves a separate candidate model. Use `--hips --seeds 1` to compare hip feedback on the default delay seed across 12 launches.

Append `--test` to check a crossing headlessly. Without a speed request this checks ten seconds of stationary balance. Run `sim/test_highwire.py` with the simulator Python to test balance, launches, a live reversal and the fall camera. Use `sim/render_highwire.py` with imageio-ffmpeg to record the forward run or add `--speed -0.10` for reverse or `--keyboard` for the two-key launch.

### Kayak

Run `duck.bat kayak` or [watch the 36-second demo](sim/kayak-demo.mp4). The duck swings one 30 cm paddle over the bow, looks down to immerse the blade, and lifts it on recovery. The T-grip is held by contact with the beak pads. The duck sits freely in an open cockpit with its legs forward, heels on a pad and a low backrest. It can slide or fall out. The hull, rider and paddle move independently.

The still-water model integrates submerged hull volume and applies buoyancy at the displaced volume, with drag and heave damping. Each immersed blade panel experiences pressure and drag based on its orientation and velocity. The simulation omits waves, wakes, cockpit flooding and swimming after ejection. The drag coefficients have not been validated on hardware. Run `sim/test_kayak_water.py` to check buoyancy, drag, restoring torque and seat contact.

At zero speed, try `duck.bat kayak --speed 0 --yaw 0.10`. The duck pulls on one side and back-paddles on the other to pivot. A negative yaw turns right. Expect some drift, especially when entering a turn with momentum. The duck has no position or water-speed sensor.

At ±0.15 m/s with yaw from −0.05 to +0.05 rad/s, the duck takes two strokes on each side before switching. Try `duck.bat kayak --speed -0.15 --yaw 0.025`. Slower travel and sharper turns use alternating strokes. The model switches patterns as the paddle crosses the bow, so a change can take a few seconds. The paired sequence is programmed in ONNX and its stroke shape and timing were fitted separately for forward and reverse.

↑/↓ change the request by 0.05 m/s up to ±0.15. ←/→ adjust yaw by 0.025 rad/s up to ±0.10. C centers steering. Space stops paddling and lets the boat coast. O opens the beak, K closes it, R restarts, P pauses and Q quits. Try `duck.bat kayak --speed -0.10 --yaw 0.05`. Use the arrow keys to change speed and yaw independently. Speed requests control cadence and stroke power and can differ from actual speed, especially in turns.

`sim/policies/ride-kayak.onnx` contains the fitted forward and reverse stroke parameters, timing, gyro feedback, steering and all 15 servo targets at 50 Hz. It accepts the riding sensor, command and memory vectors described below. Only the trunk up direction and gyro are used for feedback. Its three diagnostic outputs are stroke phase, filtered yaw rate and instantaneous yaw rate. Water forces use simulator state internally. The policy receives no hull, paddle, water or position measurements.

Use the simulator Python with `sim/evaluate_kayak.py --sweep` to check onboard inputs, grip release, direction changes and 36 short runs. For offline training install `onnx` and run `sim/train_kayak.py --generations 6 --population 16 --model candidate.onnx` for a fresh cross-entropy search. Select `--group pairs` or `--group pivot` to tune the other strokes. Use `--rebuild` to export the included fitted strokes without retraining. Run `sim/evaluate_kayak.py --strokes` to measure yaw, displacement and blade entry sequences at three servo-delay seeds. In 20-second simulations, all 30 fast runs included two consecutive left-left-right-right sequences. During 24 zero-speed turns from rest, the farthest distance from the starting point ranged from 0.07 to 0.24 m. Use `sim/evaluate_kayak.py --endurance` to check six one-minute runs at full forward and reverse command while measuring rider movement relative to the hull. Actual rates can fall short of the request.

### Riding

The viewer opens with both panels hidden. ↑/↓ change signed speed by 0.10 m/s per tap. Go through zero to reverse without resetting. ←/→ or A/D adjust yaw by 0.10 rad/s per tap. C centers steering, Space requests zero speed and yaw, P pauses, R restarts with the launch settings and Q quits.

O opens the mouth, K closes it, and [ / ] decrease or increase the servo target by 5°. The launch option `--mouth` takes radians. The console reports speed and yaw commands alongside estimates from the ONNX model, plus commanded and actual jaw angles. Opening the beak drops the beam. R remounts it.

Try `duck.bat unicycle --speed 0.4 --turn 1` or `duck.bat unicycle --speed -0.4 --yaw -0.5`. Add `--seconds 10` for a headless test. Positive yaw requests a left turn. The normalized `--turn` range is −1 to 1. Speed command limits are ±0.4 m/s on unicycles and ±0.8 m/s otherwise. Yaw commands reach ±0.5 rad/s on both unicycles and the bicycle, and ±1.2 on the tricycle. The beam controller reduces top speed during turns. At 0.3 m/s, expect about 0.10–0.11 rad/s of sustained yaw at full steering. The bare unicycle turns more weakly. Actual rates vary with balance, speed and pedal phase. Steering ramps in after launch. The bicycle and unicycles can fall at low speeds, during reversals and on tight turns. The bare unicycle and bicycle are especially unreliable in reverse.

At zero speed the default beam unicycle brakes, then balances near the closest stable pedal position. The controller estimates the unwrapped crank angle from onboard feedback and allows small corrections. Space also centers yaw. Tapping ↑ or ↓ to leave zero releases the hold. The bare unicycle has no stationary hold. Test minute-long stops and restarts with `sim\.venv\Scripts\python.exe sim\evaluate_rides.py --stops`.

Run `sim\.venv\Scripts\python.exe sim\evaluate_rides.py --controls` for the key, passive tipping and continuous reversal checks. Use `--reverse` for twelve 15-second beam-unicycle trials and twelve double reversals, or omit flags for the randomized stress tests.

The frame moves independently of the robot. Two 23 × 8 mm friction pads support the hip servo housings, and a small leg target offset pulls against the foot clips. The duck can slide or lift off. See the [printable saddle and fit notes](sim/saddle/README.md). The pedal pins constrain both feet in three dimensions while allowing rotation. The unicycles use direct drive. The bicycle and tricycle have a 1.6:1 rear drive, and the second rear wheel on the tricycle rolls freely. The bicycle and tricycle use an 8 mm crossbar between the same beak pads as the balance beam. The jaw stays about 11° open against the bar. Head yaw pushes the fork through friction. A passive swivel and telescoping stem accommodate the different turning centers. Opening the jaw releases the bite while the bar remains on the fork. The free beam rests between friction pads on the upper beak and the servo-driven jaw. It can slip, fall and roll. The 10 mm wide tires use a smooth ellipsoid for a single ground contact per wheel. The visible rim and spokes have no collision surfaces. Robot mesh hulls and frame members contact the floor during falls. The simulation uses smaller physics steps during impacts while keeping the servo update period unchanged. Internal vehicle collisions remain simplified. There are no powered vehicle joints.

**Bicycle and tricycle feedback.** Both use the same split friction saddle as the unicycle. The active models are `sim/policies/ride-bicycle.onnx` and `sim/policies/ride-tricycle.onnx`. Each contains its estimators, inverse kinematics table, pedal preload, command ramps, steering and balance controller. The runtime supplies the onboard measurements and commands, passes back the previous model memory and sends the 15 outputs directly to the simulated servos. No wheel encoder, world pose, ground velocity, fork angle or contact feedback is supplied. The IMU is idealized. No hardware tests have been run.

Try `duck.bat bicycle --speed 0.8 --yaw 0.5`. The console shows requested, effective and estimated rates. The bicycle launches at up to 0.4 m/s, then ramps up to 0.65 m/s straight. At a yaw request of ±0.20 rad/s or more the forward speed target is limited to 0.46 m/s. Forward yaw is capped at the smaller of 0.20 rad/s and 0.45 times the ramped speed. Use C to center steering. Bicycle reverse is experimental and caps the internal yaw request at 0.095 rad/s. The bicycle can still topple during extended turns, stops or reversals.

**ONNX interface.** Use float64 vectors at 50 Hz. Input `sensors[36]` contains trunk up direction (3), gyro (3), servo positions (15) and velocities (15) in actuator order. Positions are rounded to 4096 steps per revolution and velocities to 0.024 rad/s. Input `command[3]` is signed speed (m/s), yaw (rad/s) and jaw target (rad). Initialize `memory[7]` to zeros on reset and pass `next_memory` through unchanged on each tick. Outputs are `targets[15]` in absolute radians, `next_memory[7]` and `estimates[3]` for speed, yaw rate and crank phase. The model expects the geometry and servo timing in this simulator.

Run `sim\.venv\Scripts\python.exe sim\evaluate_rides.py --cycles` to repeat 96 ten-second simulation trials with eight seeds per straight, left and right command. Bicycle forward passed 24/24, reverse 10/24. Tricycle forward and reverse passed 24/24 each. The command exits nonzero if any trial fails. Use `--controls` for fast changes of steering, grip, saddle and hidden-state checks. The older `ride_sweep.csv` predates these models.

**Offline training and export.** Run `sim\.venv\Scripts\python.exe sim\train_cycles.py OUTPUT_DIRECTORY` to refit the three estimators using simulation labels. This writes samples to the chosen directory and replaces the intermediate NPZ files. Install `onnx` in the simulator environment for export or handlebar tuning. Run `sim\.venv\Scripts\python.exe sim\export_cycles.py` to rebuild both ONNX files. The runtime needs only ONNX Runtime for inference.

The beam setup uses a 92 mm diameter wheel and a 15.5 mm crank arm. The riding models are `sim/policies/ride-beam.onnx` (default) and `sim/policies/ride-unicycle.onnx` (bare). Both use the ONNX interface above. Each graph estimates pedal motion and speed from onboard measurements and computes all 15 servo targets, including preload and limits. The beam graph also estimates roll momentum and handles braking and stationary balance. Python initializes the scene, supplies measurements and commands, and forwards the outputs without correction. Run `python sim/export_unicycles.py` with onnx installed to rebuild from the two fitted observer NPZ files. Only the ONNX files are needed at runtime for control. The head rolls and swings the beam while the neck and legs regulate pitch and speed. The bicycle balances through beak steering. The tricycle uses pedal speed feedback. The bare unicycle also uses fitted pedal gains for the free frame. `wsl/train_ride.py` trains the original base policies and does not regenerate the new feedback gains.

Use the simulator Python environment to run `wsl/tune_riding.py BIKE_SLOW` for cross-entropy tuning. The other groups are `TRIKE_STEER`, `BEAM_BALANCE` and `BARE_BALANCE`. The script prints candidate gains without overwriting the active controller. Add `--sweep` to test the active controller at each keyboard speed and yaw combination. Output columns give the vehicle, speed, yaw, upright with grip retained, and tracking pass. Tracking uses the average over the entire trial including launch. The last two columns are binary. Use `--steps 500` for ten-second trials. On Linux set `MICRODUCK_RL` to the production simulator checkout.

The saved `sim/ride_sweep.csv` covers one ten-second trial per speed and yaw pair, starting from rest with a randomized pedal phase and servo delay seed. The CSV vehicle name `unicycle` means the bare model, and `beam` means the default unicycle. Stability requires an upright trunk (vertical component at least 0.82) and less than 5 mm of grip offset where applicable. Tracking additionally requires mean speed and yaw errors below the larger of 0.09 m/s or 30% for speed and 0.025 rad/s or 40% for yaw. Commands include infeasible cases such as turning a stationary tricycle. These checks are simulations with one seed per pair.

### Walking and roller controls

Use the console window for keyboard controls. ↑/↓ adjust forward/backward velocity in 0.1 m/s steps, and ←/→ adjust lateral velocity by the same amount. In walking mode, A adds 1 rad/s to the yaw command and E subtracts 1 rad/s. In roller mode, ←/→ steer. Space clears the velocity command, P applies a random push, and Q quits. Drag with the mouse in the 3D window to move the camera.

The default walking command range is −1.0 m/s backward to +1.0 m/s forward. Use `--max-forward-speed 0.8` to set a different forward limit without changing the initial velocity. Use `--max-turn-speed` to limit the magnitude of the yaw command, in rad/s.

For `duck.bat running`, save the model's `policy.onnx` as `sim\policies\hannes-running.onnx`. The duck starts running on launch. Use Space to send a zero velocity command and relaunch to start a fresh run from the initial pose.

Use `duck.bat --walking path\to\policy.onnx` for a custom policy. A 65-input, 15-action policy launches by itself or with compatible policies you specify. The bundled 61-input, 14-action policies still run with the beak held at `--mouth` unless you supply `--mouth-wave`.

`duck.bat fast-turn` starts at rest. Press A or E repeatedly to build up the turn command, and press Space to stop. To try the locally trained 20 rad/s experiment, run `duck.bat fast-turn --walking sim\policies\fast-turn-20.onnx --max-turn-speed 20`. For the 15 rad/s experiment, use `fast-turn-15.onnx` and `--max-turn-speed 15`.

[Play Mad Spin in the official simulator](https://pollen-robotics-microduck-simulator.hf.space/?move=bluepanda%2Fmad-spin) or [watch the demo](https://huggingface.co/bluepanda/mad-spin/resolve/main/media/preview.mp4). Click the floor to walk, use ↑/↓ to walk forward/backward, or hold ↑ and add ←/→ to strafe. Hold ← or → to spin, release to brake and wait about three seconds before reversing. The [Hub model](https://huggingface.co/bluepanda/mad-spin) uses the 14-action web interface. Rebuild it with `uv run sim/mad_spin/export.py mad-spin.onnx`. The 15-servo Windows runner uses its own history model.

Run `duck.bat pivot-turn` for the lower-drift spin experiment. From rest, tap A or E 16 times at about six taps per second. Space brakes. The separate `max-turn` preset is unchanged. For the trained actor alone, run `duck.bat max-turn --walking sim\policies\turn-pivot-50.onnx --max-turn-speed 16`.

The ten-frame history actor was fine-tuned from history-heading iteration 200 for 150 PPO iterations on 512 environments. Checkpoint 50 was selected for sustained speed and stability. The training option `--steady-center` allows a 1.5 second settling period, then rewards small changes in filtered world position while allowing a periodic orbit. The Windows preset mirrors the left spin for right turns, including the observation history and leg actions. At yaw commands of 15 rad/s or higher in magnitude, it uses simulated world XY and heading to add a bounded correction to the two horizontal gyro inputs of the actor. It uses the existing 15 motors and needs an external position estimate to reproduce on hardware. It can still wander and fall, particularly on long runs.

To measure drift, run `sim\.venv\Scripts\python.exe sim\evaluate_turn_win.py sim\policies\turn-pivot-50.onnx --pivot --rates 16 --hold 62`. The first two seconds at full command are excluded. The remaining one-second XY averages define the orbit centers. The fitted velocity magnitude is in mm/s and the largest distance from the first center is in mm. The success flag checks initial rest, tilt, sustained direction over the final five seconds and braking within three seconds. It imposes no drift cutoff.

Try `duck.bat fast-turn --walking sim\policies\fast-turn-orbit.onnx --max-turn-speed 17` for a leaning turn with gentler braking. For the other sustained-spin experiment use `fast-turn-spin.onnx` with `--max-turn-speed 20`. Both local models can drift and fall. The command cap is a target. Successful tests averaged roughly 14 rad/s over five seconds.

For `duck.bat max-turn`, tap A or E repeatedly from rest, about six times per second. Press Space to brake. The locally trained policy can drift or fall. The earlier checkpoint with the fastest individual Windows trial is available via `duck.bat max-turn --walking sim\policies\max-turn-150.onnx`.

Compare the locally trained actors with `duck.bat max-turn --walking sim\policies\turn-history.onnx`. Substitute `turn-gru.onnx` or `turn-mlp.onnx` for the other two runs. All use the same 15 actuators and 19 rad/s command cap. The history model stacks ten frames per observation term. The GRU carries 256 values between control steps. Restart the simulator between trials to clear memory.

For the continued ten-frame run, use `duck.bat max-turn --walking sim\policies\turn-history-next-200.onnx`. Press A or E repeatedly from rest and Space to brake. To replay the seeded headless test in both directions, run `sim\.venv\Scripts\python.exe sim\evaluate_turn_win.py sim\policies\turn-history-next-200.onnx --seeds 532`. The CSV reports heading speed in rad/s over five seconds, stop time in seconds, maximum displacement in meters, peak tilt in degrees and slowest rolling second in rad/s. Only rows with `ok=1` completed the full maneuver.

For faster turns, run `duck.bat max-turn --walking sim\policies\turn-heading-100.onnx`. These ten-frame models reward sustained changes in ground-plane heading. Local checkpoints 50, 100, 150 and 200 share the same 19 rad/s launcher cap. Checkpoint 50 achieved the fastest individual Windows turn but can drift over a meter. Replay it with `sim\.venv\Scripts\python.exe sim\evaluate_turn_win.py sim\policies\turn-heading-50.onnx --seeds 7`.

Run `duck.bat --walking sim\policies\alpha_walking.onnx` to use the stock walker with sit (Y), ground pick (G), kicks (K/L), and forward roll (R).

## Train your own

In a WSL terminal (**keep this terminal open** — see the pitfalls below):

```bash
SMOKE=1 ~/duck/train_walk.sh     # 5 iterations first, to check the config
~/duck/train_walk.sh             # full run: 4096 envs × 6000 iterations
RUN_NAME=walk2 ITERS=3000 ~/duck/train_walk.sh
```

Double-click `monitor.bat` while it trains to watch the curves. A checkpoint is saved every 250 iterations; the monitor's "在仿真器里试" (try in simulator) button shows how that checkpoint walks right now. If you change `RUN_NAME`, start the monitor with the same `RUN_NAME`.

## Reinforcement learning course

Open `course/index.html` in a browser. It follows the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course); unit 1 is written (6 lessons + a LunarLander lab), with interactive widgets and quizzes.

> The page was originally published as a claude.ai Artifact, where Claude grades open-ended answers, a tutor answers questions, and progress syncs to the cloud. Opened directly in a browser, those AI features are unavailable: progress is saved in that browser only, and you check open-ended answers against the "参考要点" (key points) section yourself.

## Pitfalls we hit

- **WSL shuts down completely when no window is attached**, which silently kills training sent to the background with `nohup` / `setsid`. Keep a WSL terminal or `monitor.bat` open while training.
- **Anaconda ships an old VC++ runtime (14.29)**; environments built from it fail to load `mujoco.dll` with `WinError 1114`. That is why `setup_windows.ps1` installs a standalone Python with uv.
- **WSLg renders with the CPU by default (llvmpipe)**, so the MuJoCo window in WSL is choppy. `GALLIUM_DRIVER=d3d12` switches to the GPU, but running natively on Windows is still the smoothest.
- **`duck.bat velstand` uses production BAM servos and their command delay.**
- The official `infer_policy.py` reads the keyboard with Linux's `termios`. `sim/infer_win.py` swaps that part for Windows' `msvcrt` without modifying the official file.

## Layout

```
duck.bat / try-my-duck.bat / monitor.bat   Windows launchers
sim/infer_win.py                           Windows wrapper around the official infer_policy.py
sim/setup_windows.ps1                      Windows environment setup
sim/policies/my_walk_*.onnx                My trained policies
wsl/                                       Training, export, WSL simulator, WSL setup
monitor/                                   Training monitor (stdlib Python + one HTML page)
course/                                    Reinforcement learning course page
```

## Acknowledgements

- [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck) and [microduck_rl](https://github.com/pollen-robotics/microduck_rl): the robot, training environments and simulation script (Apache-2.0). Their code is not included here; the setup scripts fetch it.
- [pollen-robotics/microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies): the official policies (Apache-2.0), downloaded by the setup scripts.
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course).

This project is not affiliated with Pollen Robotics or Hugging Face.

## License

[Apache-2.0](LICENSE), the same as Pollen's official repositories. This includes my two trained policies in `sim/policies/`.
