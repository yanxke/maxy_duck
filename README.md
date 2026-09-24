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

This creates a standalone Python 3.12 environment under `sim\` (about 200 MB, no PyTorch), fetches `microduck_rl` pinned to `cb70b79`, and downloads the official policies from Hugging Face.

**WSL (training)** — inside WSL, from the repository root:

```bash
bash wsl/setup_wsl.sh
```

This installs uv, fetches `microduck_rl` with its GPU dependencies (several GB the first time), and installs the scripts in `wsl/` and the monitor into `~/duck/`.

## Usage

| Double-click | What it does |
|---|---|
| `duck.bat` | Official policies: walk, sit (Y), ground pick (G), kicks (K/L), forward roll (R) |
| `duck.bat roller` | Roller skating |
| `try-my-duck.bat 4500` | Your own trained policy (the argument is the checkpoint iteration; omit it for the latest) |
| `monitor.bat` | Training monitor at http://localhost:8765 |

**Type keys in the black console window, not in the 3D window**: ↑/↓ speed up / slow down, ←/→ step sideways, A/E turn, Space stop, P random push, Q quit. Drag with the mouse in the 3D window to move the camera.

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
- **The official default `velstand` policy does not walk under the BAM servo model**; it needs `--no-bam`. That is why `duck.bat` defaults to `alpha_walking` + `alpha_stand`.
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
