# maxy_duck 🦆

[English](README.md) · **中文**

在自己的 Windows 电脑上玩 [Pollen Robotics 的 Microduck](https://github.com/pollen-robotics/microduck)——一只 25 cm、靠强化学习走路的小鸭机器人。实机到货之前，先在仿真里把它跑起来、自己训练它走路。

- **仿真在 Windows 原生运行**：MuJoCo + 训练时同款的 BAM XL330 舵机模型 + Pollen 官方 ONNX 策略，画面由显卡直接渲染。
- **训练在 WSL 里跑**：官方 [microduck_rl](https://github.com/pollen-robotics/microduck_rl)（mjlab + rsl_rl PPO），4096 只鸭子并行。
- **网页训练监视器**：实时学习曲线、奖励拆解、阶段判断，一键把任意检查点拿到仿真器里试。
- **强化学习课程**：跟着 Hugging Face Deep RL Course，用自己训练的小鸭来理解每个概念。

## 我训练的结果

在 RTX 4090 上训练 `Mjlab-Velocity-Flat-MicroDuck`，6000 轮，约 4 小时 23 分。同一个仿真、同样的指令下对比：

| 策略 | 直走（指令 0.30 m/s） | 转弯（指令 1.5 rad/s） |
|---|---|---|
| 官方 `alpha_walking` | 0.110 m/s | 0.92 rad/s |
| **我的第 4500 轮**（`sim/policies/my_walk_4500.onnx`） | **0.163 m/s** | **1.36 rad/s** |
| 我的最终版（`sim/policies/my_walk_5999.onnx`） | 0.152 m/s | 1.34 rad/s |

> 仿真里跟指令跟得紧 ≠ 实机上更好。官方策略是针对实机调过的，这两个策略还没有上过真机。

## 需要什么

- Windows 10/11，NVIDIA 显卡（训练需要；只跑仿真的话不需要）
- WSL2 + Ubuntu（发行版名为 `Ubuntu`），WSL 里能运行 `nvidia-smi`
- Git

## 安装

**Windows（仿真）** —— 在仓库根目录的 PowerShell 里：

```powershell
powershell -ExecutionPolicy Bypass -File sim\setup_windows.ps1
```

会在 `sim\` 下建一个独立的 Python 3.12 环境（约 200 MB，不需要 PyTorch），拉取 `microduck_rl`（固定到 `cb70b79`），并从 Hugging Face 下载官方策略。

**WSL（训练）** —— 在 WSL 里、仓库根目录下：

```bash
bash wsl/setup_wsl.sh
```

会装 uv、拉取 `microduck_rl` 并装好 GPU 依赖（第一次几 GB），把 `wsl/` 里的脚本和监视器装到 `~/duck/`。

## 使用

| 双击 | 做什么 |
|---|---|
| `duck.bat` | 官方策略：走路、坐下（Y）、啄地（G）、踢球（K/L）、前滚翻（R） |
| `duck.bat roller` | 轮滑 |
| `try-my-duck.bat 4500` | 自己训练的策略（参数是检查点轮数，不写就是最新的） |
| `monitor.bat` | 训练监视器，打开 http://localhost:8765 |

**按键要在黑色终端窗口里按，不是在 3D 窗口里**：↑/↓ 加减速，←/→ 横着走，A/E 转弯，空格 停，P 随机推一把，Q 退出。鼠标在 3D 窗口里拖动视角。

## 自己训练

在 WSL 终端里（**这个终端要一直开着**，见下面的坑）：

```bash
SMOKE=1 ~/duck/train_walk.sh     # 先跑 5 轮检查配置
~/duck/train_walk.sh             # 正式训练：4096 环境 × 6000 轮
RUN_NAME=walk2 ITERS=3000 ~/duck/train_walk.sh
```

训练中双击 `monitor.bat` 看曲线；检查点每 250 轮存一次，在监视器里点"在仿真器里试"就能看它当前走成什么样。换了 `RUN_NAME` 的话，启动监视器时也要带上同样的 `RUN_NAME`。

## 强化学习课程

`course/index.html`，直接用浏览器打开。它跟着 [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course) 走，目前写完了第 1 单元（6 课 + LunarLander 实验），带可交互的小部件和测验。

> 这个页面原本是作为 claude.ai Artifact 发布的：在那里，开放题由 Claude 批改、有"问助教"，进度同步到云端。直接在浏览器里打开时这些 AI 功能不可用，进度只保存在本机浏览器，开放题可以展开"参考要点"自己对照。

## 踩过的坑

- **WSL 没有窗口连着时会整个关机**，用 `nohup` / `setsid` 放到后台的训练也会被悄悄杀掉。训练时保持一个 WSL 终端或 `monitor.bat` 开着。
- **Anaconda 自带旧的 VC++ 运行库（14.29）**，用它建的环境加载 `mujoco.dll` 会报 `WinError 1114`。所以 `setup_windows.ps1` 用 uv 装了一个独立的 Python。
- **WSLg 默认用 CPU 软件渲染（llvmpipe）**，WSL 里的 MuJoCo 窗口很卡。`GALLIUM_DRIVER=d3d12` 能换成显卡，但最流畅的还是直接在 Windows 上跑。
- **官方默认的 `velstand` 策略在 BAM 舵机模型下走不起来**，要加 `--no-bam`，所以 `duck.bat` 默认用 `alpha_walking` + `alpha_stand`。
- 官方的 `infer_policy.py` 用 Linux 的 `termios` 读键盘。`sim/infer_win.py` 在不修改官方文件的前提下，把这部分换成了 Windows 的 `msvcrt`。

## 目录

```
duck.bat / try-my-duck.bat / monitor.bat   Windows 启动脚本
sim/infer_win.py                           官方 infer_policy.py 的 Windows 包装
sim/setup_windows.ps1                      Windows 环境安装
sim/policies/my_walk_*.onnx                我训练的策略
wsl/                                       训练、导出、WSL 版仿真、WSL 环境安装
monitor/                                   训练监视器（标准库 Python + 单页 HTML）
course/                                    强化学习课程页面
```

## 致谢

- [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck) 和 [microduck_rl](https://github.com/pollen-robotics/microduck_rl)：机器人、训练环境和仿真脚本（Apache-2.0）。本仓库不包含它们的代码，由安装脚本拉取。
- [pollen-robotics/microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies)：官方策略（Apache-2.0），由安装脚本下载。
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course)。

本项目与 Pollen Robotics、Hugging Face 无关联。

## 许可证

[Apache-2.0](LICENSE)，和 Pollen 的官方仓库一致。包括 `sim/policies/` 里我训练的两个策略。
