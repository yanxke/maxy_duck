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

脚本在 `sim\` 下创建独立的 Python 3.12 环境（无需 PyTorch），安装固定到 `5cb94ac` 的量产版仿真代码，并从 Hugging Face 下载官方策略。Windows 仿真包含 15 个执行器（含鸭嘴），左右髋关节俯仰、左右膝关节和颈部俯仰使用金属齿轮 XL330 模型。

**WSL（训练）** —— 在 WSL 里、仓库根目录下：

```bash
bash wsl/setup_wsl.sh
```

会装 uv、拉取 `microduck_rl` 并装好 GPU 依赖（第一次几 GB），把 `wsl/` 里的脚本和监视器装到 `~/duck/`。

## 使用

| 双击 | 做什么 |
|---|---|
| `duck.bat` | 优先加载已安装的 `walk50-rough.onnx`，否则使用官方行走和动作策略 |
| `duck.bat roller` | 轮滑 |
| `duck.bat unicycle-beam` | 骑独轮车，嘴里叼着 62 厘米长的配重平衡杆 |
| `duck.bat unicycle` | 默认使用带平衡杆的独轮车，与 `unicycle-beam` 相同 |
| `duck.bat unicycle-bare` | 原版无杆独轮车 |
| `duck.bat bicycle` | 用嘴控制车把的自行车 |
| `duck.bat tricycle` | 用嘴控制车把的三轮车 |
| `duck.bat fast-turn` | 本地训练的快速原地转向策略 |
| `try-my-duck.bat 4500` | 自己训练的策略（参数是检查点轮数，不写就是最新的） |
| `monitor.bat` | 训练监视器，打开 http://localhost:8765 |

### 高空钢索独轮车

运行 `duck.bat highwire` 从侧面低角度观察钢索，初始速度指令为 0。按两次 ↑ 请求 +0.10 米/秒。运行 `duck.bat highwire --speed 0.10`  [向前过桥](sim/highwire-demo.mp4)，或运行 `duck.bat highwire --speed -0.10` [从对面屋顶倒骑](sim/highwire-reverse.mp4)。↑ 和 ↓ 每次调整 0.05 米/秒，范围为 ±0.25 米/秒。速度经过零即可换向，无须重置。空格请求停车，P 暂停，R 重置，Q 退出。

小鸭跌落时，相机保持原位并转向跟随。经过两秒仿真时间后自动重新开始，并恢复原来的视角和距离。暂停时倒计时也会暂停。

直径 92 毫米的轮胎宽 20 毫米，采用圆润的橡胶外形和无凹槽的圆柱接触模型。两栋楼之间跨度为 2.7 米。直径 16 毫米的钢索由 12 段可摆动的刚性杆件组成，受重力和轮胎接触力影响。两侧屋顶上的钢索固定。模型假设线密度为 1 千克/米，关节有阻尼，忽略轴向伸长。仿真中点空载下垂 50.5 毫米，以 +0.10 米/秒指令骑行时最大下垂 55.4 毫米。

ONNX 控制器仅使用机载传感器，通过踏板运动估算行程，调整爬坡动作并在屋顶附近刹车。物理仿真、舵机和控制策略分别以 600、200 和 50 赫兹运行。实际速度与指令可能不同。默认种子 0 下，直接以 ±0.10 米/秒启动均能到达对面屋顶并停车。延迟启动、变速及换向仍可能跌落，尤其是到达屋顶时。添加 `--test` 可进行无界面测试，运行 `sim/test_highwire.py` 可验证中途换向。安装 ONNX 后，运行 `sim/train_highwire.py` 可搜索双向踏板增益并单独保存候选模型。添加 `--hips --seeds 1` 可比较 12 种启动方式下的髋关节反馈。

[按键演示](sim/highwire-keyboard.mp4) 在静止 2 秒后，以 200 毫秒间隔按两次 ↑。控制器根据估计行程中点的头部横滚编码器读数选择髋关节反馈。此演示使用了调参时的启动时序。另测 32 次延迟启动，29 次到达对面屋顶，仅 1 次稳定停车。

### 皮划艇

运行 `duck.bat kayak` 或[观看 36 秒演示](sim/kayak-demo.mp4)。小鸭用嘴夹住约 30 厘米长的单叶桨，低头在两侧划水，回桨时抬起越过船头。桨柄靠喙垫夹持，小鸭双腿前伸，脚跟放在垫子上，坐在带低靠背的开放式座椅上。身体没有固定装置，可以滑动或跌出船舱。

静水模型根据船体浸没体积计算浮力和力矩，并模拟阻力和升沉阻尼。桨叶各部分的受力取决于浸水程度、朝向和速度。模型未模拟波浪、尾流、进水或落水后的游动，阻力系数尚未在实机验证。运行 `sim/test_kayak_water.py` 检查水动力和座椅接触，运行 `sim/evaluate_kayak.py --endurance` 检查六组一分钟的满速前进和倒退测试。

运行 `duck.bat kayak --speed 0 --yaw 0.10` 可以原地左转，负角速度则右转。小鸭一侧正划、另一侧倒划，尽量抵消前后推力。没有位置或水速传感器，转弯时仍会漂移。

前进或倒退指令为 ±0.15 米/秒且转向指令绝对值不超过 0.05 弧度/秒时，每侧连续划两次再换边。试用 `duck.bat kayak --speed -0.15 --yaw 0.025`。低速或急转时左右交替划水。ONNX 模型在桨经过船头时切换模式。运行 `sim/evaluate_kayak.py --strokes` 可测量转速、漂移及划桨顺序。

↑/↓ 每次调整 0.05 米/秒，上限为正负 0.15 米/秒。←/→ 每次调整 0.025 弧度/秒，上限为正负 0.10 弧度/秒。C 回正，空格停止划桨并滑行，O 张嘴，K 闭嘴，R 重置，P 暂停，Q 退出。速度指令调节划桨频率和力度，实际速度可能有偏差。倒划示例为 `duck.bat kayak --speed -0.10 --yaw 0.05`。

全部控制逻辑和 15 个舵机目标均由 `sim/policies/ride-kayak.onnx` 生成。反馈只使用机身 IMU 的重力方向和角速度。船体、桨和水面信息仅供物理仿真和评估使用。用模拟器的 Python 运行 `sim/evaluate_kayak.py --sweep` 可检查传感器隔离、松嘴、换向和 36 次短程测试。安装 onnx 后运行 `sim/train_kayak.py --rebuild` 可重新导出模型。

### 骑行

骑行窗口默认隐藏两侧面板。↑/↓ 每次增减 0.10 米/秒，经过零点后反向骑行，切换方向不会重置。←/→ 或 A/D 每次调整转向角速度 0.10 弧度/秒。C 回正，空格将速度和转向指令归零，P 暂停或继续，R 按启动参数重新开始，Q 退出。

O 张嘴，K 闭嘴，[ / ] 每次将舵机目标减小或增大 5°。启动参数 `--mouth` 使用弧度。终端每秒显示速度及转向指令、模型估算值和嘴部目标角度及实际角度。张嘴后平衡杆会掉落，按 R 重新上车。

试用 `duck.bat unicycle --speed 0.4 --turn 1` 或 `duck.bat unicycle --speed -0.4 --yaw -0.5`。加上 `--seconds 10` 可无界面运行。独轮车速度指令上限为正负 0.4 米/秒，其他车辆为正负 0.8 米/秒。转向角速度指令上限分别为独轮车 0.5、自行车 0.5、三轮车 1.2 弧度/秒。带杆独轮车转向时会降低最高车速，前进速度为 0.3 米/秒时，最大转向指令下实测约为 0.10–0.11 弧度/秒。无杆独轮车转向较弱。实际速度受车速、平衡和脚踏位置影响。起步后逐渐转向。低速、换向及急转时可能摔倒，尤其是无杆独轮车和自行车倒骑时。

运行 `sim\.venv\Scripts\python.exe sim\evaluate_rides.py --controls` 检查按键、静态倾倒和连续换向。省略 `--controls` 可做随机扰动测试。

车架与机器人独立运动。两块 23 × 8 毫米的防滑垫支撑髋部舵机外壳，腿部舵机通过脚踏约束轻微下拉，机器人可以滑动或离座。参见[打印文件与安装尺寸](sim/saddle/README.md)。脚踏约束允许脚部旋转及双向施力。独轮车直接驱动，自行车和三轮车通过 1.6:1 传动比驱动一个后轮，三轮车另一个后轮可自由转动。自行车和三轮车使用直径 8 毫米的横把，由与平衡杆相同的摩擦垫夹持，喙张开约 11°。转头时靠摩擦力控制前叉，滑动杆与被动转轴可适应转动中心的差异。张嘴会松开横把，横把仍连接在前叉上。平衡杆由上喙和舵机驱动的下颌通过摩擦垫夹持，可滑动或掉落。轮胎宽 10 毫米，使用椭球碰撞体，每个车轮与地面只有一个接触点，轮辋和辐条仅用于显示，车体内部碰撞经过简化。摔倒时机器人外壳和车架会与地面接触，仿真减小物理步长，舵机更新周期不变。所有动力来自机器人的 15 个执行器。

带杆独轮车的速度指令归零后先减速，再利用曲柄累计转角在附近的稳定脚踏位置保持平衡，允许小幅调整。按空格同时将转向归零。速度指令离开零时自动解除保持。无杆版本没有此功能。

**自行车和三轮车**与独轮车使用相同的分体式摩擦车座。控制器位于 `sim/policies/ride-bicycle.onnx` 和 `sim/policies/ride-tricycle.onnx`。估算器、逆运动学表、踏板预紧、速度渐变、转向限幅和平衡控制均在模型内。每秒读取 50 次机身 IMU 的重力方向和角速度，以及 15 个舵机的量化位置和速度。控制器不读取轮速、车把角度、世界位姿、地速或接触力。IMU 为理想化模型，尚未实机测试。

试运行 `duck.bat bicycle --speed 0.8 --yaw 0.5`。控制台显示用户指令、模型内部目标和估算值。自行车起步目标上限为 0.4 m/s，直行时逐渐加速到最高 0.65 m/s，转向请求达到 ±0.20 rad/s 时降至最高 0.46 m/s。按 C 回正。倒骑仍处于试验阶段，内部转向限幅为 0.095 rad/s。长时间转弯、停车或换向仍可能摔倒。

ONNX 输入均为一维 float64 向量。`sensors[36]` 依次包含重力方向、陀螺仪、舵机位置及速度。`command[3]` 包含速度、转向角速度和嘴部目标角。`memory[7]` 在复位时清零，每步原样传回 `next_memory`。模型输出 15 个舵机的绝对角度、下一步记忆及速度、转向角速度和曲柄相位估计值。

用 `sim\.venv\Scripts\python.exe sim\evaluate_rides.py --cycles` 可复测 96 次独立起步的 10 秒试验。自行车前进通过 24/24，倒骑通过 10/24。三轮车前进和倒骑各通过 24/24。有失败时程序返回非零退出码。用 `--controls` 检查高速转向、夹持、车座和传感器隔离。原有 `ride_sweep.csv` 数据早于本次更新。

用 `sim\.venv\Scripts\python.exe sim\train_cycles.py OUTPUT_DIRECTORY` 离线拟合并替换三个 NPZ 估算器。安装 `onnx` 后运行 `sim\.venv\Scripts\python.exe sim\export_cycles.py` 重新导出两个 ONNX 模型。

带杆独轮车使用直径 92 毫米的车轮和 15.5 毫米曲柄。带杆模型 ride-beam.onnx 和无杆模型 ride-unicycle.onnx 均只使用机身 IMU 和 15 个舵机的位置与速度。踏板相位、速度估计、转向、平衡和舵机目标计算全部在 ONNX 内完成。带杆模型还估算绕轮胎接触点的角动量并负责停车平衡，通过头部驱动平衡杆，颈部和腿部调节俯仰及速度。自行车通过车把保持平衡，三轮车使用蹬踏速度反馈。无杆独轮车使用针对独立车架重新拟合的蹬踏参数。`wsl/train_ride.py` 只训练原版基础策略。

用仿真环境运行 `wsl/tune_riding.py BIKE_SLOW` 可进行交叉熵搜索，其他参数组包括 `TRIKE_STEER`、`BEAM_BALANCE` 和 `BARE_BALANCE`。脚本输出候选参数，不覆盖现用控制器。加 `--sweep` 可测试各档速度和转向组合，最后两列分别表示是否保持平衡及夹持、是否跟踪指令。结果在 `sim/ride_sweep.csv`，每组指令从静止状态测试一次，每次 10 秒。表中的 `beam` 代表默认带杆独轮车，`unicycle` 代表无杆版本。包括静止时要求三轮车转向等无法实现的指令。

### 行走与轮滑

在终端窗口操作。↑/↓ 每次增减 0.1 m/s 的前后速度，←/→ 每次增减 0.1 m/s 的横向速度。行走模式下，A/E 每次增减 1 rad/s 的转向角速度。轮滑模式下，←/→ 用于转向。空格清零速度指令，P 随机推一把，Q 退出。鼠标在 3D 窗口里拖动视角。

默认行走速度指令范围为后退 −1.0 m/s 到前进 +1.0 m/s。可通过 `--max-forward-speed 0.8` 修改前进速度上限，同时保留原有的初始速度。使用 `--max-turn-speed` 设置转向角速度的绝对值上限，单位为 rad/s。

`duck.bat fast-turn` 启动时的速度指令为零。多次按 A 或 E 可逐步增加转向角速度，按空格停止。运行 `duck.bat fast-turn --walking sim\policies\fast-turn-20.onnx --max-turn-speed 20` 可试用本地训练的 20 rad/s 实验策略。要试用 15 rad/s 版本，请改用 `fast-turn-15.onnx` 和 `--max-turn-speed 15`。

[在官方模拟器中试用 Mad Spin](https://pollen-robotics-microduck-simulator.hf.space/?move=bluepanda%2Fmad-spin) 或[观看视频](https://huggingface.co/bluepanda/mad-spin/resolve/main/media/preview.mp4)。点击地面走向目标，用 ↑/↓ 前进或后退，按住 ↑ 再按 ←/→ 横移。按住 ← 或 → 旋转，松开刹车，等约三秒再反向。网页版使用 14 个动作输出，Windows 版使用独立的 15 舵机模型。

运行 `duck.bat pivot-turn` 可试用低漂移旋转模式。静止后以每秒约六次的速度按 A 或 E 共 16 次，空格制动。该模式将左转动作镜像用于右转，并用仿真中的世界坐标和朝向修正策略输入，仍只使用原有 15 个舵机。实机需要独立定位。仍可能漂移或摔倒，尤其是右转。若只测试训练后的策略，可运行 `duck.bat max-turn --walking sim\policies\turn-pivot-50.onnx --max-turn-speed 16`。

运行 `duck.bat fast-turn --walking sim\policies\fast-turn-orbit.onnx --max-turn-speed 17` 可试用允许倾斜、逐渐制动的转向策略。另一版持续旋转策略使用 `fast-turn-spin.onnx` 和 `--max-turn-speed 20`。这两个本地模型都可能漂移或摔倒。指令上限是目标值，成功试验中五秒内的平均转速约为 14 rad/s。

运行 `duck.bat max-turn` 可试用高速旋转策略，指令上限为 19 rad/s。从静止开始，每秒按约六次 A 或 E，按空格制动。该本地模型可能漂移或摔倒。要试用 Windows 单次测试中转速最高的早期版本，请运行 `duck.bat max-turn --walking sim\policies\max-turn-150.onnx`。

运行 `duck.bat max-turn --walking sim\policies\turn-history.onnx` 可测试本地训练的历史观测模型。换成 `turn-gru.onnx` 或 `turn-mlp.onnx` 可比较另外两个模型。三者均使用 15 个执行器，指令上限为 19 rad/s。历史模型为每项观测保留十帧，GRU 在控制步之间传递 256 个状态值。每次测试前重启模拟器即可清空记忆。

运行 `duck.bat max-turn --walking sim\policies\turn-history-next-200.onnx` 可试用继续训练的十帧模型。连续按 A 或 E 加速，按空格制动。运行 `sim\.venv\Scripts\python.exe sim\evaluate_turn_win.py sim\policies\turn-history-next-200.onnx --seeds 532` 可在无界面模式下复测两个方向。CSV 包含五秒平均转速、制动时间、最大位移、最大倾角和最慢一秒的平均转速。仅 `ok=1` 的试验完成了全部动作。

运行 `duck.bat max-turn --walking sim\policies\turn-heading-100.onnx` 可试用更快的十帧模型。训练奖励地面投影航向角的持续变化。第 50、100、150、200 次迭代的本地模型均使用 19 rad/s 的启动指令上限。第 50 次迭代的模型在 Windows 单次测试中转速最高，但可能漂移超过一米。复测命令为 `sim\.venv\Scripts\python.exe sim\evaluate_turn_win.py sim\policies\turn-heading-50.onnx --seeds 7`。

运行 `duck.bat --walking sim\policies\alpha_walking.onnx` 可使用官方行走策略及坐下（Y）、啄地（G）、踢球（K/L）和前滚翻（R）。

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
- **`duck.bat velstand` 使用量产版 BAM 舵机模型及其指令延迟。**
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
