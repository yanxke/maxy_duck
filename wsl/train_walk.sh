#!/usr/bin/env bash
# 训练 Microduck 行走策略（mjlab + rsl_rl PPO，GPU）。
#   ~/duck/train_walk.sh                       默认：4096 个并行环境，6000 轮，运行名 walk1
#   RUN_NAME=walk2 ITERS=3000 ~/duck/train_walk.sh
#   SMOKE=1 ~/duck/train_walk.sh               64 个环境跑 5 轮，先检查配置（官方建议长跑前必做）
#
# 注意：WSL 在没有任何窗口连着时会把整个 Linux 关掉，nohup/setsid 的后台进程也会被杀。
# 所以要么在一个一直开着的终端里前台跑这个脚本，要么同时开着 monitor.bat。
set -e
export PATH="$HOME/.local/bin:$PATH" WANDB_MODE=disabled PYTHONUNBUFFERED=1
RUN_NAME=${RUN_NAME:-walk1}
ITERS=${ITERS:-6000}
ENVS=${ENVS:-4096}
TASK=${TASK:-Mjlab-Velocity-Flat-MicroDuck}
cd ~/duck/microduck_rl
if [ -n "$SMOKE" ]; then
  exec uv run train "$TASK" --env.scene.num-envs 64 --agent.max-iterations 5 --agent.logger tensorboard --agent.run-name smoke
fi
LOG=~/duck/train_$RUN_NAME.log
echo "训练 $TASK · $ENVS 环境 · $ITERS 轮 · 运行名 $RUN_NAME"
echo "日志：$LOG（监视器：Windows 上双击 monitor.bat，RUN_NAME=$RUN_NAME）"
# 日志用 tensorboard，不需要登录 wandb；检查点每 250 轮存一次，在 logs/rsl_rl/velocity/*_$RUN_NAME/
uv run train "$TASK" --env.scene.num-envs "$ENVS" --agent.max-iterations "$ITERS" \
  --agent.logger tensorboard --agent.run-name "$RUN_NAME" 2>&1 | tee "$LOG"
