#!/usr/bin/env bash
# 在 WSL Ubuntu 里准备训练环境，并把本仓库的 WSL 脚本和监视器装到 ~/duck。
#   bash wsl/setup_wsl.sh        （在仓库根目录里，从 WSL 运行）
# 需要：NVIDIA 显卡 + WSL 里能用 nvidia-smi。第一次会下载约几 GB 的 PyTorch/CUDA 依赖。
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
MICRODUCK_RL_COMMIT=cb70b792312d559a4da09064d92009079671815f
export PATH="$HOME/.local/bin:$PATH" UV_HTTP_TIMEOUT=600

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/duck/policies ~/duck/monitor

if [ ! -d ~/duck/microduck_rl/.git ]; then
  git init -q ~/duck/microduck_rl
  git -C ~/duck/microduck_rl remote add origin https://github.com/pollen-robotics/microduck_rl
fi
git -C ~/duck/microduck_rl fetch -q --depth 1 origin "$MICRODUCK_RL_COMMIT"
git -C ~/duck/microduck_rl checkout -q FETCH_HEAD
(cd ~/duck/microduck_rl && uv sync)

# Pollen 官方策略（Apache-2.0，来自 Hugging Face）
for f in manifest.json velstand.onnx alpha_walking.onnx alpha_stand.onnx alpha_sitstand.onnx alpha_ground_pick.onnx \
         roulade.onnx ball_kick_left.onnx ball_kick_right.onnx roller.onnx roller_crouch.onnx; do
  [ -s ~/duck/policies/$f ] || curl -fsSL -o ~/duck/policies/$f "https://huggingface.co/pollen-robotics/microduck-policies/resolve/main/$f"
done

for f in try.sh duck.sh train_walk.sh; do install -m 755 "$HERE/$f" ~/duck/$f; sed -i 's/\r$//' ~/duck/$f; done
install -m 644 "$REPO/monitor/server.py" "$REPO/monitor/index.html" ~/duck/monitor/
sed -i 's/\r$//' ~/duck/monitor/server.py

(cd ~/duck/microduck_rl && uv run python -c "import mujoco, onnxruntime, bam; print('OK: mujoco', mujoco.__version__)") 2>&1 | grep -v onnxruntime
echo "WSL 这边好了。试一下：SMOKE=1 ~/duck/train_walk.sh"
