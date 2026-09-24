#!/usr/bin/env bash
# WSL 版仿真器（日常请用 Windows 的 duck.bat，画面更流畅）。
# Microduck 真实仿真：MuJoCo + BAM XL330 舵机模型 + Pollen 官方 ONNX 策略
#   ~/duck/duck.sh           走路 + 坐下 + 啄地 + 踢球 + 前滚翻（带一个球）
#   ~/duck/duck.sh velstand  用 velstand 策略（官方默认，但在 BAM 模型下走不动，所以加了 --no-bam）
#   ~/duck/duck.sh roller    轮滑模式
# 按键在这个终端里输入，不是在 3D 窗口里。
export PATH="$HOME/.local/bin:$PATH"
# 用显卡渲染 3D 窗口（WSLg 默认是 CPU 软件渲染 llvmpipe，很卡）
export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
P=~/duck/policies
cd ~/duck/microduck_rl || exit 1
EXTRA=(--sitstand $P/alpha_sitstand.onnx
       --ground-pick $P/alpha_ground_pick.onnx
       --kick-left $P/ball_kick_left.onnx --kick-right $P/ball_kick_right.onnx
       --roulade $P/roulade.onnx --new-cmd-obs)
case "$1" in
  roller)   shift; exec uv run scripts/infer_policy.py --roller --walking $P/roller.onnx --action-scale 0.8 --new-cmd-obs "$@" ;;
  velstand) shift; exec uv run scripts/infer_policy.py --walking $P/velstand.onnx --no-bam "${EXTRA[@]}" "$@" ;;
  *)        exec uv run scripts/infer_policy.py --walking $P/alpha_walking.onnx --standing $P/alpha_stand.onnx "${EXTRA[@]}" "$@" ;;
esac
