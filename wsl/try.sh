#!/usr/bin/env bash
# 把训练中（或训练完）的检查点导出成 ONNX，然后放进仿真器里看它走得怎么样。
#   ~/duck/try.sh            最新检查点
#   ~/duck/try.sh 1500       第 1500 轮的检查点
#   EXPORT_ONLY=<dir> ~/duck/try.sh [iter]   只导出并复制到 <dir>（Windows 原生仿真用，try-my-duck.bat 会这样调用）
#   RUN_NAME=walk2 ~/duck/try.sh             换一个训练运行（默认 walk1）
export PATH="$HOME/.local/bin:$PATH" WANDB_MODE=disabled
# 在 WSL 里开 3D 窗口时用显卡渲染（WSLg 默认是 CPU 软件渲染 llvmpipe，很卡）
export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
RUN_NAME=${RUN_NAME:-walk1}
cd ~/duck/microduck_rl || exit 1
RUN=$(ls -td logs/rsl_rl/velocity/*_"$RUN_NAME" 2>/dev/null | head -1)
[ -n "$RUN" ] || { echo "找不到训练运行 *_$RUN_NAME"; exit 1; }
if [ -n "$1" ]; then CK="$RUN/model_$1.pt"; else CK=$(ls -t "$RUN"/model_*.pt | head -1); fi
[ -f "$CK" ] || { echo "找不到检查点: $CK"; exit 1; }
N=$(basename "$CK" .pt | sed 's/model_//')
OUT=~/duck/policies/my_${RUN_NAME#walk}_$N.onnx
[ "$RUN_NAME" = walk1 ] && OUT=~/duck/policies/my_walk_$N.onnx
mkdir -p ~/duck/policies
if [ ! -f "$OUT" ] || [ "$CK" -nt "$OUT" ]; then
  echo "导出第 $N 轮 -> $OUT"
  uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck --checkpoint-file "$CK" --onnx-file "$OUT" 2>&1 | grep -E 'Written|Error'
fi
if [ -n "$EXPORT_ONLY" ]; then cp "$OUT" "$EXPORT_ONLY/" && basename "$OUT"; exit 0; fi
echo "启动仿真：↑ 前进  A/E 转弯  空格 停  P 推一把  Q 退出（在这个窗口按键）"
exec uv run scripts/infer_policy.py --walking "$OUT" --new-cmd-obs 2>&1 | grep -v onnxruntime
