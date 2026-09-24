@echo off
chcp 65001 >nul
rem Export a training checkpoint (in WSL, needs PyTorch) and drive it in the native Windows simulator.
rem   try-my-duck.bat        latest checkpoint
rem   try-my-duck.bat 4500   checkpoint at iteration 4500
rem Type keys in THIS window: Up = forward, A/E = turn, Space = stop, P = push, Q = quit.
set S=%~dp0sim
set WP=
for /f "usebackq delims=" %%p in (`wsl -d Ubuntu -- wslpath -a "%S%\policies"`) do set WP=%%p
set ONNX=
for /f "usebackq delims=" %%f in (`wsl -d Ubuntu -- bash -lc "EXPORT_ONLY='%WP%' ~/duck/try.sh %1 | tail -1"`) do set ONNX=%%f
if not exist "%S%\policies\%ONNX%" (
  echo Export failed or checkpoint not found: %1
  pause
  exit /b 1
)
echo Policy: %ONNX%
"%S%\.venv\Scripts\python.exe" "%S%\infer_win.py" --walking "%S%\policies\%ONNX%" --new-cmd-obs
