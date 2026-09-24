@echo off
chcp 65001 >nul
rem Microduck simulator, native Windows (MuJoCo + BAM XL330 model + official ONNX policies)
rem   duck.bat           walk + sit (Y) + ground pick (G) + kicks (K/L) + roulade (R)
rem   duck.bat roller    roller skates
rem   duck.bat velstand  official default velstand policy (needs --no-bam to walk)
rem Type keys in THIS window, not the 3D window.
set S=%~dp0sim
set PY=%S%\.venv\Scripts\python.exe
set P=%S%\policies
set EXTRA=--sitstand "%P%\alpha_sitstand.onnx" --ground-pick "%P%\alpha_ground_pick.onnx" --kick-left "%P%\ball_kick_left.onnx" --kick-right "%P%\ball_kick_right.onnx" --roulade "%P%\roulade.onnx" --new-cmd-obs
if /i "%~1"=="roller" (
  shift
  "%PY%" "%S%\infer_win.py" --roller --walking "%P%\roller.onnx" --action-scale 0.8 --new-cmd-obs %2 %3 %4 %5 %6
) else if /i "%~1"=="velstand" (
  "%PY%" "%S%\infer_win.py" --walking "%P%\velstand.onnx" --no-bam %EXTRA% %2 %3 %4 %5 %6
) else (
  "%PY%" "%S%\infer_win.py" --walking "%P%\alpha_walking.onnx" --standing "%P%\alpha_stand.onnx" %EXTRA% %*
)
