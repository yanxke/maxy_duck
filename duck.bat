@echo off
chcp 65001 >nul
rem Microduck simulator, native Windows (production 15-servo model and ONNX policies)
rem   duck.bat           walk50-rough when installed, otherwise the bundled walk and skills
rem   duck.bat roller    roller skates
rem   duck.bat velstand  official default velstand policy with production BAM servos
rem   duck.bat running   HannesVonEssen running policy on the flat walking scene
rem   duck.bat fast-turn sustained in-place turns on the flat walking scene
rem   duck.bat max-turn  experimental high-speed spin on the flat walking scene
rem   duck.bat pivot-turn  high-speed spin with position feedback
rem   duck.bat unicycle / unicycle-beam / bicycle / tricycle   mounted riding demos
rem   duck.bat kayak     beak-paddled kayak
rem   duck.bat highwire  rooftop unicycle crossing
rem Type keys in THIS window, not the 3D window.
set S=%~dp0sim
set PY=%S%\.venv\Scripts\python.exe
set P=%S%\policies
set EXTRA=--sitstand "%P%\alpha_sitstand.onnx" --ground-pick "%P%\alpha_ground_pick.onnx" --kick-left "%P%\ball_kick_left.onnx" --kick-right "%P%\ball_kick_right.onnx" --roulade "%P%\roulade.onnx" --new-cmd-obs
for %%V in (unicycle unicycle-beam unicycle-bare bicycle tricycle) do if /i "%~1"=="%%V" goto ride
if /i "%~1"=="highwire" (
  "%PY%" "%S%\highwire.py" %*
) else if /i "%~1"=="kayak" (
  "%PY%" "%S%\kayak.py" %*
) else if /i "%~1"=="roller" (
  shift
  "%PY%" "%S%\infer_win.py" --roller --walking "%P%\roller.onnx" --action-scale 0.8 --new-cmd-obs %2 %3 %4 %5 %6
) else if /i "%~1"=="velstand" (
  "%PY%" "%S%\infer_win.py" --walking "%P%\velstand.onnx" %EXTRA% %2 %3 %4 %5 %6
) else if /i "%~1"=="fast-turn" (
  "%PY%" "%S%\infer_win.py" %*
) else if /i "%~1"=="max-turn" (
  "%PY%" "%S%\infer_win.py" %*
) else if /i "%~1"=="pivot-turn" (
  "%PY%" "%S%\infer_win.py" %*
) else if /i "%~1"=="running" (
  if not exist "%P%\hannes-running.onnx" (
    echo Save policy.onnx from https://huggingface.co/HannesVonEssen/microduck-running as sim\policies\hannes-running.onnx
    exit /b 1
  )
  "%PY%" "%S%\infer_win.py" --running-timing --scene src/mjlab_microduck/robot/microduck/scene_walk.xml --walking "%P%\hannes-running.onnx" --new-cmd-obs --lin-vel-x 2.2 %2 %3 %4 %5 %6
) else (
  "%PY%" "%S%\infer_win.py" --default-policies --max-forward-speed 1.0 %*
)
exit /b %errorlevel%

:ride
"%PY%" "%S%\ride.py" %*
exit /b %errorlevel%
