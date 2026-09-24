# Windows-side setup for the native simulator (no PyTorch, ~200 MB).
#   powershell -ExecutionPolicy Bypass -File sim\setup_windows.ps1
#
# Creates sim\.venv on a *standalone* CPython 3.12 managed by uv. Do not base it on
# Anaconda: Anaconda ships an old VC++ runtime (14.29) next to python.exe, and
# mujoco.dll then fails to load with WinError 1114.
$S = $PSScriptRoot
$Commit = 'cb70b792312d559a4da09064d92009079671815f'   # pollen-robotics/microduck_rl, same as wsl/setup_wsl.sh

# 1. uv: use one on PATH, else bootstrap it into sim\.tools from any Python
$UV = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $UV) {
  $py = (Get-Command py -ErrorAction SilentlyContinue).Source
  if (-not $py) { $py = (Get-Command python -ErrorAction SilentlyContinue).Source }
  if (-not $py) { Write-Host 'Need uv or any Python to bootstrap it: https://docs.astral.sh/uv/'; exit 1 }
  if (-not (Test-Path "$S\.tools")) { & $py -m venv "$S\.tools" }
  & "$S\.tools\Scripts\python.exe" -m pip install --quiet uv
  $UV = "$S\.tools\Scripts\uv.exe"
}

# 2. standalone Python 3.12 + the few packages the simulator needs
$env:UV_PYTHON_INSTALL_DIR = "$S\.python"
if (-not (Test-Path "$S\.venv\Scripts\python.exe")) {
  cmd /c "`"$UV`" venv --python 3.12 --python-preference only-managed `"$S\.venv`" 2>&1"
}
cmd /c "`"$UV`" pip install --python `"$S\.venv\Scripts\python.exe`" mujoco==3.10.0 onnxruntime==1.24.4 better-actuator-models==1.0.1 glfw numpy 2>&1" | Select-Object -Last 3

# 3. microduck_rl (robot model + official infer_policy.py) at the pinned commit
if (-not (Test-Path "$S\microduck_rl\.git")) {
  git init -q "$S\microduck_rl"
  git -C "$S\microduck_rl" remote add origin https://github.com/pollen-robotics/microduck_rl
}
cmd /c "git -C `"$S\microduck_rl`" fetch -q --depth 1 origin $Commit 2>&1"
cmd /c "git -C `"$S\microduck_rl`" checkout -q FETCH_HEAD 2>&1"

# 4. Pollen's official policies (Apache-2.0) from Hugging Face
New-Item -ItemType Directory -Force "$S\policies" | Out-Null
$files = 'manifest.json','velstand.onnx','alpha_walking.onnx','alpha_stand.onnx','alpha_sitstand.onnx','alpha_ground_pick.onnx',
         'roulade.onnx','ball_kick_left.onnx','ball_kick_right.onnx','roller.onnx','roller_crouch.onnx'
foreach ($f in $files) {
  if (-not (Test-Path "$S\policies\$f")) {
    Invoke-WebRequest -UseBasicParsing "https://huggingface.co/pollen-robotics/microduck-policies/resolve/main/$f" -OutFile "$S\policies\$f"
  }
}

& "$S\.venv\Scripts\python.exe" -c "import mujoco, onnxruntime, bam.model, bam.mujoco; print('OK: mujoco', mujoco.__version__)"
Write-Host 'Done. Double-click duck.bat to start the simulator.'
