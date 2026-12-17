# Windows-side setup for the native simulator (no PyTorch, ~200 MB).
#   powershell -ExecutionPolicy Bypass -File sim\setup_windows.ps1
#
# Creates sim\.venv on a *standalone* CPython 3.12 managed by uv. Do not base it on
# Anaconda: Anaconda ships an old VC++ runtime (14.29) next to python.exe, and
# mujoco.dll then fails to load with WinError 1114.
$ErrorActionPreference = 'Stop'
$S = $PSScriptRoot
$Commit = '5cb94acc14fdaeca0e0e2b20e076b18761db0aaf'   # production robot and inference runner
$BamCommit = '7aa9bb8c2d6d926fb60972e3de121893a3d7d6ec' # per-joint metal/plastic models, from uv.lock
$Production = Join-Path $S 'microduck_rl_production'
$Patch = Join-Path $S 'production.patch'

# 1. uv: use one on PATH, else bootstrap it into sim\.tools from any Python
$UV = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $UV) {
  $py = (Get-Command py -ErrorAction SilentlyContinue).Source
  if (-not $py) { $py = (Get-Command python -ErrorAction SilentlyContinue).Source }
  if (-not $py) { Write-Host 'Need uv or any Python to bootstrap it: https://docs.astral.sh/uv/'; exit 1 }
  if (-not (Test-Path "$S\.tools\Scripts\python.exe")) {
    & $py -m venv "$S\.tools"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  }
  & "$S\.tools\Scripts\python.exe" -m pip install --quiet uv
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  $UV = "$S\.tools\Scripts\uv.exe"
}

# 2. standalone Python 3.12 + the few packages the simulator needs
$env:UV_PYTHON_INSTALL_DIR = "$S\.python"
if (-not (Test-Path "$S\.venv\Scripts\python.exe")) {
  & $UV venv --python 3.12 --python-preference only-managed "$S\.venv"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $UV pip install --python "$S\.venv\Scripts\python.exe" mujoco==3.10.0 onnxruntime==1.24.4 `
  "better-actuator-models @ git+https://github.com/Rhoban/bam.git@$BamCommit" glfw numpy
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 3. microduck_rl (robot model + official infer_policy.py) at the pinned commit
if (-not (Test-Path "$Production\.git")) {
  git init -q $Production
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$headCommit = git -C $Production rev-parse --verify --quiet HEAD
if ($headCommit -ne $Commit) {
  git -C $Production fetch -q --depth 1 https://github.com/pollen-robotics/microduck_rl.git $Commit
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  git -C $Production checkout -q --detach FETCH_HEAD
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
git -C $Production apply --reverse --check $Patch 2>$null
if ($LASTEXITCODE -ne 0) {
  git -C $Production apply $Patch
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 4. Pollen's official policies (Apache-2.0) from Hugging Face
New-Item -ItemType Directory -Force "$S\policies" | Out-Null
$files = 'manifest.json','velstand.onnx','alpha_walking.onnx','alpha_stand.onnx','alpha_sitstand.onnx','alpha_ground_pick.onnx',
         'roulade.onnx','ball_kick_left.onnx','ball_kick_right.onnx','roller.onnx','roller_crouch.onnx'
foreach ($f in $files) {
  if (-not (Test-Path "$S\policies\$f")) {
    Invoke-WebRequest -UseBasicParsing "https://huggingface.co/pollen-robotics/microduck-policies/resolve/main/$f" -OutFile "$S\policies\$f"
  }
}

& "$S\.venv\Scripts\python.exe" -c "import mujoco, onnxruntime, bam.mujoco; from bam.model import load_model; load_model(motor_name='xl330m288t-MG', model='m6'); print('OK: mujoco', mujoco.__version__)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host 'Done. Double-click duck.bat to start the simulator.'
