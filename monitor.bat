@echo off
chcp 65001 >nul
rem Training monitor: http://localhost:8765
rem Keep this window open: it serves the page AND keeps WSL (and the training) alive.
start "" http://localhost:8765
wsl -d Ubuntu -- bash -lc "DUCK_TRY_BAT='%~dp0try-my-duck.bat' python3 -u ~/duck/monitor/server.py %*"
