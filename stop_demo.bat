@echo off
REM SafeSite AI - 더블클릭 종료
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_demo.ps1"
pause
