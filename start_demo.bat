@echo off
REM SafeSite AI - 더블클릭 시작
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_demo.ps1"
