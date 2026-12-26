@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m pan_validator.walkthrough
set "STATUS=%errorlevel%"
if /i not "%~1"=="--no-pause" pause
exit /b %STATUS%
