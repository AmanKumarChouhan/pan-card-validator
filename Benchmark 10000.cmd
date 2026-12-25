@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "INPUT="
if exist ".bench\BATCH_10000\manifest.json" set "INPUT=--existing .bench\BATCH_10000"
echo PAN validator - 10,000 synthetic records with simulated inference
"%PY%" -m pan_validator.benchmark --count 10000 --workers 6 --repeat 3 %INPUT%
set "STATUS=%errorlevel%"
if not "%STATUS%"=="0" echo Benchmark failed. Check the messages above and README.md.
if /i not "%~1"=="--no-pause" pause
exit /b %STATUS%
