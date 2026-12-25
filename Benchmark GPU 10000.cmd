@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo YuNet and Intel retail benchmark - real CUDA inference on synthetic inputs only
echo One cold and three warm batches. Wait for model initialization.
set "FIXTURE=.bench\BATCH_FACE_10000"
if /i "%~1"=="--original" set "FIXTURE=.bench\BATCH_10000"
".venv-gpu\Scripts\python.exe" -u -m pan_validator.gpu_benchmark --mode normal --batch "%FIXTURE%" --repeat 4
set "STATUS=%errorlevel%"
if not "%STATUS%"=="0" echo GPU benchmark failed. Check the project GPU environment and bundled weights.
if /i not "%~1"=="--no-pause" if /i not "%~2"=="--no-pause" pause
exit /b %STATUS%
