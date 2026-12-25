@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv-gpu\Scripts\python.exe"
:menu
echo.
echo PAN Validator - YuNet and Intel retail - local pilot
echo 1  Show status
echo 2  Start GPU service
echo 3  Run three GPU batches
echo 4  Start CPU service
echo 5  Run three CPU batches
echo 6  Stop GPU service
echo 7  Stop CPU service
echo 8  Disable automatic startup
echo 9  Enable GPU startup at sign-in
echo C  Run local FairFace evaluation on CPU
echo G  Run local FairFace evaluation on GPU
echo 0  Exit without stopping services
choice /C 1234567890CG /N /M "Choose an action "
set "ACTION=%errorlevel%"
if "%ACTION%"=="10" exit /b 0
if "%ACTION%"=="11" "%PY%" -u -m pan_validator.service evaluate --device cpu
if "%ACTION%"=="12" "%PY%" -u -m pan_validator.service evaluate --device gpu
if "%ACTION%"=="1" (
  echo GPU
  "%PY%" -m pan_validator.service status --device gpu
  echo CPU
  "%PY%" -m pan_validator.service status --device cpu
)
if "%ACTION%"=="2" "%PY%" -m pan_validator.service start --device gpu
if "%ACTION%"=="3" "%PY%" -u -m pan_validator.service benchmark --device gpu
if "%ACTION%"=="4" "%PY%" -m pan_validator.service start --device cpu
if "%ACTION%"=="5" "%PY%" -u -m pan_validator.service benchmark --device cpu
if "%ACTION%"=="6" "%PY%" -m pan_validator.service stop --device gpu
if "%ACTION%"=="7" "%PY%" -m pan_validator.service stop --device cpu
if "%ACTION%"=="8" powershell.exe -NoProfile -File "%~dp0service-startup.ps1" -Disable
if "%ACTION%"=="9" powershell.exe -NoProfile -File "%~dp0service-startup.ps1"
goto menu
