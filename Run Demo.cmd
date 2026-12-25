@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo PAN validator - synthetic demo only
if not exist "BATCH_20261225_001" (
  "%PY%" -m pan_validator.generate_mock_batch
  if errorlevel 1 exit /b 1
)
"%PY%" -m pan_validator.validator --demo --output output
set "STATUS=%errorlevel%"
if "%STATUS%"=="0" echo See "%CD%\output" for both CSV files.
if not "%STATUS%"=="0" echo Demo failed. Check the messages above and README.md.
if /i not "%~1"=="--no-pause" pause
exit /b %STATUS%
