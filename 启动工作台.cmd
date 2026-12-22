@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "PYTHONUTF8=1"
set "APP_PY=python"
if exist "D:\miniconda3\python.exe" set "APP_PY=D:\miniconda3\python.exe"
if exist "_dev\venv\Scripts\python.exe" set "APP_PY=_dev\venv\Scripts\python.exe"
if exist "_runtime\python\python.exe" set "APP_PY=_runtime\python\python.exe"
echo AngleDrop 1.3.1 - Keep this window open while using the workbench.
"%APP_PY%" -B -X utf8 "DesktopApp\app.py" --browser %*
if errorlevel 1 pause
endlocal
