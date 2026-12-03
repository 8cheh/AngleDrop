@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem  AngleDrop 一键打包
rem  目录约定（相对本文件所在的 DesktopApp\packaging\）：
rem     ..\..\AngleDrop       发布目录（只放单文件 exe + 扩展 + 说明）
rem     ..\..\_dev\venv       干净的构建虚拟环境
rem     ..\..\_dev\work_*     PyInstaller 中间产物
rem     ..\..\_dev\dist       文件夹版输出
rem ---------------------------------------------------------------------------

echo ============================================================
echo   AngleDrop 接触角测量工作台 - 一键打包
echo   发布： ..\..\AngleDrop\AngleDrop.exe            单文件（推荐）
echo   附带： ..\..\_dev\dist\AngleDrop\AngleDrop.exe  文件夹版（启动快）
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [错误] 未找到 python，请先安装 Python 3.9+ 并加入 PATH。
  pause & exit /b 1
)

set "DEV=..\..\_dev"
set "PUB=..\..\AngleDrop"
set "VPY=%DEV%\venv\Scripts\python.exe"

if not exist "%VPY%" (
  echo [1/5] 创建独立构建环境 %DEV%\venv ...
  python -m venv "%DEV%\venv" || (echo [错误] 创建虚拟环境失败 & pause & exit /b 1)
) else (
  echo [1/5] 复用已有构建环境 %DEV%\venv
)

echo [2/5] 安装最小依赖（numpy / scipy / opencv-python-headless / Flask / pywebview / pyinstaller）...
"%VPY%" -m pip install --disable-pip-version-check -q --upgrade pip
"%VPY%" -m pip install --disable-pip-version-check -q ^
  numpy scipy Flask pywebview pyinstaller opencv-python-headless Pillow
if errorlevel 1 (
  echo.
  echo [错误] 依赖安装失败（需要联网，默认走 PyPI）。
  echo        国内可用清华镜像：
  echo        "%VPY%" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ^
  echo            numpy scipy Flask pywebview pyinstaller opencv-python-headless Pillow
  pause & exit /b 1
)

echo [3/5] 生成图标与启动画面（缺失时）...
if not exist assets\app.ico    "%VPY%" make_icon.py
if not exist assets\app.png    "%VPY%" make_icon.py
if not exist assets\splash.png "%VPY%" make_splash.py

echo [4/5] 打包 ...
if not exist "%PUB%" mkdir "%PUB%"
if not exist "%DEV%\dist" mkdir "%DEV%\dist"
"%VPY%" -m PyInstaller --clean --noconfirm ^
  --distpath "%PUB%" --workpath "%DEV%\work_1f" AngleDrop.onefile.spec
if errorlevel 1 ( echo [错误] 单文件打包失败 & pause & exit /b 1 )
"%VPY%" -m PyInstaller --clean --noconfirm ^
  --distpath "%DEV%\dist" --workpath "%DEV%\work_nd" AngleDrop.spec
if errorlevel 1 ( echo [错误] 文件夹版打包失败 & pause & exit /b 1 )

echo [5/5] 附带软件扩展目录 ...
if not exist "%PUB%\extensions" mkdir "%PUB%\extensions"
xcopy /y /q ..\extensions\*.py "%PUB%\extensions\" >nul
xcopy /y /q ..\extensions\*.md "%PUB%\extensions\" >nul
if not exist "%DEV%\dist\AngleDrop\extensions" mkdir "%DEV%\dist\AngleDrop\extensions"
xcopy /y /q ..\extensions\*.py "%DEV%\dist\AngleDrop\extensions\" >nul
xcopy /y /q ..\extensions\*.md "%DEV%\dist\AngleDrop\extensions\" >nul

echo.
echo ============================================================
echo   打包完成！
echo     单文件： %cd%\%PUB%\AngleDrop.exe
echo     文件夹： %cd%\%DEV%\dist\AngleDrop\AngleDrop.exe
echo.
echo   发布时只需拷贝这两个即可：
echo     AngleDrop\AngleDrop.exe
echo     AngleDrop\extensions\        （可选：软件扩展）
echo ============================================================
echo.
explorer "%cd%\%PUB%"
pause
