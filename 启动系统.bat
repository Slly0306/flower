@echo off
chcp 65001 >nul
title CV-1 花卉图像分类系统
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo [初始化] 首次运行，正在准备 Python 虚拟环境，请稍候...
  set "BASEPY="
  for /d %%D in ("%LOCALAPPDATA%\Doubao\User Data\sandbox_runtime\bases\*") do (
    if exist "%%D\python\python.exe" set "BASEPY=%%D\python\python.exe"
  )
  if defined BASEPY (
    echo 使用 Doubao 内置 Python: %BASEPY%
    "%BASEPY%" -m venv .venv --system-site-packages
  ) else (
    echo 使用系统 Python 创建虚拟环境...
    python -m venv .venv --system-site-packages
  )
  if not exist "%PY%" (
    echo [错误] 虚拟环境创建失败，请确认已安装 Python 3.10+ 并加入 PATH。
    pause
    exit /b 1
  )
  echo 正在安装/校验依赖（flask、onnx 等）...
  "%PY%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
)

echo.
echo ============================================================
echo   CV-1 花卉图像分类系统启动中...
echo   浏览器将自动打开 http://127.0.0.1:5000
echo   关闭本黑色窗口即可停止服务
echo ============================================================
echo.

"%PY%" app.py

echo.
echo 服务已退出。
pause
