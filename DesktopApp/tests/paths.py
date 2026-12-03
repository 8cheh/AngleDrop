"""测试脚本共用的路径解析（放在 tests/ 目录下）。

目录约定：
    <Step to step>/
      ├─ AngleDrop/            发布目录（单文件 exe + extensions）
      ├─ DesktopApp/           源码工程（app.py / webui / extensions / packaging / tests）
      └─ _dev/                 构建中间产物（venv / work_* / dist）
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))          # .../DesktopApp/tests
APP = os.path.dirname(HERE)                                # .../DesktopApp
ROOT = os.path.dirname(APP)                                # .../Step to step

ANGLE = os.path.join(ROOT, 'AngleDrop')                    # 发布目录
DEV = os.path.join(ROOT, '_dev')                           # 构建中间目录

ONEFILE_EXE = os.environ.get('ANGLEDROP_EXE') or os.path.join(ANGLE, 'AngleDrop.exe')
ONEDIR_EXE = os.path.join(DEV, 'dist', 'AngleDrop', 'AngleDrop.exe')
VENV_PY = os.path.join(DEV, 'venv', 'Scripts', 'python.exe')
SAMPLE = os.path.join(HERE, 'sample_drop.png')
APP_PY = os.path.join(APP, 'app.py')
