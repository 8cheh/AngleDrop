# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置 · 文件夹版（onedir，启动更快）。

产物：<Step to step>/_dev/dist/AngleDrop/AngleDrop.exe
（只作为「启动更快」的可选版本，发布目录里只放单文件版）

用法（在 DesktopApp/packaging 目录下，或用 packaging/build.bat）：

    ..\\..\\_dev\\venv\\Scripts\\python.exe -m PyInstaller --clean --noconfirm ^
        --distpath ..\\..\\_dev\\dist --workpath ..\\..\\_dev\\work_nd AngleDrop.spec

与单文件版（AngleDrop.onefile.spec）的区别
------------------------------------------
* 启动快（1 秒出头，不需要每次解压），但对外是「一个文件夹」；
* 两者算法与界面完全一致，可任选。
"""
import os

HERE = os.path.abspath(SPECPATH)                             # .../DesktopApp/packaging
APP = os.path.abspath(os.path.join(HERE, '..'))              # .../DesktopApp
ROOT = os.path.abspath(os.path.join(APP, '..'))              # .../Step to step
ASSETS = os.path.join(HERE, 'assets')

STEP_DIRS = ['Pre-process', 'Sobel-lemma', 'baseline-lemma',
             'Y-L and other methods', 'UI and output']
pathex = [APP, ROOT] + [os.path.join(ROOT, d) for d in STEP_DIRS]

datas = [
    (os.path.join(APP, 'webui'), 'webui'),
    (os.path.join(ASSETS, 'app.ico'), '.'),
    (os.path.join(ASSETS, 'app.png'), '.'),
]
_models = os.path.join(APP, 'models')
if os.path.isdir(_models):
    datas.append((_models, 'models'))

hiddenimports = [
    'preprocess', 'baseline_lemma', 'sobel_lemma', 'contact_angle', 'pipeline',
    'studio', 'precision', 'video_source',
    'plugin_host',
    'scipy', 'scipy.optimize', 'scipy.integrate', 'scipy.interpolate',
    'scipy.special', 'scipy.linalg', 'scipy.sparse', 'scipy.sparse.linalg',
    'scipy.stats', 'scipy.ndimage', 'scipy.spatial',
    # ---- Drop-3D 科学内核（内置扩展 drop3d_models 调用）----
    'science',
    'drop3d',
    'drop3d.younglaplace',
    'drop3d.tensiometry',
    'drop3d.fitting',
    'drop3d.contact_angle',
    'drop3d.segmentation',
    'drop3d.surface_energy',
    'drop3d.uncertainty',
    'drop3d.validity',
    'drop3d.conformal',
    'drop3d.oscillation',
    'drop3d.dynamics',
    'drop3d.tracking',
    'drop3d.hazards',
    'drop3d.simulator',
    'drop3d.locator',
    'drop3d.tools',
    'drop3d.tools.shape_parameter_scan',
    'drop3d.workflows',
    'drop3d.workflows.contours',
    'drop3d.workflows.fixtures',
    'drop3d.workflows.inputs',
    'drop3d.workflows.manifest',
    'drop3d.workflows.qc',
    'drop3d.workflows.results',
    'drop3d.workflows.runners',
    'drop3d.workflows.stages',
    'flask', 'werkzeug', 'jinja2', 'click', 'itsdangerous', 'markupsafe',
    'webview', 'clr_loader', 'pythonnet',
]

# 详见 AngleDrop.onefile.spec 里的说明：
# scipy.fft / scipy.spatial / unittest 不能排除。
excludes = [
    'scipy.signal', 'scipy.io', 'scipy.cluster',
    'scipy.odr', 'scipy.misc', 'scipy.datasets', 'scipy.differentiate',
    'scipy.fftpack',
    'torch', 'torchvision', 'torchaudio', 'functorch', 'jax', 'jaxlib', 'cupy',
    'dask', 'distributed', 'sparse', 'numba', 'llvmlite', 'pandas', 'polars',
    'narwhals', 'pyarrow', 'sympy', 'networkx', 'sklearn', 'scikit-learn',
    'statsmodels', 'tensorflow', 'keras', 'transformers', 'wandb', 'langchain',
    'langchain_community', 'langchain_classic', 'langchain_core',
    'sentence_transformers', 'onnxruntime', 'tokenizers', 'safetensors',
    'huggingface_hub', 'pytorch_lightning', 'lightning', 'librosa', 'geopandas',
    'pyogrio', 'pyproj', 'pymupdf', 'fitz', 'boto3', 'botocore', 's3fs',
    'matplotlib', 'IPython', 'jupyter', 'notebook', 'pytest', 'PyQt5', 'PyQt6',
    'PySide2', 'PySide6', 'wx', 'tkinter', 'PIL', 'Pillow', 'lxml', 'yaml',
    'setuptools', 'pkg_resources', 'sqlite3', 'pydoc_data', 'lib2to3', 'sphinx',
    'docutils', 'nose', 'hypothesis',
]

block_cipher = None

a = Analysis(
    [os.path.join(APP, 'app.py')],
    pathex=pathex,
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

_DROP = ('opencv_videoio_ffmpeg', 'opencv_ffmpeg')
a.binaries = [b for b in a.binaries if not any(k in b[0] for k in _DROP)]
a.datas = [d for d in a.datas
           if not any(k in d[0] for k in _DROP) and not d[0].endswith('.pdb')]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='AngleDrop',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(ASSETS, 'app.ico'),
    version=os.path.join(HERE, 'version_info.txt'),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='AngleDrop',
)
