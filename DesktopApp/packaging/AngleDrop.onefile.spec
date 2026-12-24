# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置 · 单文件 exe（onefile）。

产物直接放到发布目录：<Step to step>/AngleDrop/AngleDrop.exe

用法（在 DesktopApp/packaging 目录下，或用 packaging/build.bat）：

    ..\\..\\_dev\\venv\\Scripts\\python.exe -m PyInstaller --clean --noconfirm ^
        --distpath ..\\..\\AngleDrop --workpath ..\\..\\_dev\\work_1f AngleDrop.onefile.spec

与 AngleDrop.spec（onedir）的区别
---------------------------------
* onefile：启动时把资源解压到临时目录，所以首次启动会慢几秒
  （已内置启动画面，不会「点了没反应」），但对外只有一个文件，拷走即用。
* 不含 UPX 压缩壳（避免杀软误报），体积就是真实大小。

构建环境建议用干净的虚拟环境（见 packaging/build.bat），只装
numpy / scipy / opencv-python-headless / Flask / pywebview / pyinstaller，
这样就不会把机器上其它无关的大包（torch、transformers…）带进来。
"""
import os

HERE = os.path.abspath(SPECPATH)                             # .../DesktopApp/packaging
APP = os.path.abspath(os.path.join(HERE, '..'))              # .../DesktopApp
ROOT = os.path.abspath(os.path.join(APP, '..'))              # .../Step to step
ASSETS = os.path.join(HERE, 'assets')

# ---- 让 PyInstaller 找到 Step to step 各步骤的模块（目录名带空格/连字符）----
STEP_DIRS = ['Pre-process', 'Sobel-lemma', 'baseline-lemma',
             'Y-L and other methods', 'UI and output']
pathex = [APP, ROOT] + [os.path.join(ROOT, d) for d in STEP_DIRS]

# ---- 随包资源 ----
datas = [
    (os.path.join(APP, 'webui'), 'webui'),
    (os.path.join(ASSETS, 'app.ico'), '.'),
    (os.path.join(ASSETS, 'app.png'), '.'),
]
_models = os.path.join(APP, 'models')
if os.path.isdir(_models):
    datas.append((_models, 'models'))

hiddenimports = [
    # 四个步骤 + 流水线 + 扩展宿主
    'preprocess', 'baseline_lemma', 'sobel_lemma', 'contact_angle', 'pipeline',
    'studio', 'precision', 'video_source',
    'plugin_host',
    # 科学计算（Y-L 数值积分 / 最小二乘 / 样条）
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
    # Web
    'flask', 'werkzeug', 'jinja2', 'click', 'itsdangerous', 'markupsafe',
    # 原生窗口（失败会自动回退浏览器）
    'webview', 'clr_loader', 'pythonnet',
]

# --------------------------------------------------------------------------- #
# 排除清单
# --------------------------------------------------------------------------- #
# 下面这些是**实测确认可以排除**的（用 tests/exclude_probe.py 在一个个
# 全新子进程里屏蔽后重跑 scipy 导入验证过）。
# 特别注意：scipy.fft / scipy.spatial / unittest **不能排除**，
# 否则 scipy.interpolate / integrate / optimize 会整体导入失败。
excludes = [
    # 用不到的科学计算子包（体积大头）
    'scipy.signal', 'scipy.io', 'scipy.cluster',
    'scipy.odr', 'scipy.misc', 'scipy.datasets', 'scipy.differentiate',
    'scipy.fftpack',
    # scipy._lib.array_api_compat 会「条件导入」下面这些数组库，
    # 不排除的话 PyInstaller 会把整棵树都收进来（torch 一个就 300MB+）
    'torch', 'torchvision', 'torchaudio', 'functorch', 'jax', 'jaxlib', 'cupy',
    'dask', 'distributed', 'sparse', 'numba', 'llvmlite', 'pandas', 'polars',
    'narwhals', 'pyarrow', 'sympy', 'networkx', 'sklearn', 'scikit-learn',
    'statsmodels', 'tensorflow', 'keras', 'transformers', 'wandb', 'langchain',
    'langchain_community', 'langchain_classic', 'langchain_core',
    'sentence_transformers', 'onnxruntime', 'tokenizers', 'safetensors',
    'huggingface_hub', 'pytorch_lightning', 'lightning', 'librosa', 'geopandas',
    'pyogrio', 'pyproj', 'pymupdf', 'fitz', 'boto3', 'botocore', 's3fs',
    # GUI / 交互 / 测试
    'matplotlib', 'IPython', 'jupyter', 'notebook', 'pytest', 'PyQt5', 'PyQt6',
    'PySide2', 'PySide6', 'wx', 'PIL', 'Pillow', 'lxml', 'yaml',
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

# ---- 剔除用不到的大体积二进制 ----
_DROP = ('opencv_videoio_ffmpeg',      # 视频编解码：本程序只处理静态图（约 30MB）
         'opencv_ffmpeg')
a.binaries = [b for b in a.binaries if not any(k in b[0] for k in _DROP)]
a.datas = [d for d in a.datas
           if not any(k in d[0] for k in _DROP) and not d[0].endswith('.pdb')]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# ---- 启动画面：解压/导入期间就能看到反馈（需要 tkinter）----
splash = Splash(
    os.path.join(ASSETS, 'splash.png'),
    binaries=a.binaries,
    datas=a.datas,
    text_pos=(30, 28),                 # 进度文本锚点：距左 30px / 距下 28px
    text_size=11,
    text_font='Microsoft YaHei UI',
    text_color='#8ba0b3',
    text_default='正在启动（单文件版首次启动需解压，约 3–6 秒）…',
    minify_script=True,
    always_on_top=True,
)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    splash,
    splash.binaries,
    [],
    name='AngleDrop',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                      # 不使用 UPX：体积换兼容性与低误报
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,                  # 无控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(ASSETS, 'app.ico'),
    version=os.path.join(HERE, 'version_info.txt'),
)
