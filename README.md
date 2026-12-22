# AngleDrop 1.3.1 · 接触角测量工作台

1.3.1 修复部分仪器原始 AVI 在首帧预览时崩溃的问题。批量复核入口为 `validation/run_folder.py`，调用与工作台一致的上传、测量和预览接口，不读仪器角度。

本地实验分支以 8cheh/AngleDrop 的 4090f48 为起点。双击 `启动工作台.cmd` 进入新界面。便携包带有 Windows x64 运行时，源码方式需要已安装 OpenCV、NumPy、SciPy 和 Flask 的 Python 环境。详见[新版使用说明](新版使用说明.md)。

新入口支持亮暗液滴自动识别、反光基板上沿定位、逐帧视频、自动或手动基线、灵敏度复测和原始数据导出。点“经典工具”可进入原版多算法界面。0.1° 是研发目标，尚未经过实物精度验收。

---

## 以下为队友版 1.1.0 的历史说明

下文保留原作者的 exe 对照记录和开发背景。版本号及二进制一致性说明仅适用于原提交。

AngleDrop 从**一张液滴照片**自动算出接触角：定位液滴 → 识别固-液基线 → 提取轮廓 → 拟合模型 → 输出角度。
本仓库是 **[8cheh/AngleDrop](https://github.com/8cheh/AngleDrop)** 仓库里**最新发布的 `AngleDrop.exe`（v1.1.0）** 所对应的完整源码。

> 历史版本（v0 → v4.4、MATLAB 圆拟合、SAM 分割等早期路线）在 **[AngleDrop_Old](https://github.com/8cheh/AngleDrop_Old)**，与本仓库无关，不要混淆。

---

## 与 exe 的对应关系（重要）

仓库里的源码**逐模块校验**过与发布 exe 的字节码一致：

| 模块 | 说明 | 与 exe 一致性 |
|---|---|---|
| `DesktopApp/app.py` | 启动器（挑端口 → 起服务 → 开原生窗口） | ✅ 代码 + 常量一致 |
| `DesktopApp/server.py` | Flask 本地服务层 | ✅ 代码 + 常量一致 |
| `DesktopApp/plugin_host.py` | 软件扩展（插件）宿主 | ✅ 一致 |
| `Pre-process/preprocess.py` | 超分 + 液滴定位 | ✅ 一致 |
| `Sobel-lemma/sobel_lemma.py` | 接触线 / 接触点 | ✅ 一致 |
| `baseline-lemma/baseline_lemma.py` | 台面基线识别 | ✅ 一致 |
| `Y-L and other methods/contact_angle.py` | 9 种接触角拟合模型 | ✅ 一致 |
| `UI and output/pipeline.py` | 四步流水线串联 | ✅ 一致 |
| `DesktopApp/webui/*` | 单页界面（html/css/js） | ✅ 哈希一致 |
| `DesktopApp/packaging/assets/app.ico` `app.png` | 图标 | ✅ 哈希一致 |

校验方法：从 exe 的 PyInstaller CArchive / PYZ 中取出各模块的 code object，与源码 `compile()` 结果逐个比对 `co_code`、`co_consts`、`co_names`；`webui` 与图标比对 SHA-256。

> 唯一的差别是版本号：打包时的 exe 内是 `1.1.0`，源码也已同步为 `1.1.0`。

---

## 一、这是什么

```
上传图片 → ① 超分/预处理 → ② 基线·分界线识别 → ③ 接触线/接触点 → ④ 轮廓拟合 → 输出
             每个步骤的中间过程图都会在界面上展示，并可一键导出
```

- **桌面版**：原生窗口（pywebview + Edge WebView2），缺 WebView2 自动回退系统浏览器
- **完全离线**：只在 `127.0.0.1` 开本地页面，不联网、不写注册表、不采集数据
- **软件扩展**：`extensions/*.py` 可直接加基线/接触线/接触角/导出格式，**不用重新打包**
- **可复现**：`packaging/build.bat` 一键打包出单文件 exe

---

## 二、目录结构

```
AngleDrop/
├── README.md                    本文件
├── docs/algorithm_flow.md       算法流程图（Mermaid）
├── docs/accuracy_comparison.md  精度对照表（开源项目/文献/本机实测）
│
├── AngleDrop/                   ★ 发布目录（成品）
│   ├── AngleDrop.exe                单文件主程序（77.8 MB；体积超限不入 git，请从 Releases 下载）
│   ├── extensions/                  软件扩展（可选，删掉也能跑）
│   └── 使用说明.txt                 给最终用户看的说明
│
├── DesktopApp/                  源码工程
│   ├── app.py                   启动器
│   ├── server.py                Flask 服务层（上传 / 运行 / 导出 / 批量 / 扩展）
│   ├── plugin_host.py           软件扩展宿主
│   ├── webui/                   单页界面（无外部 CDN，完全离线）
│   ├── extensions/              扩展目录源码（示例 + 文档）
│   ├── models/                  可选：放 FSRCNN_x*.pb 启用神经网络超分
│   ├── packaging/               打包（spec / build.bat / 图标 / 版本信息）
│   ├── tests/                   自测脚本（不参与打包）
│   └── requirements.txt
│
├── Pre-process/                 ① 预处理：超分（可选）+ 液滴定位
├── Sobel-lemma/                 ② 接触线 / 左右接触点
├── baseline-lemma/              ③ 台面基线识别
├── Y-L and other methods/       ④ 接触角拟合（9 种模型）
└── UI and output/               ⑤ 四步流水线 + 完整 UI
```

每个步骤目录都自带 `README.md`、核心算法 `.py`、`app.py`（Flask 单步调试）和 `templates/index.html`。

---

## 三、快速开始

### 直接用成品（不装 Python）

下载 **[AngleDrop.exe](https://github.com/8cheh/AngleDrop/releases/download/v1.1.0/AngleDrop.exe)**（77.8 MB）后双击运行；或用 `build.bat` 自己打包（见下）。

Windows 64 位即可，无需 Python、无需联网、无需管理员权限。首次启动约 3–6 秒（带启动画面）。

### 从源码运行

```bash
pip install numpy opencv-python scipy Flask pywebview

cd DesktopApp && python app.py          # 自动开窗口（http://127.0.0.1:<随机端口>）
```

单独调试某一步：

```bash
cd "Pre-process"           && python app.py     # http://127.0.0.1:5000
cd "Sobel-lemma"           && python app.py     # http://127.0.0.1:5001
cd "baseline-lemma"        && python app.py     # http://127.0.0.1:5002
cd "Y-L and other methods" && python app.py     # http://127.0.0.1:5003
cd "UI and output"         && python app.py     # http://127.0.0.1:5004
```

### 自己打包成 exe

```bash
cd DesktopApp\packaging && build.bat
```

它会自动创建独立虚拟环境（`_dev/venv`）、装最小依赖、生成图标/启动画面、打出单文件版（`AngleDrop/AngleDrop.exe`）和文件夹版（`_dev/dist/AngleDrop/`）。

---

## 四、算法一览

| 步骤 | 方法 |
|---|---|
| ① 预处理 | IBP 迭代反投影超分（内置）/ FSRCNN 神经网络超分（可选）、联合搜索基线 + 液滴定位 |
| ② 接触线 | 6 种边缘算法 × 3 种阈值（Sobel / Canny / Laplacian / Scharr …），轮廓带 → 接触点 → 轮廓弧 |
| ③ 基线 | 6 种：梯度行剖面 / Hough / Otsu / 稳健拟合 / RANSAC / PCA |
| ④ 接触角 | 9 种：Young–Laplace（含毛细修正）/ 圆 / 椭圆 / 二次多项式 / 三次多项式 / 样条 / 直线 / 自适应 |

接触角符号约定：接触点处切线向上为 `(t_r, t_z)`，则 `θ_left = atan2(t_z, t_r)`，`θ_right = atan2(t_z, -t_r)`，全程不取绝对值，疏水液滴（θ > 90°）也能正确表示。

---

## 五、软件扩展（不改主程序加算法）

程序启动时扫描：`<程序目录>/extensions/`、`%LOCALAPPDATA%\AngleDrop\extensions\`、环境变量 `ANGLEDROP_EXTENSIONS`。

| 类型 | 注册 |
|---|---|
| 基线算法 | `api.register_baseline(key, 名称, f)` |
| 接触线算法 | `api.register_edge(key, 名称, f)` |
| 接触角模型 | `api.register_angle(key, 名称, f)` |
| 导出格式 | `api.register_export(key, 按钮名, f)` |

自带示例 `extensions/demo_extensions.py`：Theil–Sen 稳健基线、对角梯度接触线、四次多项式切线、Markdown 报告导出。写法见 `extensions/README.md`。

---

## 六、说明

- 本仓库为**教学/科研用途**的重新实现，未复制 OpenDrop / cadrop 等项目的源文件。
- 精度受上游制约：掩码在台面上会被平切（底部约 3 px 缺失），个别图 Hough 会失败并自动回退，椭圆/样条在小窗口下易过拟合——这些差异正是「方法对比」要暴露的内容。
- 个别杀毒软件对「Python 打包成的 exe」有启发式误报；源码随仓库提供，可自行核对/编译。

---

**最新版源码 = 本仓库** · 历史版本 = [AngleDrop_Old](https://github.com/8cheh/AngleDrop_Old) · 3D 重建实验 = [Drop-3D](https://github.com/8cheh/Drop-3D)
