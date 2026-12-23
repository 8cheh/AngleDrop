# AngleDrop 1.3.1 · 接触角测量工作台

1.3.1 修复部分仪器原始 AVI 在首帧预览时崩溃的问题。批量复核入口为 `validation/run_folder.py`，调用与工作台一致的上传、测量和预览接口，不读仪器角度。

本地实验分支以 8cheh/AngleDrop 的 4090f48 为起点。双击 `启动工作台.cmd` 进入新界面。便携包带有 Windows x64 运行时，源码方式需要已安装 OpenCV、NumPy、SciPy 和 Flask 的 Python 环境。详见[新版使用说明](新版使用说明.md)。

新入口支持亮暗液滴自动识别、反光基板上沿定位、逐帧视频、自动或手动基线、灵敏度复测和原始数据导出。点“经典工具”可进入原版多算法界面。0.1° 是研发目标，尚未经过实物精度验收。

## 科学核心与仿真集成（本地分支 `feat/drop3d-core-algorithms`）

在保留 1.3.1 Studio / 经典工作台与原版数值链路的前提下，本分支集成了来自本地 `Drop-3D` 的纯 `numpy + scipy` 科学核心（零 PyTorch/CUDA 运行时依赖）：

- **`drop3d/` 核心包**：Young–Laplace 悬滴表面张力拟合、5 门有效性 QC（Wo / P_s / Bo / runs test / 几何条件；未通过时硬拒测，不发布 γ 与不确定度）、GUM 与 Monte Carlo 不确定度预算、OWRK / Wu / Fowkes / van Oss–Good / Zisman 表面自由能对比及模型间离散范围、保形预测区间、振荡流变相位滞后拟合、动力学采集风险提示与座滴几何 QC。
- **`/science` 页面与 `/api/science/*` 接口**：由 Studio 顶栏“张力与表面能 ↗”入口访问，完全离线，复用 `studio.css`，覆盖悬滴张力、表面自由能、不确定度与动力学风险检查（另含 conformal / oscillation / contact-qc / sliding API）。
- **经典工具内置扩展（`extensions/drop3d_models.py`）**：注册 `drop3d_circle`（圆弧拟合，含 `r_apex` 平移）、`drop3d_ellipse`（真几何距离椭圆拟合与 0–180° 显式梯度切线）及 `drop3d_qc_json` 导出。
- **轻量超分权重（`DesktopApp/models/`）**：随附 `FSRCNN_x3.pb`、`FSRCNN_x4.pb`、`FSRCNN-small_x4.pb`（合计约 93 KB）；`Pre-process/preprocess.py` 会自动查找 `Pre-process/models/` 与 `DesktopApp/models/`，缺权重时保留 IBP 回退。
- **物理光学仿真器与压测基准**：`drop3d/simulator.py`（支持球冠 / 座滴 Young–Laplace、4× 超采样、反光镜像与双边缘基板、亮暗极性、内部焦散、针头遮挡、OOD 负例与互斥种子数据集导出）及 `validation/sim_benchmark.py`。

> **诚实说明**：合成图像与仿真基准仅用于验证算法链路、边界条件与拒测逻辑，不代表实拍精度。所有物理精度声明须经独立标准样品与实拍数据验收；当前不包含任何未经实拍验证的探索性 ML/DL 权重。

### Stage 2：DropLocator-FPN-1M（Intel Arc B580 训练栈与零样本审计，实验性）

本分支同时沉淀了一套可复用的本地 **Intel Arc B580** 训练/导出工具链、纯 `numpy + OpenCV DNN` 推理桥接与严格 Zero-Shot 验收脚本（**零 PyTorch 运行时依赖**）：

- **代码资产**：`ml/`（`model.py`、`b580_smoke.py`、`verify_onnx_gate.py`、`dataset.py`、`train.py`）、`drop3d/locator.py`（7×7 局部 soft-argmax 解码、硬拓扑校验、原图基线精化与独立纯物理 `precision.measure()` 回退）、`tests/drop3d/test_locator.py`、`validation/eval_synth_stage2.py`、`validation/eval_zero_shot.py`。
- **本地 B580 实测**：在独立 `_dev/train_venv`（`torch==2.10.0+xpu`）中，200-step 冒烟测速达 `666.9 img/s`（FP32，151.8 MB 显存）/ `1,281.2 img/s`（BF16，177.8 MB 显存）；30,000 张纯物理仿真样本 20-epoch 训练总耗时 `26m 54s`（未动用 Colab 配额）。
- **ONNX 部署闸门（PASS）**：冻结模型（`sha256: 500b9ba5b949b3cc75a3d45b9d0cb411ca04257a782de511e011703698f59adf`）共 `1,010,676` 参数、`4,047,258 bytes`、6 个白名单算子（`Add`/`AveragePool`/`Constant`/`Conv`/`Relu`/`Resize`）；在产品环境 `_dev/venv`（OpenCV 5.1.0，零 PyTorch/onnx）100 样本最大绝对差 `2.61e-5`（阈值 `< 1e-4`）；CPU 延迟 `threads=1` 时 `fwd p95 = 5.16 ms` / `e2e p95 = 7.37 ms`，`threads=24` 时 `fwd p95 = 1.38 ms` / `e2e p95 = 3.96 ms`。
- **评估结果（严格区分合成与真实阈值）**：
  - 合成压力测试（`test_synth`, `n=400`, `stress=True`, `val` 校准阈值 `valid_thresh=0.50`）：接触点中位误差 `0.362 px`，OOD 误接受率从纯物理 `13.08%` 降至 `0.93%`，有效帧覆盖率从 `38.6%` 提升至 `77.1%`（`+38.6 pp`）。
  - 真实集严格 Zero-Shot（`oneattension-raw-01`, `valid_thresh=0.90`, 训练全程零实拍图）：全部 150 组 / 663 帧净增可测 `+2` 帧（`406 → 408`，`onnx_used=144`、`fallback=264`、`refused=255`）；89 有标签组 `66 → 67` 组 / `283 → 285` 帧（总体组 MAE `11.58° → 11.42°` 系样本集变化所致，**双方配对 283 帧组 MAE 为 `11.58° → 11.76°`**，不构成精度提升）；Tier-A 28 组 `22/28 → 23/28`（`62 → 63/92`）；历史 5 组测试集 `4/5`（`13/18`）组 MAE `0.9427°`（旧探索性 CNN 为 `+33.684°`，配对 13 帧 `geom_cap` 为 `0.9831°`）。
- **准入结论（默认测量路径：No-Go）**：因真实数据上尚未证明净覆盖与配对精度收益，`drop_locator_fpn1m.onnx` **未放入 `DesktopApp/models/`，Studio / Classic 默认路径保持纯物理算法不变**。
- **Stage 2.1 优先级**：① 在 `_refine_baseline_original()` 中结合梯度极性、跨列连续性与双侧残差选边（缓解基线冲突回退）；② 分阶段统计基线/轮廓/拟合拒绝，并用上采样掩膜边界约束原图侧缘搜索；③ 仅基于 `validation-19` 诊断成像域差并迭代仿真分布（明确披露验证集参与调优、保持 `test-14` 隔离，禁止直接下调阈值）。

### Stage 2.1：双假设基线 / 倒影尖点与旋正掩膜侧缘算子（冻结盲测记录）

- **升级内容**：
  - `drop3d/simulator.py`、`ml/dataset.py`：分离渲染层光学地平线（`horizon_offset_px` + `sub_blur_sigma`）与物理接触面真值标签，加入 `meniscus_flare`、`stage_dust`、大倾角（`±0.22`）及 `border_touch_drop`、`pendant_plus_sessile` 两类新 OOD。
  - `drop3d/locator.py`：双假设基线选择（光学地平线 `O` 与倒影尖点 `C=N+dy` 独立评估）、基板法向旋正坐标掩膜引导侧缘跟踪（支持 `>140°` 超疏水与大倾角，针头区域截断不插值）、五门 QC 及 `hybrid` / `rescue` 双模式。
  - `validation/eval_zero_shot.py`：显式区分披露为开发集的 `dev_validation_19`、未见 `holdout_train_117`、严格盲测 `blind_test_14` 与其子集 `blind_test_hist_5`（不重复计数）。
- **训练与 ONNX 闸门**：本地 Intel Arc B580（`xpu:0`, `bf16`, 20 epochs, `27m 58s`，零 Colab 配额）完成重训；冻结权重 `sha256: 5803ab9d7449bfe23bc3234bf82c86a6698e850bd60af4a57750408d71df79b3`（`locator_py_sha256: 5439915a…`，`eval_py_sha256: a1bfda3d…`），`4,047,258 bytes`，6 个白名单算子，100 样本最大绝对差 `2.93e-5`，CPU 延迟 `threads=24` 时 `fwd p95 = 1.39 ms` / `e2e p95 = 4.09 ms`。
- **合成压力集 `test_synth`**（`n=400`, `stress=True`, **`val` 校准阈值 `valid_thresh=0.93`**，与下方真实运行阈值 `0.90` 独立）：接触点中位误差 `0.974 px`，神经 OOD 误接受率 `0.93%`（纯物理 `6.54%`），有效帧覆盖率 `19.45% → 24.23%`，MAE `14.50° → 11.51°`（`-2.99°`）。
- **真实集 `oneattension-raw-01` 冻结评估**（**运行阈值 `valid_thresh=0.90`**；披露 `validation-19` 参与 Stage 2.1 光学域差诊断，`train-117` / `test-14` / `test-hist-5` 保持盲测）：
  - **全集 150 组 / 663 帧**：`pure = hybrid = rescue = 406/663`（**新增救回 `0` 帧 / `0` 组**，`onnx_used = 47/663 = 7.1%`；阶段拒绝：`S1_VALIDATE=443`、`S2_BASELINE=156`、`S4_FIT_QC=17`）；89 有标签组配对 283 帧 / 66 组：`pure 11.58° → hybrid 11.41°`（`-0.17°`）。
  - **`dev_validation_19`**（开发集，配对 34 帧 / 7 组）：`pure 2.23° → hybrid 2.27°`（`+0.04°`）。
  - **`holdout_train_117`**（未见，配对 223 帧 / 52 组）：`pure 12.80° → hybrid 12.87°`（`+0.07°`）。
  - **`tier_a_28_groups`**（配对 62 帧 / 22 组）：`pure 5.28° → Stage 2.0 hybrid 5.54°（+0.26° 退化）→ Stage 2.1 hybrid 4.70°（相对纯物理 -0.57° 改善）`。
  - **`blind_test_14`**（盲测，配对 26 帧 / 7 组）：`pure 11.95° → hybrid 9.75°`（`-2.20°`，但仅 7 有效组，不足以单独证明稳定泛化；注：`geom_cap` 为 31 帧 / 8 组的 `10.11°`，与 `hybrid` 的 26 帧 / 7 组口径不同，不作配对胜负声明）。
  - **`blind_test_hist_5`**（盲测，配对 13 帧 / 4 组）：`pure 0.6616° → hybrid 0.9855°`（`+0.32°` 退化；`rescue` 保持 `0.6616°`；旧 CNN 为 `+33.684°`）。
- **准入结论（默认生产路径：No-Go）**：因真实数据净救回覆盖仍为 `0` 帧且 `blind_test_hist_5` 有回退，`drop_locator_fpn1m_v21.onnx` **仍不放入 `DesktopApp/models/`，Studio / Classic 默认路径保持纯物理算法不变**。
- **Stage 2.2 单一优先假设**：将**光学地平线**与**物理接触面**拆分为两个独立监督的基线预测通道（消除单通道在 `offset=0` 与 `offset>0` 之间的先验均值过冲），晋级考核以真实数据净增救回与历史集不退化为核心，不追求提高 ONNX 使用率。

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
