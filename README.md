# AngleDrop 1.3.1 · 接触角测量工作台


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

## 七、实验研究进展（分支 `feat/drop3d-core-algorithms`，非默认生产路径）

> **默认生产部署：NO-GO。** `DesktopApp/models/` 未放入任何定位器 `.onnx` 权重，Studio/Classic 默认测量路径保持不变。

### Stage 2.3 Phase 1（`v22 + 7366604`）—— 研发分支 GO / 生产 NO-GO
- **基线组合**：冻结权重 `_dev/stage2_2_runs/drop_locator_fpn1m_v22.onnx`（SHA-256 `b67b8d2c63d8...`）+ 强化算子 `drop3d/locator.py`（Git LF SHA-256 `2e22e0a4547b...`），统一 `valid_thresh=0.90`、`rescue_policy="low_quality"`。
- **合成基准**（`seed_offset=0`，`_dev/stage2_3_runs/eval_stage2_3_phase1_final_frozen.json`）：
  - **B1 Regular (`n=1000`)**：`P0 85.4% → Rescue 97.3%`（与 P0 共测 `854/854` 最大偏差 `0.0°`；`neural_mae = 0.5336°`）。
  - **B2 Harsh Realistic (`n=1000`)**：`P0 60.9% (safe5=46.9%) → Rescue 86.6% (safe5=72.5%)`（新增救回 `257` 帧，`MAE=0.7834°`，`P95=1.88°`，`P99=3.21°`，`>10°: 0`）。
  - **B2 Extreme Stress (`n=1000`)**：`P0 18.7% (safe5=4.5%) → Rescue 28.4% (safe5=13.8%)`（新增救回 `97` 帧，`MAE=1.5317°`，`max=6.80°`，`>10°: 0`）。
  - **B3 OOD (`n=3000`)**：神经误接受 **`0 / 3000`**（最终 Rescue 误接受 `201 / 3000` 均继承自 P0）。
- **真实历史诊断回放**（`oneattension-raw-01`，**显式标注为 `historical_diagnostic_replay`，非独立盲测**）：`hist_5` MAE `0.6616°`（与 P0 偏差 `0.0°`），全量新增救回 `0` 帧，`bad_dev = 0/29`。

### Stage 2.3 Phase 2 / 2b（`v23` / `v23b`）—— 正式 NO-GO（已归档）
- 代码与单测已完整归档至本地实验分支 **`exp/stage2_3-phase2-2b`**（提交 `9e423d8`），未合入 `feat/drop3d-core-algorithms`（实测 `ch3` 光学列掩码在保留的 `v22` 基线上使 DEV19 PASS `7→6`、10k OOD 神经误接受 `4→5`，不单独移植）。
- 依据 GPT-6.3 Astra 预注册的 14 项 AND 硬门槛评测（冻结 `phase2_eval` 采样器，5 项图像指纹逐位一致），`v23b` 结果为 **`5 PASS / 9 FAIL`**，正式判定 **NO-GO** 并停损；`--real-split all` / `blind_test_14` **未执行、保持封存**。
  - **PASS（5/14）**：P0 不变性（`3405/3405, diff=0.0`）、B3 OOD 12k（`0/12000`）、Visible Pendant 1k（`1/1000, added_fa=0`）、DEV19 安全（`bad=0/29, 2e55241c=0/3, resc_gt10=0`）、ONNX 门禁（`4.05 MB, fwd p95=1.35 ms, e2e p95=6.06 ms`）。
  - **FAIL（9/14）**：B1 `s0 / 4-seed`（`95.8% / 95.9%, n_pass=785`）、Harsh `s0 / 4-seed`（`84.1% / 83.9%, s5=70.0% / 69.5%, p95=2.75°, gt10=1`：`neural_cusp` `seed=34135524 +11.753°`）、Extreme 4-seed `s5`（`10.98% < 11.0%`）、Mod-sim OOD 10k（`2/10000, pend=1/1250`）、DEV19 P0_OK（`S1=7, S2=30, PASS=6, MAE=3.812°`）、DEV19 `ret10`（`exempt=9/10, PASS=2/10`）、零偏移几何校准（`B1_r=+0.633 px, Harsh=+0.736 px`）。
- **本地 `_dev/` 冻结证据 SHA-256 清单**（`.gitignore` 忽略 `_dev/`，模型与 JSON 保留于本机）：
  - `v22.onnx`: `b67b8d2c63d8711351450aa2a298b40fa32a59b54b1043c9f3afcfe754cd200d`
  - `v23.onnx`: `ad3afc0399a389d1c13b7c8a0d4f898ef0a10288d447712efd884a48627fed36`
  - `v23b.onnx`: `1460961a6bf604697a0ad8bb207b546bede77277fc37c556d02483df31960c2f`
  - `eval_stage2_3_phase1_final_frozen.json`: `1089001e79d2e05ac487126526cf6f48354f0d3911bc8025ae2f973cb14e1a23`
  - `eval_stage2_3_phase2_v23_s0_val.json`: `66d5a4590e3c93094eb03bbc1747e7d036fd9fd7c403390603db01bdf6ca4343`
  - `eval_stage2_3_phase2_v23_maskonly_s0_val.json`: `8c30f0117449ac66078ae79fabe9309528febae67c3627a30b017d38888de06a`
  - `eval_stage2_3_phase2_supplement.json`: `2fc0e73c159ceffa5ade39509ea41013a8df9c6b9b6e5fd04e01269a17e45167`
  - `eval_stage2_3_phase2b_locked_4seed.json`: `9b51de737129eb7b5ee6bd6fb98adb534c64067c51f338ba4adfe87cf719773e`
  - `eval_stage2_3_phase2b_supplement.json`: `944783d75be50b89ceba202821135ebbddebed9befffa836e39f562f16517bc9`
- **Stage 3 后续方向**：停止纯合成重训，转向（1）按视频/设备/批次严格隔离的真实几何标注训练集（标注物理基线、光学基线、左右接触点及不可判定区；封存 `blind_test_14`）；（2）保留轻量 FPN 粗定位并增加原图分辨率局部几何精修；（3）针对 `neural_cusp` 高风险分支（Harsh 4-seed 中仅占 `23/994 = 2.31%`，却贡献 Top-10 误差中的 `7/10 = 70%`）建立独立可靠性校验与拒绝机制。

---

**最新版源码 = 本仓库** · 历史版本 = [AngleDrop_Old](https://github.com/8cheh/AngleDrop_Old) · 3D 重建实验 = [Drop-3D](https://github.com/8cheh/Drop-3D)
