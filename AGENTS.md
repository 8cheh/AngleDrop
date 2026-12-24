# AngleDrop 项目总览、开发与审查指南（AGENTS.md）

> **线上唯一基准**：仓库 [`8cheh/AngleDrop`](https://github.com/8cheh/AngleDrop.git)
> - **研发主干（本文件基准）**：`origin/feat/drop3d-core-algorithms @ e759d42`（领先 `main` 6 个提交）
> - **稳定发布基线（严禁直推）**：`origin/main @ 9309b4d`（v1.3.1-rc.1；另见 `origin/release/1.3.1 @ 657c2d3`）
> - **本地 NO-GO 归档（未推送远端）**：`exp/stage2_3-phase2-2b @ 9e423d8`
> - **勿混淆独立仓库**：`AngleDrop_Old`（早期历史路线）、上游 `Drop-3D`（3D 重建实验）。

## 30 秒按角色速查

| 角色 | 先看哪里 | 核心原则 |
|---|---|---|
| **AI Agent / 开发者** | 第二、三、四、七节 | 运行时环境零 PyTorch/ONNX Runtime；先改代码并跑 `pytest tests/drop3d` + `test_science_integration.py`；严禁直推 `main` 或改动 `_dev/` 以外的兄弟目录 |
| **论文与文档写作者** | 第一、五节 + `README.md` 第七节 | 严格区分**合成真值** vs **实拍数据**、**历史诊断回放** vs **封存盲测**、**组 MAE** vs **新增帧 MAE**；默认生产路径仍为纯物理算法，`0.1°` 仅为研发目标 |
| **审计与代码审查者** | 第三、五、六节（含核对清单） | 核验 `DesktopApp/models/` 不含未获批 `.onnx`、`P0` 不变性 `diff=0.0`、`blind_test_14` 封存、预注册 AND 门槛与 SHA-256 哈希出处 |

---

## 一、项目定位与线上演进基线

AngleDrop 是一款**完全离线**（仅监听 `127.0.0.1`）的接触角与界面科学桌面工作台，支持**单图/固定机位视频接触角测量**（Studio 主界面 `/`、Classic 四步对比界面 `/classic`）以及**悬滴表面张力 / 表面自由能 / 不确定度 / 动力学风险检查**（`/science`）。

科学核心包 `drop3d/` 遵循两条设计承诺：
1. **每个测量值必须附带诚实的不确定度**（无误差棒不等于完整测量）。
2. **拒测（Refusal）是一等合法结果**——超出模型假设域时必须明示原因并硬拒测，严禁输出看似合理的兜底数字。

### `origin/main..origin/feat/drop3d-core-algorithms` 线上 6 次提交

| 提交 | 阶段与内容摘要 | 关键变更 / 状态 |
|---|---|---|
| `7e66d62` | 集成 Drop-3D 纯 `numpy+scipy` 科学核心 | 新增 `drop3d/`、`/science` 与 `/api/science/*`、`extensions/drop3d_models.py`、`DesktopApp/models/FSRCNN*.pb`（~93 KB）、`drop3d/simulator.py` |
| `3599652` | Stage 2.0 `DropLocator-FPN-1M`（Intel Arc B580） | 新增 `ml/` 训练栈、`drop3d/locator.py` OpenCV DNN CPU 桥接、`eval_synth_stage2.py`、`eval_zero_shot.py`；**ONNX 未入默认路径（No-Go）** |
| `37ab6dc` | Stage 2.1 双假设基线/倒影尖点与旋正掩膜侧缘 | `simulator.py` 分离光学地平线与物理接触面；`locator.py` 支持 `hybrid`/`rescue` 与五门 QC；**ONNX 未入默认路径（No-Go）** |
| `b3981a3` | Stage 2.2 双基线独立通道与救回算子重构 | `FPN-1M` 升级为 4 通道输出（ch2 物理/ch3 光学）+ 5 维双池化质量头（`1,012,425` 参数）；新增 `enhanced_physics_p1.py`、`dev_ablation_val19.py`、`audit_sim_labels.py` |
| `7366604` | Stage 2.3 Phase 1 低质量图救回与安全加固 | 强化 `drop3d/locator.py`（修复 Astra 全部 5 项 P1/P2 审计项，Git LF SHA-256 `2e22e0a4547b...`）、`tests/drop3d/test_locator.py`、`validation/eval_stage2_3_lowq.py` |
| `e759d42` | Stage 2.3 诚实结项（`README.md` 第七节） | 冻结 Phase 1 研发基线并如实记录 Phase 2 / 2b **NO-GO**（代码归档于本地分支 `exp/stage2_3-phase2-2b @ 9e423d8`，未合入） |

---

## 二、仓库目录与系统架构总览

| 分层 | 目录 / 文件 | 职责与依赖边界 |
|---|---|---|
| **经典四步流水线** | `Pre-process/`、`Sobel-lemma/`、`baseline-lemma/`、`Y-L and other methods/`、`UI and output/pipeline.py` | 原版单步调试 + 四步串联；`Y-L and other methods/contact_angle.py` 含 9 种拟合模型；**`Y-L and other methods/precision.py` 为生产主路径 `P0`** |
| **桌面应用层** | `DesktopApp/`：`app.py`、`server.py`、`studio.py`、`science.py`、`plugin_host.py`、`video_source.py` | 启动器（pywebview / Edge WebView2 或 `--browser` 回退）、Flask 服务层、扩展宿主；`webui/` 完全离线零外部 CDN |
| **扩展与内置权重** | `DesktopApp/extensions/`、`DesktopApp/models/` | `drop3d_models.py`（`drop3d_circle`、`drop3d_ellipse`、`drop3d_qc_json`）与 `demo_extensions.py`；**`models/` 仅含 `FSRCNN_x3.pb`、`FSRCNN_x4.pb`、`FSRCNN-small_x4.pb`（~93 KB），不含任何定位器 `.onnx`** |
| **打包与启动** | `启动工作台.cmd`、`DesktopApp/packaging/build.bat`、`AngleDrop/` | 一键浏览器启动与 PyInstaller 单文件/文件夹打包脚本；成品 `AngleDrop/AngleDrop.exe` 不入 git |
| **Drop-3D 科学核心** | `drop3d/`（纯 `numpy + scipy + opencv`，零 PyTorch/ONNX Runtime） | 求解与几何：`younglaplace.py`、`fitting.py`、`contact_angle.py`、`segmentation.py`；张力/表面能/不确定度/拒测：`tensiometry.py`、`surface_energy.py`、`uncertainty.py`、`validity.py`、`conformal.py`；动态与追踪：`dynamics.py`、`oscillation.py`、`hazards.py`、`tracking.py`；工作流/工具：`workflows/`、`tools/`；仿真：`simulator.py`；实验性神经桥接：`locator.py` |
| **实验 ML 训练栈** | `ml/`：`model.py`、`dataset.py`、`train.py`、`verify_onnx_gate.py`、`b580_smoke.py` | 仅在独立训练环境 `_dev/train_venv` 运行，负责 B580 XPU 训练、ONNX opset-13 导出及跨环境数值/延迟闸门验证 |
| **评估与验证** | `eval_accuracy.py`、`eval_real.py`、`validation/`、`tests/drop3d/`、`DesktopApp/tests/` | `validation/` 含 `eval_stage2_3_lowq.py`、`eval_zero_shot.py`、`eval_synth_stage2.py`、`enhanced_physics_p1.py`、`dev_ablation_val19.py`、`audit_sim_labels.py`、`sim_benchmark.py`、`synthetic.py`、`test_automatic.py`、`run_folder.py`、`replay.py`、`compare.py`；`tests/drop3d/` 共 **400 个**单测；`DesktopApp/tests/test_science_integration.py` 共 **13 个**集成测试 |
| **文档** | `README.md`、`新版使用说明.md`、`docs/algorithm_flow.md`、`docs/accuracy_comparison.md`、`AGENTS.md` | 终端用户说明、Mermaid 算法流程图、文献/历史精度对照与本协作指南 |
| **本地忽略目录** | `_dev/`（`.gitignore` 忽略，**绝不入库**） | `_dev/venv`（产品运行时）、`_dev/train_venv`（B580 训练）、`_dev/stage2_*_runs/`（冻结 `.onnx`/`.pt` 与审计 JSON，哈希记录于 `README.md`） |

---

## 三、核心入口与不可违背的代码契约

### 1. HTTP 路由速查（全部仅绑定 `127.0.0.1`）

| 模块 | 页面 / 接口路由 |
|---|---|
| **页面** (`server.py` / `science.py`) | `GET /`（Studio 主工作台）、`GET /classic`（经典四步对比）、`GET /science`（张力与表面能）、`GET /webui/<path:fname>` |
| **Studio 视频/图像** (`studio.py`, 前缀 `/lab`) | `POST /lab/image`、`GET /lab/sample.png`、`POST /lab/video`、`GET\|DELETE /lab/video/<jid>`、`GET /lab/video/<jid>/frame/<int:index>` |
| **经典工作台与扩展** (`server.py`) | `GET /api/ping`、`GET /api/meta`、`GET /api/extensions`、`POST /api/extensions/open`、`POST /api/extensions/reload`、`POST /api/upload`、`GET /api/images`、`GET /api/thumb/<uid>`、`GET /api/full/<uid>`、`POST /api/remove`、`POST /api/clear`、`POST /api/run`、`POST /api/batch`、`GET /api/export/json`、`GET /api/export/csv`、`GET /api/export/png`、`GET /api/export/stages.zip`、`GET /api/export/ext/<key>` |
| **Drop-3D 科学接口** (`science.py`) | `GET /api/science/info`、`POST /api/science/pendant/sample`、`POST /api/science/pendant`、`POST /api/science/sfe`、`POST /api/science/contact-qc`、`POST /api/science/uncertainty`、`POST /api/science/conformal`、`POST /api/science/oscillation`、`POST /api/science/dynamics/hazards`、`POST /api/science/dynamics/sliding` |

### 2. 核心算法与接口契约

- **生产主路径 `P0`（`Y-L and other methods/precision.py`）**：核心入口为 `measure(frame, plane=None)`、`lock_plane(images)`、`stabilize(angles, window=9)`；不可测时抛出 `Unmeasurable`，严禁静默伪造角度。
- **接触角符号与坐标约定**：接触点处向上切向量 `(t_r, t_z)` 定义 `θ_left = atan2(t_z, t_r)`、`θ_right = atan2(t_z, -t_r)`，**全程不取 `abs`**，正确支持 `>90°` 疏水角。
  - **关键平移**：Classic 的 `contact_angle.py` 传入以 `(0, b)` 为原点的正幅值 `r`，而 `drop3d.contact_angle.measure_side` 要求左支 `r <= 0`、右支 `r >= 0`。因此在 `DesktopApp/extensions/drop3d_models.py` 中必须先执行 `r_centered = r - ctx['r_apex']`，否则会返回补角。
- **`drop3d` 五门硬拒测契约**：悬滴张力经 `Wo` / `P_s` / `Bo` / `runs test` / 几何条件 5 门核验；任一硬门失败时，`gamma_mN_m` 与 `uncertainty` **必须为 `None`**（如 `test_pendant_valid_and_low_bond_refusal` 断言返回 `REJECT_ILL_CONDITIONED`）。
- **实验性神经定位器契约（`drop3d/locator.py` + `ml/model.py`）**：
  - 输入尺寸 `NET_H=256, NET_W=320`，热图输出 `HM_H=128, HM_W=160`（灰度 + CoordConv 3 通道）。
  - 输出：`seg_logits`（4 类）、`loc_logits`（4 通道：`ch0` 左接触点、`ch1` 右接触点、`ch2` 物理接触面基线、`ch3` 光学地平线）、`valid_logit`（5 维双池化质量头）；模型共 `1,012,425` 参数，导出 FP32 opset-13 单文件 ONNX（约 `4.05 MB`）。
  - **OpenCV DNN 算子白名单（8 项）**：`Add`、`AveragePool`、`Concat`、`Constant`、`Conv`、`MaxPool`、`Relu`、`Resize`。**禁用算子**：`GridSample`、`DeformConv`、`NonZero`、`ScatterND`、`LayerNormalization`、`Loop`、`If`。
  - **五阶段诊断管线（`diagnose_frame`）**：`S1_VALIDATE` → `S2_BASELINE` → `S3_FLANKS` → `S4_FIT_QC` → `S5_PERTURB_QC` → `PASS_ONNX`。
  - **⚠️ 默认参数陷阱**：`measure_with_locator(frame, locator=None, plane=None, valid_thresh=0.90, mode="hybrid", rescue_policy="low_quality")` 的**默认 `mode` 是 `"hybrid"`**（神经优先）。任何需要保证 `P0` 零退化（`common_max_abs_diff_deg == 0.0`）的保守调用或救回评估，**必须显式传 `mode="rescue"`**。

---

## 四、开发环境、运行、测试与打包（Windows PowerShell 5.1）

**双虚拟环境强隔离**：
- **产品 / 运行时环境 `_dev\venv`**：Python 3.12 + OpenCV 5.1.0 + NumPy + SciPy + Flask + pywebview，**零 PyTorch / 零 ONNX Runtime**。
- **训练环境 `_dev\train_venv`**：PyTorch `2.10.0+xpu`（面向本地 Intel Arc B580 `xpu:0`, `bf16`），仅用于 `ml/` 训练、导出与闸门验证。

> **Shell 提示**：本机为 Windows PowerShell 5.1，禁止使用 `&&` / `||`，请使用 `;` 并检查 `$LASTEXITCODE`。

```powershell
# 1. 启动桌面工作台（推荐浏览器模式；也支持 --window / --port N / --test）
.\启动工作台.cmd
.\_dev\venv\Scripts\python.exe -B -X utf8 DesktopApp\app.py --browser

# 2. 跑通 Drop-3D 与定位器全部单元测试（400 passed）
.\_dev\venv\Scripts\python.exe -m pytest tests/drop3d -q

# 3. 跑通桌面端与 /science 全链路集成测试（13 passed）
.\_dev\venv\Scripts\python.exe -m pytest DesktopApp/tests/test_science_integration.py -q

# 4. 经典精度、自动明暗/基线与物理仿真基准
.\_dev\venv\Scripts\python.exe -X utf8 eval_accuracy.py
.\_dev\venv\Scripts\python.exe -X utf8 validation\test_automatic.py
.\_dev\venv\Scripts\python.exe -X utf8 validation\sim_benchmark.py
# 真实对照（需仓库外同级目录 ..\20261116\ 下存在商业仪器 *.avi + *.xls）
.\_dev\venv\Scripts\python.exe -X utf8 eval_real.py
# 批量视频复核
.\_dev\venv\Scripts\python.exe -B -X utf8 validation\run_folder.py --videos "录像目录" --out "结果目录"

# 5. Stage 2.3 低质量分层评测（切勿传 --real-split all，保持 blind_test_14 封存）
.\_dev\venv\Scripts\python.exe -X utf8 validation\eval_stage2_3_lowq.py `
  --onnx _dev\stage2_2_runs\drop_locator_fpn1m_v22.onnx `
  --n-reg 200 --n-stress 200 --n-ood 500 --seed-offset 10000000 `
  --real-split validation --out-json _dev\stage2_3_runs\eval_phase1_dev.json

# 6. ONNX 跨环境部署闸门（train_venv 导出并拉起 _dev\venv 验证 100 样本 parity < 1e-4）
.\_dev\train_venv\Scripts\python.exe -X utf8 ml\verify_onnx_gate.py --help

# 7. 一键打包 Windows exe（输出 AngleDrop\AngleDrop.exe 与 _dev\dist\AngleDrop\）
DesktopApp\packaging\build.bat
```

---

## 五、实测精度、阶段演进与引用口径（供写作者与审查者直引）

> **当前准入结论**：Studio / Classic **默认生产路径保持纯物理算法不变**；神经定位器 `.onnx` 为 **生产 NO-GO**（未放入 `DesktopApp/models/`）。`0.1°` 是研发目标，**尚未经过独立实拍标准样品验收**。

### 1. 分层实测精度汇总

| 场景 / 基准 | 样本规模与条件 | 核心指标（严格按原口径） | 适用说明 |
|---|---|---|---|
| **解析球冠 30–150°** | `eval_accuracy.py`（合成抗锯齿） | `circle` 平均 **`0.02°`** / 最大 **`0.08°`**；`young_laplace` ~`0.7°` / 最大 ~`2°` | 近球形低重力液滴，验证纯拟合链路 |
| **Young–Laplace 合成液滴** | `eval_accuracy.py`（合成） | `circle` 平均 **`0.41°`** / 最大 `0.76°`；`young_laplace` 平均 **`0.72°`** / 最大 ~`2°` | 受重力影响液滴的仿真上限 |
| **B1 常规合成（Phase 1）** | `n=1000`, `v22 + 7366604`, `thresh=0.90`, `policy=low_quality`, `seed_offset=0` | 覆盖 **`P0 85.4% → Rescue 97.3%`**；与 P0 共测 `854/854` 最大偏差 **`0.0°`**；`neural_mae = 0.5336°` | 研发分支实验数据，未默认启用 |
| **B2 严苛低质合成（Phase 1）** | `n=1000`, Harsh Realistic | 覆盖 **`P0 60.9% (safe5=46.9%) → Rescue 86.6% (safe5=72.5%)`**；新增 `257` 帧，`MAE=0.7834°`, `P95=1.88°`, `P99=3.21°`, **`>10°: 0`** | 纯物理退化帧上的仿真救回表现 |
| **B2 极端压测合成（Phase 1）** | `n=1000`, Extreme Stress | 覆盖 **`P0 18.7% (safe5=4.5%) → Rescue 28.4% (safe5=13.8%)`**；新增 `97` 帧，`MAE=1.5317°`, `max=6.80°`, **`>10°: 0`** | 强干扰/大退化边界测试 |
| **B3 OOD 负例（Phase 1）** | `n=3000`, 全 8 类 OOD | **神经单路误接受 `0 / 3000`**（最终 Rescue 误接受 **`201 / 3000`** 均继承自 `P0`） | **严禁**把神经 `0/3000` 写成 Rescue 整体误接受率 |
| **历史 5 组实拍 `hist_5`** | `oneattension-raw-01` 子集（4/5 组、13/18 帧） | `P0 = Rescue` 组 MAE **`0.6616°`**（`max_abs_diff_deg = 0.0°`）；历史旧 CNN 为 `33.684°` | **`historical_diagnostic_replay`，非独立盲测** |
| **商业仪器对照（20261116）** | `eval_real.py`, 19 组视频 | 优质视频（`video8`/`6`/`13`）中位 **`1–2°`**；19 组中位 `young_laplace` **`5.4°`** / `circle` **`5.9°`**（平均 `~12°`） | 商业软件为横向参照而非绝对真值 |
| **全量困难实拍（89 有标注组）** | `oneattension-raw-01`（P0 接受 66 组 / 283 帧） | `P0` 组 MAE **`11.5849°`**；Phase 1 新增救回 **`0` 帧**，`bad_dev = 0/29` | 含暗基板/失焦/斜边等困难帧；**非独立盲测** |

> **给写作者的实拍场景表述建议**：在光照均匀、基板边线清晰的常规正侧视/手机实拍条件下，纯物理路径可做到 **`≤ 2°`**（参考优质视频 `1–2°` 与合成 `0.02°–0.72°`）；`5.4°–11.6°` 主要来自暗基板、失焦与强反光干扰，不应表述为“所有常规照片误差 11.6°”，亦不得在未做标样验收前宣称实拍 `0.1°`。

### 2. Stage 2.0 → 2.3 神经定位器演进速览

| 阶段 | 关键变化 | 真实集 / 门槛结果 | 结论 |
|---|---|---|---|
| **2.0** (`3599652`) | 6 算子 FPN-1M 首次本地 B580 训练（`26m54s`） | 663 帧仅 `+2` 帧；配对 283 帧组 MAE `11.58° → 11.76°`（未提升） | 研发分支 GO / 生产 NO-GO |
| **2.1** (`37ab6dc`) | 双假设基线/倒影尖点 + 旋正掩膜侧缘（`27m58s`） | 净救回 `0` 帧；`blind_test_hist_5` `hybrid` `0.66° → 0.99°` 退化 | 研发分支 GO / 生产 NO-GO |
| **2.2** (`b3981a3`) | 双基线 4-ch/5-attr（`v22`）+ 物理救回重构 + 渲染审计 | 未见集仅 `+2` 帧（`0` 新组）；`blind_test_14` 新增 `0` 帧；`e87c33be_f0043` 误救 `-17.69°` | 研发分支 GO / 生产 NO-GO |
| **2.3 Phase 1** (`7366604`) | 复用 `v22`，Astra P1/P2 安全加固（低质救回策略） | B2 Harsh `60.9%→86.6%` (`>10°: 0`)、B3 神经 `0/3000`；真实回放 `+0` 帧、`bad_dev=0/29` | **当前线上冻结基线**（研发 GO / 生产 NO-GO） |
| **2.3 Phase 2/2b** (`9e423d8`, 本地) | 重训 `v23`/`v23b` + `ch3` 光学列掩码 | `v23b` 在 Astra 预注册 14 项 AND 硬门槛上 **`5 PASS / 9 FAIL`**（`blind_test_14` 未运行保持封存） | **正式 NO-GO 并停损**，未合入本分支 |

完整 9 项 `_dev/` 冻结权重与 JSON 报告 SHA-256 校验表见 [`README.md`](README.md) 第七节。

### 3. 写作者引用禁忌

1. **禁止混写阈值**：合成压力集 `val` 校准阈值（如 Stage 2.0 `0.50`、2.1 `0.93`、2.2 `0.94`）与真实运行阈值 **`0.90`** 必须分开标注。
2. **禁止跨分母比较**：全量接受集 MAE 下降（如 `11.58° → 11.42°`）若伴随样本集变动，必须同时报**共同配对集**（如 283 帧配对）差值。
3. **禁止混淆 OOD 口径**：`neural OOD FA` 与最终 `rescue OOD FA`（含 `P0` 继承误接受）必须同时披露。
4. **禁止将 CPU 多线程延迟写成全口径延迟**：`v22` 在 OpenCV 5.1.0 上 `threads=24` 为 `fwd p95=1.254 ms` / `e2e p95=5.430 ms`，`threads=1` 为 `fwd p95=5.043 ms` / `e2e p95=8.752 ms`——不得宣称“端到端或单线程均 `<5 ms`”。

---

## 六、强制红线、评测卫生与审查检查表

### 强制红线
- **Git 与发布**：严禁推送 `main`；严禁提交 `_dev/`、`.onnx`、`.pt`、`.exe` 或 `AngleDrop.zip`；严禁将未通过独立实拍盲测的 `.onnx` 放入 `DesktopApp/models/`；严禁向产品运行时依赖（`DesktopApp/requirements.txt` / `_dev/venv`）引入 PyTorch 或 ONNX Runtime；严禁改动仓库外兄弟工程目录。
- **P0 不变性**：任何接入 `rescue` 的变更，必须在 `P0` 已测帧上满足 `common_max_abs_diff_deg == 0.0`。
- **数据封存**：`oneattension-raw-01`（663 帧）已在 Stage 2.2 审计后降级披露，**一律标注为 `historical_diagnostic_replay`，严禁再称“盲测”**；`dev_validation_19` 仅作开发诊断；**`blind_test_14`（`partition == "test"`）保持封存，严禁运行 `--real-split all` 或在测试集上调阈值**。
- **可复现 RNG 与硬门槛**：跨版本对比时禁止改动 `ml/dataset.py` 中 `_sample_wide_spec` 的随机数消费顺序；预注册 AND 门槛失败即判定 NO-GO 并停损归档，严禁事后放宽门限。

### PR / 审计核对清单
- [ ] 修改范围仅限任务所需文件，`git status` 无意外修改或未忽略的大文件
- [ ] `DesktopApp/models/` 仍仅包含 `FSRCNN*.pb`，运行时无 `torch` / `onnxruntime` 依赖
- [ ] `.\_dev\venv\Scripts\python.exe -m pytest tests/drop3d -q`（400 passed）与 `test_science_integration.py`（13 passed）全部通过
- [ ] 若调用 `measure_with_locator()` 做保守救回，已显式传 `mode="rescue"`
- [ ] 若新增/修改神经网络算子，已通过 `ml/verify_onnx_gate.py`（8 个白名单算子、100 样本 parity `<1e-4`）
- [ ] 所有评测结论已区分合成/真实、阈值、配对分母、组 MAE/帧 MAE、`neural`/`rescue` OOD FA
- [ ] 未对 `blind_test_14` 执行查看、调参或 `--real-split all`
- [ ] 若涉及权重或冻结 JSON 报告，已记录完整 SHA-256（源码文本注意 Git LF 归一化）

---

## 七、已知工程踩坑与 Stage 3 迭代路线

### 常见工程踩坑（前车之鉴）
1. **PowerShell 5.1 与多进程**：禁止 `&&`/`||`；Windows 下 `ProcessPoolExecutor` 子进程必须从真实 `.py` 文件导入执行，不可在 stdin 内联脚本中启动。
2. **`core.autocrlf=true` 导致哈希漂移**：Windows 检出会将 LF 转为 CRLF，核对冻结源码 SHA-256 时需做 LF 归一化（例如 `drop3d/locator.py` 的 Git LF 哈希为 `2e22e0a4547b...`）。
3. **Intel Arc B580（`xpu:0`）训练性能**：小模型（1.01M 参数）下若不限制 OpenMP 线程且每微批调用 `.item()` 同步，会导致 CPU 97% 空转、GPU 仅 56%。推荐 `OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`bs=32`、累积损失后按 epoch 同步，并使用 `AdamW(foreach=False, fused=False)`。
4. **Classic → Drop-3D 的 `r_apex` 平移**：详见第三节，漏平移会导致亲/疏水角互补翻转。
5. **`measure_with_locator()` 默认模式为 `hybrid`**：未显式传 `mode="rescue"` 会破坏 `P0` 不变性。
6. **`ch3` 光学列掩码 train/inference 对齐**：Stage 2.3 Phase 2 曾暴露训练与推理列掩码不一致导致的偏置；在保留的 `v22` 上强行移植 `ch3` 掩码反而使 DEV19 PASS `7→6`、10k OOD 误接受 `4→5`，因此**不可单独移植**。
7. **仿真器残余标签缺陷**：渲染后审计（`n=2000`）已将总体失配从 `2.60%` 降至 `1.40%`，但 `pendant_invisible` 仍为 **`26/75 (34.67%)`**，不可宣称仿真真值已无缺陷。
8. **`neural_cusp` 尾部风险高度集中**：Phase 2b Harsh 4-seed 中 `neural_cusp` 仅占救回帧 `23/994 (2.31%)`，却贡献了 Top-10 最差误差中的 **`7/10 (70%)`**，是下一阶段高价值的风控目标。

### Stage 3 推荐迭代路线（两条主线）
- **主线 A（模型与几何突破 —— 停止纯合成重训）**：
  1. 建立按**视频 / 设备 / 批次严格隔离**的真实几何标注训练集（标注物理基线、光学基线、左右接触点及不可判定区），继续封存 `blind_test_14`。
  2. 保留轻量 `FPN-1M` 作为粗定位器，在**原图分辨率**上增加局部几何精修（消除 `128×160` 热图与原图尺度的偏差）。
  3. 针对 `neural_cusp` 高风险分支建立独立可靠性校验与拒测门禁。
- **主线 B（软件工程高性价比落地）**：
  1. 在 Studio 主界面围绕自动基线偏移/暗基板/失焦场景强化**风险提示与一键半自动基线精修**交互，无需等待新模型即可直接提升实验员日常 `≤ 2°` 实拍体验。
