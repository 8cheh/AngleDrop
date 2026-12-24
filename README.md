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

### Stage 2.2：双基线独立通道、物理救回算子重构与冻结盲测审计

- **审计结论（GPT-6.3 Astra 独立只读审计）**：
  - **生产默认打包 `rescue`：NO-GO**；**生产启用 `hybrid`：NO-GO（仅保留影子评估）**；**研发分支提交与推送（`feat/drop3d-core-algorithms`）：GO**。
  - `drop_locator_fpn1m_v22.onnx` 仅作为实验候选产物，**未放入 `DesktopApp/models/`，Studio / Classic 默认路径保持纯物理算法不变**，亦不推送至 `main`。
- **架构升级、代码资产与训练出处**：
  - **模型与算子**：`DropLocatorFPN1M` 升级为双基线独立通道（ch2 物理接触面 + ch3 光学地平线）与 5 维双池化（`AvgPool` + `MaxPool`）质量头（`1,012,425` 参数）；重构 `drop3d/locator.py`（主连通域掩膜传播、局部毛细拟合跨度、半高光学地平线、连续侧缘跟踪、独立终端检验 `E_img`、固定圆法向扰动与不确定度传播 QC）；新增无网络对照 `validation/enhanced_physics_p1.py`、开发集消融 `validation/dev_ablation_val19.py` 与仿真真值渲染后审计 `validation/audit_sim_labels.py`。
  - **本地 B580 训练出处**：在 `xpu:0`（`bf16`，30k / 2.4k / 1k 纯物理仿真分片，零实拍图、零 Colab 配额）完成 14 轮初始训练后因服务重启中断；随后由 Epoch 14 起始权重（`_dev/stage2_2_runs/fpn1m_v22/best.pt`）独立续训 8 轮余弦尾轮（`--init-weights` + `--min-lr-ratio`，`_dev/stage2_2_runs/fpn1m_v22_cont/history.json` **仅独立记录该 8 轮，不单独证明起始检查点的前 14 轮**）。续训第 8 轮取得最佳 `sel_score=1.6946`：`contact_med_px=0.878`、`phys_med_px=0.488`、`phys_signed_bias_px=+0.007`、`opt_med_px=0.230`、`thick_needle_false_reject=0.0167`、`ood_fa_at_090=0.0102`、`pos_rec_at_090=0.9814`、`valid_auroc=0.9978`。
- **ONNX 部署闸门（PASS，仅代表工程门禁通过，不代表产品门禁通过）**：
  - `4,054,556 bytes`、`1,012,425` 参数、8 个白名单算子（`Add`/`AveragePool`/`Concat`/`Constant`/`Conv`/`MaxPool`/`Relu`/`Resize`）、100 样本最大 parity 绝对差 `4.48227e-5`（`< 1e-4`）、`edge_ok=true`。
  - OpenCV 5.1.0 CPU 计时边界：`threads=24` 时 `forward p95 = 1.254 ms`、`pre+fwd+dec p95 = 5.430 ms`；`threads=1` 时 `forward p95 = 5.043 ms`、`pre+fwd+dec p95 = 8.752 ms`（**不得宣称端到端或单线程均低于 `5 ms`**）。
- **仿真真值渲染后审计（`n=2000`，`audit_sim_before.json` → `audit_sim_after.json`）**：
  - 渲染后总体失配：`52/2000 (2.60%) → 28/2000 (1.40%)`；`border_touch_not_touching`：`21/78 (26.92%) → 1/81 (1.23%)`；`pos_accidental_border_touch=0`、`pos_label_contradiction=0`、`clipped_not_touching=0`、`needle_block_not_occluding=0`、`multi_drop_single_cc=0`；`stage_dust` 最大差值 `p10: 12.9 → 22.0`、`median: 30.0 → 46.0`。
  - **残余缺陷显式披露**：`pendant_invisible` 从 **`16/69 (23.19%)` 升至 `26/75 (34.67%)`**，不能宣称仿真标签失配已全面修复。
- **合成压力集 `test_synth`（独立 `val` 校准阈值，禁止与真实运行阈值混写）**：
  - `n=400`（`272 valid / 128 OOD`），**`val` 校准阈值 `valid_thresh=0.94`**（严禁与下方真实冻结阈值 `0.90` 混写或替代真实验证）：`contact_med_px = 0.983 px`，`phys_signed_bias_px = -0.018 px`；`rescue` 有效覆盖率 `20.96% → 29.04%`，MAE `15.2324° → 12.0945°`，`rescue_ood_fa_rate = 4.69%`（与纯物理 `4.69%` 相同；神经单路 `neural_ood_fa_rate = 2.34%` 不可当作 `rescue` OOD FA）。
- **真实集 `oneattension-raw-01` 唯一冻结评估（运行阈值 `valid_thresh=0.90`）**：
  - **分区披露**：`dev_validation_19`（19 组 / 81 帧）已用于 sim-to-real 开发诊断；`holdout_train_117`（117 组 / 525 帧）与 `blind_test_14`（14 组 / 57 帧）在本次冻结评估前未见；`blind_test_hist_5`（5 组 / 18 帧）属于 `blind_test_14` 子集，**不重复计数**。
  - **口径区分**：严格区分全量（**150 组 / 663 帧**）与有标注集（**89 组 / 369 帧**），以及**组 MAE**（组内有符号误差先平均再取绝对值）与**新增帧 MAE**（新增单帧绝对误差均值）。不同接受集不得直接宣称同分母精度提升：
    - **全量 150 组 / 663 帧**：`P0 = 406/663`；`P1 = 423/663`（`+17`：仅 5 帧有标注，MAE **`40.9051°`**、最大 **`87.8235°`**，另 12 帧无标注；不能称 17 帧全为误救，也不代表可靠覆盖提升）；`N1_v20 = 408/663`（`+2`，均在开发集）；`N3_v22 rescue = 410/663`（`+4`：3 帧有标注 MAE `8.2975°`、最大 `17.6888°`，另 1 帧无标注；`lost_pure_frames=0`）。有标注接受集：`geom_cap` 为 **`89/89` 组 / `369/369` 帧**（组 MAE `17.0923°`）；`P0` 为 **`66/89` 组 / `283/369` 帧**（组 MAE `11.5849°`）；`N3 rescue` 为 **`67/89` 组 / `286/369` 帧**（full-accepted 组 MAE `11.4774°`，共同 283 帧 / 66 组均 `11.5849°`、`max_abs_diff_deg=0.0°`）。
    - **真正未见集（`holdout_train_117` + `blind_test_14` = 131 组 / 582 帧）**：`P0 363 → N3 rescue 365`（净增 **2 帧 / +0.34 pp**，两帧所属组均已有 P0 接受结果，**真正新增覆盖组数为 `0`**；有标注 `249 → 251 / 324` 帧，接受组维持 `59/78`）。
    - **`holdout_train_117`（未见，117 组 / 525 帧）**：`P0 320 → N3 rescue 322`（`+2` 有标注帧：`fecb156a_f0074` 误差 **`+1.567°`** [`P1` 亦接受、`N1` 未接受]、`dfbfa98e_f0400` 误差 **`-5.636°`** [`P1`/`N1` 均未接受]，新增帧 MAE `3.6018°`、最大绝对误差 `5.6361°`，无标注增量 `0`；full-accepted 组 MAE `12.7952° → 12.5393°`）。
    - **`blind_test_14`（盲测，14 组 / 57 帧）**：`P0 = P1 = N1 = N3 rescue = 43/57`（新增 **`0` 帧**；有标注 26/31 帧、7/8 组，组 MAE `11.9497°`；`geom_cap` 为 31/31 帧、8/8 组的 `10.1067°`）。
    - **`blind_test_hist_5`（盲测子集，5 组 / 18 帧）**：`rescue` 共同接受与 full-accepted 均为 **4/5 组、13/18 帧**，组 MAE **`0.6616°`**、bias `-0.4116°`（`max_abs_diff_deg=0.0°`，无退化，第 5 组仍未覆盖；历史 CNN `33.684°` 仅为历史基线参考，非此次同接受集重测）。
    - **`dev_validation_19`（已披露开发集，19 组 / 81 帧）**：`N3 rescue` 新增 2 帧均在 `e87c33be` 组——有标注 `e87c33be_f0043` 误差 **`-17.6888°`**（开发集 full-accepted 组 MAE 从 `2.2291°` 恶化至 `4.1615°`，劣于 `N1` 的 `2.2462°`），以及唯一新增无标注帧 Tier B `e87c33be_f0229`（**未见集无标注增量为 0 不等于误接受率为 0**）。
    - **`tier_a_28_groups`（28 组 / 92 帧）**：`P0 = P1 = N1 = N3 rescue = 62/92`（22/28 组，组 MAE `5.2762°`）。
  - **归因（明确区分集合差、反向丢失与净差）**：
    - `ProductGain`（`N3 \ P0`）：全量 **`+4`** / 未见集 **`+2`**。
    - `NeuralGain`（`N3 \ P1`）：全量独有 **`2`**（`dfbfa98e_f0400`、`e87c33be_f0043`）/ 未见集独有 **`1`**（`dfbfa98e_f0400`）；`N3` 相对 `P1` 接受数量净差为 **`-13`**（全量与未见集均 `-13`）。
    - `TrainingGain`（`N3 \ N1`）：全量独有 **`4`**、反向丢失 `N1` 原有救回 **`2`**（均在开发集），相对 `N1` **净增 `+2`**（不得写成净增 4 帧）；未见集独有 **`2`**、反向丢失 **`0`**，净增 **`+2`**。注：`N1`/`N3` 因 5 维质量头与双基线触发条件差异，并非纯训练消融。
  - **影子 `N3_v22 hybrid`（研发信号，不得计入 `rescue` 收益）**：共同接受集组 MAE 全量 `11.5849° → 11.0970°`（最大单帧变化 `17.979436°`）、`holdout_train_117` `12.7952° → 12.1907°`（`17.979436°`）、`tier_a_28_groups` `5.2762° → 4.9201°`（`6.499599°`）、`blind_test_14` `11.9497° → 11.9807°`（`0.797191°`）、`blind_test_hist_5` `0.6616° → 0.6860°`（`0.174898°`）。
  - **诊断拒因分布（全量 663 帧独立诊断，非仅 P0 失败帧）**：`S1_VALIDATE` 由 `N1` 的 `330` 增至 `N3` 的 `403`（含质量/拓扑/接触点门禁，不能单纯归结为阈值过高），`PASS_ONNX` 由 `154` 降至 `121`；`N3` 其余为 `S2_BASELINE=109`、`S3_FLANKS=2`、`S4_FIT_QC=14`、`S5_PERTURB_QC=14`。
- **哈希出处与源码边界限制**：
  - `N3_v22` ONNX SHA-256：`b67b8d2c63d8711351450aa2a298b40fa32a59b54b1043c9f3afcfe754cd200d`
  - `N1_v20` ONNX SHA-256：`500b9ba5b949b3cc75a3d45b9d0cb411ca04257a782de511e011703698f59adf`
  - 冻结评估源码 SHA-256：`drop3d/locator.py = 1aad8ca58f03fb10388fea1be6b0396d291d421a502c624c380dcb7e09d3df59`、`validation/enhanced_physics_p1.py = 2f631c5f353dfae4e1b15ca65a63f9ca084a02bebfcd53d525a10600015a41aa`、`validation/eval_zero_shot.py = 123cfa1000d667d7cac639e303bb847fde7546f376626b77931c04319ee889f9`（冻结报告本地保存于 `_dev/stage2_2_runs/eval_v22_report.json`，不入库）。
  - 限制说明：`eval_zero_shot.py` 直接复用 `P0` 成功帧仅在失败时执行 `rescue`（零退化为构造保证；`measure_with_locator()` 默认模式仍为 `hybrid`，若接入产品必须显式传 `mode="rescue"`）；CSV 分区未在脚本内强制校验组间互斥/帧唯一性；`drop3d/locator.py:1299-1300` 的 cusp 接近光学线早退分支待后续单测确认边界。
- **下一步最高优先级**：优先建立新的独立真实困难样本验收集（含真实标注困难组与 OOD 负例），而非在现有盲测集上继续调阈值；先复核 `e87c33be` 同组误救与无标注接受、拆分 `P0` 失败帧上的 `S1_VALIDATE` 细分拒因，再预先冻结新增覆盖组数、误救上限、尾部误差与回归标准进行独立验证。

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
