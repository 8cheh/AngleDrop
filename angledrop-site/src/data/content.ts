import type { Locale } from "@/lib/i18n";

export const REPO_URL = "https://github.com/8cheh/AngleDrop";
export const RELEASES_URL = "https://github.com/8cheh/AngleDrop/releases/download/v1.3.1/AngleDrop.exe";

export type BenchmarkCategory = "all" | "synthetic" | "rescue" | "real";

export interface BenchmarkRow {
  id: string;
  category: Exclude<BenchmarkCategory, "all">;
  name: Record<Locale, string>;
  subtitle: Record<Locale, string>;
  badge: Record<Locale, string>;
  badgeTone: "blue" | "teal" | "amber" | "slate";
  mae: Record<Locale, string>;
  coverage: Record<Locale, string>;
  note: Record<Locale, string>;
}

/**
 * 严格对齐 AngleDrop-merged/AGENTS.md 第五节与 docs/accuracy_comparison.md
 * 严禁混写阈值、跨分母对比、混淆 neural/rescue OOD FA、或虚报实拍 0.1°
 */
export const BENCHMARK_ROWS: BenchmarkRow[] = [
  {
    id: "cap",
    category: "synthetic",
    name: { zh: "解析球冠 30–150°", en: "Analytic Spherical Cap 30–150°" },
    subtitle: { zh: "抗锯齿渲染 · 无重力真值", en: "Anti-aliased · zero-gravity GT" },
    badge: { zh: "合成真值", en: "Synthetic GT" },
    badgeTone: "blue",
    mae: { zh: "0.02° (max 0.08°)", en: "0.02° (max 0.08°)" },
    coverage: { zh: "circle 全覆盖", en: "circle full coverage" },
    note: {
      zh: "近球形低重力理论极限；验证纯亚像素提取与几何拟合链路。",
      en: "Theoretical ceiling for gravity-free drops; validates extraction & fit chain.",
    },
  },
  {
    id: "yl-synth",
    category: "synthetic",
    name: { zh: "Young–Laplace 合成液滴", en: "Young–Laplace Synthetic Drops" },
    subtitle: { zh: "含重力变形数值轮廓", en: "Gravity-deformed numerical profiles" },
    badge: { zh: "合成真值", en: "Synthetic GT" },
    badgeTone: "blue",
    mae: { zh: "0.41° / 0.72°", en: "0.41° / 0.72°" },
    coverage: { zh: "max 0.76° / ~2°", en: "max 0.76° / ~2°" },
    note: {
      zh: "circle 平均 0.41° / young_laplace 平均 0.72°（纯拟合仿真上限）。",
      en: "circle avg 0.41° / young_laplace avg 0.72° (simulation upper bound).",
    },
  },
  {
    id: "b1-reg",
    category: "rescue",
    name: { zh: "B1 常规合成图（Phase 1）", en: "B1 Regular Synthetic (Phase 1)" },
    subtitle: { zh: "n=1000 · thresh=0.90 · v22+7366604", en: "n=1000 · thresh=0.90 · v22+7366604" },
    badge: { zh: "研发实验 · 合成", en: "R&D · Synthetic" },
    badgeTone: "teal",
    mae: { zh: "神经 0.5336°", en: "neural 0.5336°" },
    coverage: { zh: "P0 85.4% → Rescue 97.3%", en: "P0 85.4% → Rescue 97.3%" },
    note: {
      zh: "与 P0 共测 854/854 帧最大偏差 0.0°；ONNX 未默认启用。",
      en: "854/854 P0-shared frames show max diff 0.0°; ONNX withheld from default.",
    },
  },
  {
    id: "b2-harsh",
    category: "rescue",
    name: { zh: "B2 严苛低质合成（Harsh）", en: "B2 Harsh Realistic Synthetic" },
    subtitle: { zh: "n=1000 · 强模糊/噪声/偏移", en: "n=1000 · heavy blur/noise/shift" },
    badge: { zh: "研发实验 · 合成", en: "R&D · Synthetic" },
    badgeTone: "teal",
    mae: { zh: "新增 257 帧: 0.7834°", en: "257 rescued: 0.7834°" },
    coverage: { zh: "60.9% → 86.6% (safe5 72.5%)", en: "60.9% → 86.6% (safe5 72.5%)" },
    note: {
      zh: "新增帧 P95=1.88°、P99=3.21°、>10°: 0；严禁当作实拍指标。",
      en: "Rescued P95=1.88°, P99=3.21°, >10°: 0; synthetic benchmark only.",
    },
  },
  {
    id: "b2-extreme",
    category: "rescue",
    name: { zh: "B2 极端压测合成（Extreme）", en: "B2 Extreme Stress Synthetic" },
    subtitle: { zh: "n=1000 · 多重叠加退化", en: "n=1000 · compounded degradations" },
    badge: { zh: "研发实验 · 合成", en: "R&D · Synthetic" },
    badgeTone: "teal",
    mae: { zh: "新增 97 帧: 1.5317°", en: "97 rescued: 1.5317°" },
    coverage: { zh: "18.7% → 28.4% (safe5 13.8%)", en: "18.7% → 28.4% (safe5 13.8%)" },
    note: {
      zh: "新增帧最大误差 6.80°、>10°: 0；边界压力测试。",
      en: "Max rescued error 6.80°, >10°: 0; boundary stress evaluation.",
    },
  },
  {
    id: "b3-ood",
    category: "rescue",
    name: { zh: "B3 OOD 负例拒测集（8 类）", en: "B3 OOD Negative Set (8 types)" },
    subtitle: { zh: "n=3000 · 越界与异常场景", en: "n=3000 · out-of-distribution" },
    badge: { zh: "拒测安全", en: "Refusal Safety" },
    badgeTone: "amber",
    mae: { zh: "神经误接受 0 / 3000", en: "Neural FA: 0 / 3000" },
    coverage: { zh: "最终 Rescue FA: 201 / 3000", en: "Final Rescue FA: 201 / 3000" },
    note: {
      zh: "最终 Rescue 的 201 帧误接受均继承自 P0；严禁仅写 0/3000。",
      en: "All 201 Rescue false accepts are inherited from P0; reported together.",
    },
  },
  {
    id: "hist5",
    category: "real",
    name: { zh: "真实清晰实验图 hist_5", en: "Real Clear Dataset hist_5" },
    subtitle: { zh: "oneattension-raw-01 子集（4/5 组）", en: "oneattension-raw-01 (4/5 groups)" },
    badge: { zh: "历史回放 · 非盲测", en: "Replay · Not Blind" },
    badgeTone: "amber",
    mae: { zh: "组 MAE 0.6616°", en: "Group MAE 0.6616°" },
    coverage: { zh: "13 / 18 帧 (diff=0.0°)", en: "13 / 18 frames (diff=0.0°)" },
    note: {
      zh: "historical_diagnostic_replay，非独立盲测；旧探索性 CNN 为 33.684°。",
      en: "historical_diagnostic_replay (not blind test); legacy CNN was 33.684°.",
    },
  },
  {
    id: "real-19",
    category: "real",
    name: { zh: "商业仪器横向对照（19 组）", en: "Commercial Goniometer Ref (19 vids)" },
    subtitle: { zh: "20261116 · 优质视频 1–2°", en: "20261116 · clean videos 1–2°" },
    badge: { zh: "真实对照", en: "Real Reference" },
    badgeTone: "slate",
    mae: { zh: "中位 5.4° / 5.9°", en: "Median 5.4° / 5.9°" },
    coverage: { zh: "平均 ~12° (YL / circle)", en: "Mean ~12° (YL / circle)" },
    note: {
      zh: "商业软件为参照而非绝对真值；暗基板基线偏 10–20 px 可致 20–30° 误差。",
      en: "Commercial software is a reference, not GT; dark-stage baseline dominates error.",
    },
  },
  {
    id: "real-all",
    category: "real",
    name: { zh: "全量困难实拍（89 有标注组）", en: "Hard Real Set (89 Labeled Groups)" },
    subtitle: { zh: "oneattension-raw-01 · 含暗基板/失焦", en: "oneattension-raw-01 · hard frames" },
    badge: { zh: "历史回放 · 非盲测", en: "Replay · Not Blind" },
    badgeTone: "amber",
    mae: { zh: "P0 组 MAE 11.5849°", en: "P0 Group MAE 11.5849°" },
    coverage: { zh: "66/89 组 · 283/369 帧", en: "66/89 groups · 283/369 frames" },
    note: {
      zh: "Phase 1 新增救回 0 帧、bad_dev=0/29；blind_test_14 保持封存。",
      en: "Phase 1 added 0 frames, bad_dev=0/29; blind_test_14 remains sealed.",
    },
  },
];

export interface ResearchStage {
  stage: string;
  commit: string;
  status: "merged" | "frozen" | "nogo" | "next";
  statusLabel: Record<Locale, string>;
  title: Record<Locale, string>;
  summary: Record<Locale, string>;
  metrics: Record<Locale, string[]>;
}

export const RESEARCH_STAGES: ResearchStage[] = [
  {
    stage: "Stage 2.0",
    commit: "3599652",
    status: "merged",
    statusLabel: { zh: "生产 NO-GO", en: "Prod NO-GO" },
    title: { zh: "DropLocator-FPN-1M 首次本地训练", en: "DropLocator-FPN-1M Initial B580 Run" },
    summary: {
      zh: "基于本地 Intel Arc B580（bf16, 26m54s）以纯物理仿真 30,000 样本训练 6 算子白名单网络，并通过 OpenCV DNN CPU 零 PyTorch 部署闸门。",
      en: "Trained 6-op whitelist FPN-1M on Intel Arc B580 (bf16, 26m54s) purely on 30k physics-simulated images; passed OpenCV DNN CPU gate.",
    },
    metrics: {
      zh: ["全量 663 帧仅 +2 帧", "配对 283 帧 11.58° → 11.76°", "未放入 DesktopApp/models/"],
      en: ["+2 frames on 663-frame set", "Paired 283f: 11.58° → 11.76°", "Withheld from DesktopApp/models/"],
    },
  },
  {
    stage: "Stage 2.1",
    commit: "37ab6dc",
    status: "merged",
    statusLabel: { zh: "生产 NO-GO", en: "Prod NO-GO" },
    title: { zh: "双假设基线 / 倒影尖点与旋正掩膜", en: "Dual-Hypothesis Baseline & Rotated Flanks" },
    summary: {
      zh: "分离光学地平线与物理接触面标签，支持 >140° 超疏水与大倾角侧缘追踪，并引入 hybrid / rescue 双模式。",
      en: "Decoupled optical horizon from physical contact plane; added rotated mask-guided flank tracing and hybrid/rescue modes.",
    },
    metrics: {
      zh: ["真实集净救回 0 帧", "hist_5 hybrid 0.66° → 0.99° 退化", "明确揭示单通道先验均值过冲"],
      en: ["0 net rescued real frames", "hist_5 hybrid 0.66° → 0.99°", "Diagnosed single-channel bias"],
    },
  },
  {
    stage: "Stage 2.2",
    commit: "b3981a3",
    status: "merged",
    statusLabel: { zh: "生产 NO-GO", en: "Prod NO-GO" },
    title: { zh: "双基线 4 通道与 5 维质量头重构", en: "Dual-Baseline 4-Ch & 5-Attr Head (v22)" },
    summary: {
      zh: "升级为 1,012,425 参数 / 8 算子白名单网络（ch2 物理面 + ch3 光学线），完成渲染后 2,000 样本真值审计（失配 2.60% → 1.40%）。",
      en: "Upgraded to 1,012,425 params / 8-op whitelist (ch2 physical + ch3 optical); post-render audit reduced mismatch 2.60% → 1.40%.",
    },
    metrics: {
      zh: ["未见集 +2 帧（0 新组）", "blind_test_14 新增 0 帧", "诚实披露 pendant_invisible 34.67%"],
      en: ["Unseen +2 frames (0 new groups)", "blind_test_14: 0 added frames", "Disclosed pendant_invisible 34.67%"],
    },
  },
  {
    stage: "Stage 2.3 P1",
    commit: "7366604",
    status: "frozen",
    statusLabel: { zh: "线上冻结基线", en: "Frozen R&D Baseline" },
    title: { zh: "低质量救回算子与 Astra 安全加固", en: "Low-Quality Rescue & Astra Safety Hardening" },
    summary: {
      zh: "复用冻结 v22 权重，修复全部 5 项 P1/P2 审计项，统一 rescue_policy=\"low_quality\" 与 P0 不变性（diff = 0.0°）。",
      en: "Reused frozen v22 weights, resolved all 5 Astra P1/P2 items, enforcing P0 invariance (diff = 0.0°) in rescue mode.",
    },
    metrics: {
      zh: ["B2 Harsh 60.9% → 86.6% (>10°: 0)", "B3 OOD 神经 0/3000 (Rescue 201 继承 P0)", "真实回放 +0 帧 · 生产仍保持纯物理"],
      en: ["B2 Harsh 60.9% → 86.6% (>10°: 0)", "B3 OOD neural 0/3000 (201 from P0)", "Real replay +0 · Prod stays pure physics"],
    },
  },
  {
    stage: "Stage 2.3 P2/2b",
    commit: "9e423d8",
    status: "nogo",
    statusLabel: { zh: "正式停损归档", en: "Formal NO-GO" },
    title: { zh: "v23 / v23b 预注册 14 项硬门槛停损", en: "v23 / v23b Pre-Registered 14-Gate Stop" },
    summary: {
      zh: "面对预注册的 14 项 AND 硬门槛，v23b 实测 5 PASS / 9 FAIL。团队拒绝事后放宽门限，果断停损并封存 blind_test_14。",
      en: "Under 14 pre-registered AND hard gates, v23b scored 5 PASS / 9 FAIL. Thresholds stayed locked; halted and kept blind_test_14 sealed.",
    },
    metrics: {
      zh: ["归档本地分支 exp/stage2_3-phase2-2b", "发现 neural_cusp 占 2.31% 却贡献 70% Top-10 误差", "blind_test_14 全程未运行保持封存"],
      en: ["Archived on exp/stage2_3-phase2-2b", "neural_cusp: 2.31% share, 70% Top-10 err", "blind_test_14 never executed"],
    },
  },
  {
    stage: "Stage 3",
    commit: "roadmap",
    status: "next",
    statusLabel: { zh: "下一阶段", en: "Next Frontier" },
    title: { zh: "停止纯合成重训 · 转向真实几何精修", en: "End Pure-Synth · Real Geometry Refinement" },
    summary: {
      zh: "两条并行主线：① 构建按视频/设备/批次严格隔离的真实标注训练集，在原图分辨率做局部几何精修并治理 neural_cusp 尾部风险；② Studio 强化一键半自动基线微调与风险提示。",
      en: "Two tracks: (1) Device/batch-isolated real annotations with full-res local geometric refinement & cusp gating; (2) Studio one-click semi-auto baseline polish.",
    },
    metrics: {
      zh: ["原图分辨率局部几何精修", "neural_cusp 独立可靠性门禁", "Studio 半自动基线体验升级"],
      en: ["Full-res local geometry refinement", "Independent neural_cusp gating", "Studio semi-auto baseline UX"],
    },
  },
];

export interface FitModelInfo {
  key: string;
  nameZh: string;
  nameEn: string;
  descZh: string;
  descEn: string;
  bestForZh: string;
  bestForEn: string;
}

export const FIT_MODELS: FitModelInfo[] = [
  {
    key: "auto",
    nameZh: "自适应融合 (auto)",
    nameEn: "Adaptive Fusion (auto)",
    descZh: "结合几何一致性检验，在球冠圆拟合与 Young–Laplace 之间智能切换。",
    descEn: "Switches intelligently between spherical cap circle fit and Young–Laplace.",
    bestForZh: "日常默认首选",
    bestForEn: "Default choice",
  },
  {
    key: "young_laplace",
    nameZh: "Young–Laplace",
    nameEn: "Young–Laplace",
    descZh: "含毛细常数与重力修正的轴对称物理方程拟合。",
    descEn: "Axisymmetric capillary-gravity ODE fitting.",
    bestForZh: "大液滴 / 明显重力变形",
    bestForEn: "Large gravity-deformed drops",
  },
  {
    key: "circle",
    nameZh: "圆弧 (Kasa + GN)",
    nameEn: "Circle (Kasa + GN)",
    descZh: "Kasa 解析初值 + Gauss–Newton 几何距离精修。",
    descEn: "Kasa algebraic init + Gauss–Newton geometric refinement.",
    bestForZh: "低 Bond 数近球形液滴",
    bestForEn: "Low-Bo spherical caps",
  },
  {
    key: "ellipse",
    nameZh: "椭圆 (Halir–Flusser)",
    nameEn: "Ellipse (Halir–Flusser)",
    descZh: "真几何距离约束椭圆拟合，显式梯度切线。",
    descEn: "Geometric-distance ellipse fit with explicit gradient tangent.",
    bestForZh: "轻微压扁 / 非标准球冠",
    bestForEn: "Slightly flattened drops",
  },
  {
    key: "poly2",
    nameZh: "二次多项式 r(z)",
    nameEn: "Quadratic r(z)",
    descZh: "翻转变量拟合避免 θ≈90° 时斜率发散。",
    descEn: "Flipped-axis r(z) prevents vertical slope blowup near 90°.",
    bestForZh: "局部近接触区外推",
    bestForEn: "Near-contact local extrapolation",
  },
  {
    key: "poly3",
    nameZh: "三次多项式 r(z)",
    nameEn: "Cubic r(z)",
    descZh: "保留一阶曲率变化，灵活跟踪局部弯曲。",
    descEn: "Captures curvature variation along the contact flank.",
    bestForZh: "中低噪声局部切线",
    bestForEn: "Moderate-noise local tangent",
  },
  {
    key: "spline",
    nameZh: "平滑样条",
    nameEn: "Smoothing Spline",
    descZh: "非参数平滑曲线求导，适配非理想轮廓。",
    descEn: "Non-parametric smoothed contour differentiation.",
    bestForZh: "复杂/不对称形貌对照",
    bestForEn: "Asymmetric contour reference",
  },
  {
    key: "line",
    nameZh: "局部直线",
    nameEn: "Local Tangent Line",
    descZh: "近基线窄带稳健线性拟合。",
    descEn: "Robust linear regression in the narrow contact band.",
    bestForZh: "极小窗口快速核查",
    bestForEn: "Tiny-window sanity check",
  },
  {
    key: "drop3d_ext",
    nameZh: "Drop-3D 扩展模型",
    nameEn: "Drop-3D Extension",
    descZh: "内置 r_apex 平移契约的 drop3d_circle 与 drop3d_ellipse。",
    descEn: "drop3d_circle & drop3d_ellipse with explicit r_apex translation.",
    bestForZh: "跨工具严格口径复核",
    bestForEn: "Strict cross-tool verification",
  },
];

export const PLUGIN_CODE_SNIPPET = `# extensions/my_method.py — drop in & click "Reload" (no rebuild)
import numpy as np

def my_angle(r, z, side, ctx):
    import contact_angle as ca
    co = np.polyfit(z, r, 1)  # fit r(z) to avoid blowup at 90 deg
    ang = ca.angle_from_tangent(float(co[0]), 1.0, side)
    return {"angle_deg": ang, "rms_px": None, "curve": lambda zs: np.polyval(co, zs)}

def register(api):
    api.register_angle("mymodel", "My Custom Tangent", my_angle)`;
