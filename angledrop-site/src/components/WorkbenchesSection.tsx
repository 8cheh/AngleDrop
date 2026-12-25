"use client";

import React, { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Monitor, Layers, FlaskConical, Play, Puzzle, FileSpreadsheet } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { SectionHeader } from "./SectionHeader";

type BenchKey = "studio" | "classic" | "science";

// 可拖动交互的视频示例帧序列（共 16 个关键点）
const SAMPLE_FRAMES = [
  107.8, 106.9, 105.4, 103.5, 101.8, 100.1, 98.0, 96.4,
  95.1, 93.8, 92.3, 91.2, 90.4, 89.7, 89.5, 89.0,
];

export function WorkbenchesSection() {
  const { locale } = useLocale();
  const [active, setActive] = useState<BenchKey>("studio");
  const [frameIdx, setFrameIdx] = useState(7);

  const curAngle = SAMPLE_FRAMES[frameIdx];
  const leftAngle = curAngle - 0.2;
  const rightAngle = curAngle + 0.2;
  const markerX = 42 + (frameIdx / (SAMPLE_FRAMES.length - 1)) * 450;
  const markerY = 120 - ((curAngle - 86) / 26) * 90;

  const tabs: { key: BenchKey; icon: typeof Monitor; labelZh: string; labelEn: string; route: string }[] = [
    { key: "studio", icon: Monitor, labelZh: "Studio 主工作台", labelEn: "Studio Workbench", route: "/" },
    { key: "classic", icon: Layers, labelZh: "Classic 四步对比", labelEn: "Classic 4-Step", route: "/classic" },
    { key: "science", icon: FlaskConical, labelZh: "Science 界面科学", labelEn: "Science Core", route: "/science" },
  ];

  const polyPoints = SAMPLE_FRAMES.map((ang, i) => {
    const x = 42 + (i / (SAMPLE_FRAMES.length - 1)) * 450;
    const y = 120 - ((ang - 86) / 26) * 90;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");

  return (
    <section
      id="workbenches"
      className="py-20 sm:py-28 bg-white dark:bg-[#09090b] border-t border-black/[0.06] dark:border-white/[0.06] transition-colors duration-300"
    >
      <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 mb-10">
          <SectionHeader
            eyebrow={locale === "zh" ? "TECH SPEC 04 · 三大离线工作台" : "TECH SPEC 04 · THREE WORKBENCHES"}
            title={
              locale === "zh"
                ? "一个本地服务，覆盖测量、对比与界面物理"
                : "One loopback server for goniometry, ablation, and physics."
            }
          />

          <div
            className="inline-flex flex-wrap bg-zinc-100 dark:bg-white/[0.05] p-1 rounded-full border border-black/[0.07] dark:border-white/[0.10] self-start max-w-full"
            role="tablist"
          >
            {tabs.map((t) => {
              const Icon = t.icon;
              const isAct = active === t.key;
              return (
                <button
                  key={t.key}
                  type="button"
                  role="tab"
                  aria-selected={isAct}
                  onClick={() => setActive(t.key)}
                  className={`relative inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs sm:text-sm font-medium transition-colors whitespace-nowrap ${
                    isAct
                      ? "text-white dark:text-black"
                      : "text-zinc-600 dark:text-zinc-300 hover:text-black dark:hover:text-white"
                  }`}
                >
                  {isAct && (
                    <motion.span
                      layoutId="benchTabPill"
                      transition={{ type: "spring", stiffness: 420, damping: 32 }}
                      className="absolute inset-0 rounded-full bg-zinc-900 dark:bg-white"
                    />
                  )}
                  <span className="relative z-10 inline-flex items-center gap-1.5">
                    <Icon className="w-3.5 h-3.5" />
                    <span>{locale === "zh" ? t.labelZh : t.labelEn}</span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="rounded-[24px] bg-[#f5f5f7] dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] shadow-instrument-lg dark:shadow-instrument-lg-dark overflow-hidden">
          <div className="px-5 py-3 bg-white dark:bg-black/50 border-b border-black/[0.06] dark:border-white/[0.08] flex items-center justify-between gap-3">
            <div className="flex items-center gap-2 min-w-0">
              <div className="flex gap-1.5 shrink-0">
                <span className="w-2.5 h-2.5 rounded-full bg-rose-400/80" />
                <span className="w-2.5 h-2.5 rounded-full bg-amber-400/80" />
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-400/80" />
              </div>
              <span className="ml-2 px-2.5 py-0.5 rounded-md bg-zinc-100 dark:bg-white/[0.06] text-[11px] font-mono text-zinc-600 dark:text-zinc-300 truncate">
                http://127.0.0.1:&lt;port&gt;{tabs.find((t) => t.key === active)?.route}
              </span>
            </div>
            <span className="hidden sm:inline-block text-[10.5px] font-mono text-emerald-700 dark:text-emerald-300 bg-emerald-500/15 px-2 py-0.5 rounded border border-emerald-500/30 shrink-0">
              OFFLINE · LOOPBACK
            </span>
          </div>

          <div className="p-5 sm:p-8">
            <AnimatePresence mode="wait">
              <motion.div
                key={`${active}-${locale}`}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.22 }}
              >
                {active === "studio" && (
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                    <div className="lg:col-span-7 rounded-2xl bg-white dark:bg-black/45 border border-black/[0.06] dark:border-white/[0.08] p-5 flex flex-col justify-between gap-4">
                      <div className="flex items-center justify-between">
                        <div className="text-sm font-semibold text-zinc-900 dark:text-white">
                          {locale === "zh" ? "拖动滑块 scrub 视频帧序（互动预览）" : "Scrub video frame timeline (interactive)"}
                        </div>
                        <span className="text-xs font-mono text-zinc-500 dark:text-zinc-400">
                          frame {frameIdx * 25} · 40 Hz
                        </span>
                      </div>
                      <svg viewBox="0 0 520 148" className="w-full h-auto rounded-xl bg-zinc-50 dark:bg-[#050507] border border-black/[0.05] dark:border-white/[0.06]">
                        <line x1="36" y1="30" x2="500" y2="30" stroke="rgba(128,128,128,0.18)" strokeDasharray="3 4" />
                        <line x1="36" y1="75" x2="500" y2="75" stroke="rgba(128,128,128,0.18)" strokeDasharray="3 4" />
                        <line x1="36" y1="120" x2="500" y2="120" stroke="rgba(128,128,128,0.18)" strokeDasharray="3 4" />
                        <text x="8" y="34" fontSize="10" fill="#71717a" fontFamily="monospace">112°</text>
                        <text x="8" y="79" fontSize="10" fill="#71717a" fontFamily="monospace">99°</text>
                        <text x="8" y="124" fontSize="10" fill="#71717a" fontFamily="monospace">86°</text>
                        <polyline fill="none" stroke="#0071e3" strokeWidth="2.6" points={polyPoints} />
                        <line x1={markerX} y1="14" x2={markerX} y2="136" stroke="#f59e0b" strokeWidth="1.5" strokeDasharray="3 3" />
                        <circle cx={markerX} cy={markerY} r="5.5" fill="#14b8a6" stroke="#fff" strokeWidth="1.8" />
                      </svg>
                      <div>
                        <input
                          type="range"
                          min={0}
                          max={SAMPLE_FRAMES.length - 1}
                          step={1}
                          value={frameIdx}
                          onChange={(e) => setFrameIdx(Number(e.target.value))}
                          className="lab-slider-theme"
                          aria-label="Scrub video frame"
                        />
                      </div>
                      <div className="flex flex-wrap gap-2 text-xs">
                        {[
                          locale === "zh" ? "亮暗液滴自动识别" : "Auto polarity",
                          locale === "zh" ? "反光基板上沿定位" : "Reflective top-edge",
                          locale === "zh" ? "0.1 px 手动微调" : "0.1 px nudge",
                          locale === "zh" ? "原片 AVI 直读（≤1 GB）" : "Direct AVI (≤1 GB)",
                        ].map((tag) => (
                          <span key={tag} className="px-2.5 py-1 rounded-lg bg-zinc-100 dark:bg-white/[0.06] text-zinc-700 dark:text-zinc-300 font-medium">
                            {tag}
                          </span>
                        ))}
                      </div>
                    </div>

                    <div className="lg:col-span-5 rounded-2xl bg-white dark:bg-black/45 border border-black/[0.06] dark:border-white/[0.08] p-6 flex flex-col justify-between">
                      <div>
                        <div className="flex items-center justify-between mb-3">
                          <span className="text-sm font-semibold text-zinc-900 dark:text-white">
                            {locale === "zh" ? "Studio 实时联动读数" : "Studio Live Readout"}
                          </span>
                          <span className="inline-flex items-center gap-1.5 text-xs text-emerald-600 dark:text-emerald-300 font-medium">
                            <span className="w-2 h-2 rounded-full bg-emerald-500" />
                            t = {((frameIdx * 25) / 40).toFixed(2)}s
                          </span>
                        </div>
                        <div className="text-[48px] font-bold tracking-[-0.04em] platinum-accent-gradient leading-[1.12] font-mono tabular-nums">
                          {curAngle.toFixed(1)}°
                        </div>
                        <div className="grid grid-cols-2 gap-4 mt-5 pt-4 border-t border-black/[0.06] dark:border-white/[0.08]">
                          <div>
                            <div className="text-xs text-zinc-500 dark:text-zinc-400">{locale === "zh" ? "左接触角" : "Left θ"}</div>
                            <div className="text-xl font-semibold font-mono text-zinc-900 dark:text-white mt-0.5 tabular-nums">
                              {leftAngle.toFixed(1)}°
                            </div>
                          </div>
                          <div className="border-l border-black/[0.06] dark:border-white/[0.08] pl-4">
                            <div className="text-xs text-zinc-500 dark:text-zinc-400">{locale === "zh" ? "右接触角" : "Right θ"}</div>
                            <div className="text-xl font-semibold font-mono text-zinc-900 dark:text-white mt-0.5 tabular-nums">
                              {rightAngle.toFixed(1)}°
                            </div>
                          </div>
                        </div>
                      </div>

                      <div className="mt-6 space-y-2.5 text-xs text-zinc-600 dark:text-zinc-400">
                        <div className="flex items-center gap-2">
                          <Play className="w-3.5 h-3.5 text-optical shrink-0" />
                          <span>{locale === "zh" ? "时间平滑：关闭 / 5 / 9 / 15 帧（缺测自动断开）" : "Smoothing: Off / 5 / 9 / 15 frames"}</span>
                        </div>
                        <div className="flex items-center gap-2">
                          <FileSpreadsheet className="w-3.5 h-3.5 text-teal-600 dark:text-teal-400 shrink-0" />
                          <span>{locale === "zh" ? "一键导出：测量 CSV · 原分辨率 PNG · 完整 JSON" : "Export: Frame CSV · Full-res PNG · JSON"}</span>
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {active === "classic" && (
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                    <div className="lg:col-span-7 grid grid-cols-2 gap-3.5">
                      {[
                        { n: "①", zh: "超分 / 液滴定位", en: "SR & Drop ROI", detail: "IBP / FSRCNN · bbox" },
                        { n: "②", zh: "基线证据图", en: "Baseline Evidence", detail: "6 detectors + RANSAC" },
                        { n: "③", zh: "边缘与接触带", en: "Edge & Contact Band", detail: "6 ops × 3 thresholds" },
                        { n: "④", zh: "多模型曲线对比", en: "Multi-Model Overlay", detail: "9 models + extensions" },
                      ].map((b) => (
                        <div key={b.n} className="rounded-2xl bg-white dark:bg-black/45 border border-black/[0.06] dark:border-white/[0.08] p-4">
                          <div className="text-[11px] font-mono font-bold text-optical mb-1">{b.n} STAGE</div>
                          <div className="text-sm font-semibold text-zinc-900 dark:text-white">{locale === "zh" ? b.zh : b.en}</div>
                          <div className="text-xs text-zinc-500 dark:text-zinc-400 mt-1 font-mono">{b.detail}</div>
                          <div className="mt-3 h-14 rounded-lg bg-zinc-900 flex items-center justify-center">
                            <div className="w-14 h-7 rounded-t-full border-2 border-zinc-300/80 border-b-[#0071e3]" />
                          </div>
                        </div>
                      ))}
                    </div>
                    <div className="lg:col-span-5 rounded-2xl bg-white dark:bg-black/45 border border-black/[0.06] dark:border-white/[0.08] p-6 flex flex-col justify-between">
                      <div>
                        <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-optical/10 text-optical text-xs font-medium mb-3">
                          <Puzzle className="w-3.5 h-3.5" />
                          {locale === "zh" ? "热重载 Python 插件宿主" : "Hot-Reload Plugin Host"}
                        </div>
                        <h3 className="text-xl font-semibold text-zinc-900 dark:text-white mb-2">
                          {locale === "zh" ? "无需重新打包，即刻扩展新算法" : "Add algorithms with zero rebuild."}
                        </h3>
                        <p className="text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
                          {locale === "zh"
                            ? "把自定义 .py 放进 extensions/ 目录并点击“重载扩展”即可接入，单扩展出错完全隔离。"
                            : "Drop any .py module into extensions/ and reload — isolated per plugin."}
                        </p>
                      </div>
                      <div className="mt-5 grid grid-cols-2 gap-2 text-xs font-mono text-zinc-800 dark:text-zinc-200">
                        {["register_baseline()", "register_edge()", "register_angle()", "register_export()"].map((fn) => (
                          <div key={fn} className="p-2.5 rounded-lg bg-zinc-100 dark:bg-black border border-black/[0.06] dark:border-white/[0.08]">
                            {fn}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {active === "science" && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                    {[
                      { api: "/api/science/pendant", zh: "悬滴法界面张力", en: "Pendant Tensiometry", descZh: "轴对称 Young–Laplace 拟合 + 5 门硬拒测。", descEn: "Axisymmetric Y–L fitting with 5 hard validity gates." },
                      { api: "/api/science/sfe", zh: "表面自由能对比", en: "Surface Free Energy", descZh: "OWRK / Wu / Fowkes / van Oss–Good / Zisman 并列计算。", descEn: "Parallel 5-model calculation with spread disclosure." },
                      { api: "/api/science/uncertainty", zh: "GUM / MC 与保形区间", en: "GUM / MC & Conformal", descZh: "解析传播、蒙特卡洛抽样与保形预测区间。", descEn: "Analytical GUM, Monte Carlo, and conformal intervals." },
                      { api: "/api/science/dynamics/*", zh: "振荡流变与滑落风险", en: "Oscillation & Dynamics", descZh: "相位滞后模量拟合、Furmidge 阻力与采样风险。", descEn: "Phase-lag modulus, Furmidge drag, and hazard audits." },
                    ].map((m) => (
                      <div key={m.api} className="rounded-2xl bg-white dark:bg-black/45 border border-black/[0.06] dark:border-white/[0.08] p-5">
                        <div className="text-[11px] font-mono text-optical bg-optical/10 inline-block px-2 py-0.5 rounded mb-3">
                          {m.api}
                        </div>
                        <h3 className="text-base font-semibold text-zinc-900 dark:text-white mb-1.5">
                          {locale === "zh" ? m.zh : m.en}
                        </h3>
                        <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
                          {locale === "zh" ? m.descZh : m.descEn}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </motion.div>
            </AnimatePresence>
          </div>
        </div>
      </div>
    </section>
  );
}
