"use client";

import React, { useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ScanSearch, Minus, Sparkles, GitCompare, GripVertical } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { FIT_MODELS } from "@/data/content";
import { SectionHeader } from "./SectionHeader";

type StepId = 1 | 2 | 3 | 4;

function SrWipeCompare({ locale }: { locale: "zh" | "en" }) {
  const [splitPct, setSplitPct] = useState(50);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef(false);

  const updateSplit = (clientX: number) => {
    const el = boxRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    setSplitPct(Math.max(10, Math.min(90, ((clientX - rect.left) / Math.max(rect.width, 1)) * 100)));
  };

  return (
    <div className="space-y-3">
      {/* 顶部独立安全标签栏（永不裁切、永不与手柄或液滴重叠） */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-teal-500/15 border border-teal-500/30 text-teal-700 dark:text-teal-300 font-semibold">
          <span className="w-1.5 h-1.5 rounded-full bg-teal-500" />
          Cubic + IBP ×8 · 89.1° (PASS)
        </span>
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-red-500/15 border border-red-500/30 text-red-700 dark:text-red-300 font-semibold">
          <span className="w-1.5 h-1.5 rounded-full bg-red-500" />
          detailEnhance · 174.0° (FAIL)
        </span>
      </div>

      {/* 纯几何对比画布（使用 meet 缩放，绝不裁切任何边缘） */}
      <div
        ref={boxRef}
        className="relative rounded-2xl bg-[#09090b] border border-black/10 dark:border-white/[0.10] overflow-hidden select-none cursor-ew-resize touch-none aspect-[16/8] min-h-[220px]"
        onPointerDown={(e) => {
          dragRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          updateSplit(e.clientX);
        }}
        onPointerMove={(e) => {
          if (dragRef.current) updateSplit(e.clientX);
        }}
        onPointerUp={() => { dragRef.current = false; }}
        onPointerCancel={() => { dragRef.current = false; }}
      >
        <div className="absolute inset-0">
          <svg viewBox="0 0 560 280" className="w-full h-full" preserveAspectRatio="xMidYMid meet">
            <rect x="0" y="0" width="560" height="280" fill="#09090b" />
            <rect x="0" y="210" width="560" height="70" fill="#18181b" />
            <line x1="0" y1="210" x2="560" y2="210" stroke="rgba(255,255,255,0.22)" strokeWidth="1.5" />
            <path d="M 185 210 A 95 95 0 0 1 375 210 Z" fill="rgba(255,59,48,0.18)" stroke="#ff453a" strokeWidth="2.5" />
            <rect x="52" y="198" width="456" height="24" rx="6" fill="rgba(255,59,48,0.28)" stroke="#ff453a" strokeDasharray="5 4" />
            <line x1="185" y1="210" x2="108" y2="201" stroke="#f59e0b" strokeWidth="3.2" />
            <line x1="375" y1="210" x2="452" y2="201" stroke="#f59e0b" strokeWidth="3.2" />
          </svg>
        </div>
        <div className="absolute inset-0" style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}>
          <svg viewBox="0 0 560 280" className="w-full h-full" preserveAspectRatio="xMidYMid meet">
            <defs>
              <radialGradient id="ibpDropDual" cx="42%" cy="35%" r="65%">
                <stop offset="0%" stopColor="rgba(255,255,255,0.45)" />
                <stop offset="55%" stopColor="rgba(161,161,170,0.22)" />
                <stop offset="100%" stopColor="rgba(45,212,191,0.12)" />
              </radialGradient>
            </defs>
            <rect x="0" y="0" width="560" height="280" fill="#09090b" />
            <rect x="0" y="210" width="560" height="70" fill="#18181b" />
            <line x1="0" y1="210" x2="560" y2="210" stroke="#ffffff" strokeWidth="1.5" opacity="0.45" />
            <path d="M 185 210 A 95 95 0 0 1 375 210 Z" fill="url(#ibpDropDual)" stroke="#f4f4f5" strokeWidth="2.5" />
            <line x1="185" y1="210" x2="186" y2="128" stroke="#2dd4bf" strokeWidth="3.2" />
            <line x1="375" y1="210" x2="374" y2="128" stroke="#2dd4bf" strokeWidth="3.2" />
            <circle cx="185" cy="210" r="5" fill="#2dd4bf" stroke="#000" strokeWidth="1.5" />
            <circle cx="375" cy="210" r="5" fill="#2dd4bf" stroke="#000" strokeWidth="1.5" />
          </svg>
        </div>
        {/* 玻璃分屏手柄 */}
        <div className="absolute inset-y-0 w-px bg-white/80 pointer-events-none" style={{ left: `${splitPct}%` }}>
          <div className="absolute top-[40%] -translate-y-1/2 -translate-x-1/2 w-8 h-11 rounded-full bg-white text-black shadow-[0_0_24px_rgba(255,255,255,0.45)] flex items-center justify-center">
            <GripVertical className="w-4 h-4" />
          </div>
        </div>
      </div>

      {/* 底部独立安全说明栏（与画布完全分离，零遮挡） */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px] font-mono text-zinc-500 dark:text-zinc-400 px-1">
        <span>{locale === "zh" ? "左：灰度保真 · 掩码干净（理论 90.0°）" : "Left: Histogram preserved · Clean mask"}</span>
        <span className="text-zinc-700 dark:text-zinc-300 font-medium">
          {locale === "zh" ? "← 左右拖动擦除 →" : "← Drag to wipe →"}
        </span>
        <span>{locale === "zh" ? "右：掩码溢出 → 切线贴平" : "Right: Mask overflow → flat tangent"}</span>
      </div>
    </div>
  );
}

export function PipelineSection() {
  const { locale } = useLocale();
  const [step, setStep] = useState<StepId>(1);

  const steps = [
    { id: 1 as StepId, icon: ScanSearch, titleZh: "超分与预处理", titleEn: "SR & Pre-process", subZh: "IBP / FSRCNN · 自动极性", subEn: "IBP / FSRCNN · Auto Polarity" },
    { id: 2 as StepId, icon: Minus, titleZh: "台面基线识别", titleEn: "Baseline Detection", subZh: "6 种算法 · 17 帧锁线", subEn: "6 Methods · 17-Frame Lock" },
    { id: 3 as StepId, icon: Sparkles, titleZh: "接触线与接触点", titleEn: "Contact Line & Points", subZh: "6×3 边缘 · 无 abs 符号", subEn: "6×3 Edges · Signed atan2" },
    { id: 4 as StepId, icon: GitCompare, titleZh: "9 种轮廓拟合", titleEn: "9 Fit Models", subZh: "Y–L / 圆 / 椭圆 / 样条", subEn: "Y–L / Circle / Ellipse / Spline" },
  ];

  return (
    <section
      id="pipeline"
      className="py-20 sm:py-28 bg-[#f5f5f7] dark:bg-black border-t border-black/[0.06] dark:border-white/[0.06] transition-colors duration-300"
    >
      <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
        <SectionHeader
          eyebrow={locale === "zh" ? "TECH SPEC 03 · 四步透明流水线" : "TECH SPEC 03 · 4-STEP PIPELINE"}
          title={
            locale === "zh"
              ? "拒绝黑盒，每一步中间证据清晰可见"
              : "No black boxes. Every intermediate artifact is inspectable."
          }
          className="mb-10"
        />

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 mb-6" role="tablist">
          {steps.map((s) => {
            const Icon = s.icon;
            const active = step === s.id;
            return (
              <button
                key={s.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setStep(s.id)}
                className="relative text-left rounded-2xl p-4 border border-black/[0.07] dark:border-white/[0.08] bg-white dark:bg-titanium/70 hover:border-black/20 dark:hover:border-white/20 transition-colors overflow-hidden"
              >
                {active && (
                  <motion.div
                    layoutId="pipelineActiveBg"
                    transition={{ type: "spring", stiffness: 380, damping: 32 }}
                    className="absolute inset-0 bg-zinc-900/[0.05] dark:bg-white/[0.08] border border-zinc-900/20 dark:border-white/25 rounded-2xl"
                  />
                )}
                <div className="relative z-10">
                  <div className="flex items-center justify-between mb-2">
                    <span
                      className={`inline-flex items-center justify-center w-7 h-7 rounded-lg text-xs font-mono font-bold ${
                        active
                          ? "bg-zinc-900 text-white dark:bg-white dark:text-black"
                          : "bg-black/[0.05] dark:bg-white/[0.08] text-zinc-500 dark:text-zinc-400"
                      }`}
                    >
                      0{s.id}
                    </span>
                    <Icon className={`w-4 h-4 ${active ? "text-zinc-900 dark:text-white" : "text-zinc-400"}`} />
                  </div>
                  <div className="text-[15px] font-semibold text-zinc-900 dark:text-white">
                    {locale === "zh" ? s.titleZh : s.titleEn}
                  </div>
                  <div className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
                    {locale === "zh" ? s.subZh : s.subEn}
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        <div className="rounded-[24px] bg-white dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] shadow-instrument-lg dark:shadow-instrument-lg-dark p-6 sm:p-8 overflow-hidden">
          <AnimatePresence mode="wait">
            <motion.div
              key={`${step}-${locale}`}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.24 }}
            >
              {step === 1 && (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
                  <div className="lg:col-span-5 space-y-4">
                    <h3 className="text-2xl font-bold text-zinc-900 dark:text-white tracking-[-0.02em]">
                      {locale === "zh"
                        ? "拖动玻璃幕布，直击超分翻车现场"
                        : "Drag the curtain: IBP vs. legacy sharpening"}
                    </h3>
                    <p className="text-[14.5px] leading-[1.7] text-zinc-600 dark:text-zinc-400">
                      {locale === "zh"
                        ? "早期 detailEnhance + 反锐化破坏局部灰度极性，导致 90° 标准液滴掩码溢出到台面（174.0°）。切换为双三次 + 8 次 IBP 迭代反投影后，灰度分布保真，精度回归 89.1°。"
                        : "Legacy detailEnhance distorted local histograms and overflowed a 90° synthetic mask onto the substrate (174.0°). Bicubic + 8-iter IBP restored 89.1°."}
                    </p>
                    <div className="grid grid-cols-3 gap-2 font-mono text-xs pt-2">
                      <div className="rounded-xl bg-zinc-50 dark:bg-black/50 border border-black/[0.06] dark:border-white/[0.08] p-3">
                        <div className="text-zinc-500">Legacy</div>
                        <div className="text-red-500 font-bold text-base mt-0.5">174.0°</div>
                      </div>
                      <div className="rounded-xl bg-zinc-50 dark:bg-black/50 border border-black/[0.06] dark:border-white/[0.08] p-3">
                        <div className="text-zinc-500">Bicubic</div>
                        <div className="text-zinc-800 dark:text-zinc-200 font-bold text-base mt-0.5">88.8°</div>
                      </div>
                      <div className="rounded-xl bg-zinc-50 dark:bg-black/50 border border-black/[0.06] dark:border-white/[0.08] p-3">
                        <div className="text-zinc-500">IBP ×8</div>
                        <div className="text-teal-600 dark:text-teal-300 font-bold text-base mt-0.5">89.1°</div>
                      </div>
                    </div>
                  </div>
                  <div className="lg:col-span-7">
                    <SrWipeCompare locale={locale} />
                  </div>
                </div>
              )}

              {step === 2 && (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
                  <div className="lg:col-span-5 space-y-3">
                    <h3 className="text-2xl font-bold text-zinc-900 dark:text-white">
                      {locale === "zh" ? "6 种基线算法 + 固定机位锁线" : "6 Baseline Algorithms + 17-Frame Lock"}
                    </h3>
                    <p className="text-[14.5px] leading-[1.7] text-zinc-600 dark:text-zinc-400">
                      {locale === "zh"
                        ? "优先识别反光基板上沿（与空气交界），在视频模式下均匀抽检最多 17 帧锁定同一基线，并支持 0.1 px 手动微调。"
                        : "Prioritizes the upper substrate edge and locks one baseline across up to 17 sampled video frames with 0.1 px manual nudges."}
                    </p>
                  </div>
                  <div className="lg:col-span-7 grid grid-cols-2 sm:grid-cols-3 gap-3">
                    {[
                      { name: locale === "zh" ? "梯度行剖面" : "Gradient Profile", desc: "Row-wise peak gradient" },
                      { name: "Hough Transform", desc: locale === "zh" ? "直线投票检测" : "Line voting detector" },
                      { name: "Otsu Threshold", desc: locale === "zh" ? "亮背景结束行" : "Bright-bg cutoff row" },
                      { name: locale === "zh" ? "稳健拟合" : "Robust Fit", desc: "IRLS / Huber weighting" },
                      { name: "RANSAC", desc: locale === "zh" ? "抗离群点噪声" : "Outlier-resistant" },
                      { name: "PCA", desc: locale === "zh" ? "主方向特征向量" : "Principal axis fit" },
                    ].map((m) => (
                      <div key={m.name} className="rounded-xl border border-black/[0.07] dark:border-white/[0.08] bg-zinc-50 dark:bg-black/50 p-4">
                        <div className="text-sm font-semibold text-zinc-900 dark:text-white">{m.name}</div>
                        <div className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">{m.desc}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {step === 3 && (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
                  <div className="lg:col-span-6 space-y-3">
                    <h3 className="text-2xl font-bold text-zinc-900 dark:text-white">
                      {locale === "zh" ? "6×3 边缘检测矩阵与无 abs 符号约定" : "6×3 Edge Ops & Signed atan2"}
                    </h3>
                    <p className="text-[14.5px] leading-[1.7] text-zinc-600 dark:text-zinc-400">
                      {locale === "zh"
                        ? "Sobel / Canny / Laplacian / Scharr 等 6 种算子 × 3 档阈值提取亚像素轮廓带。切线角全程不取 abs，确保亲水到超疏水连续无翻转。"
                        : "6 operators × 3 thresholds extract sub-pixel edges. Signed atan2 preserves continuity from hydrophilic to superhydrophobic angles."}
                    </p>
                  </div>
                  <div className="lg:col-span-6">
                    <div className="rounded-2xl bg-[#0b0b0e] p-6 font-mono text-sm border border-white/[0.09] space-y-2.5">
                      <div className="text-[11px] uppercase tracking-wider text-zinc-500">
                        {locale === "zh" ? "向上切向量 (t_r, t_z), t_z > 0" : "Upward tangent (t_r, t_z), t_z > 0"}
                      </div>
                      <div className="text-teal-300 text-base">θ_left  = atan2(t_z,  t_r)</div>
                      <div className="text-amber-300 text-base">θ_right = atan2(t_z, -t_r)</div>
                      <div className="h-px bg-white/10 my-2" />
                      <div className="text-xs text-zinc-400">
                        {locale === "zh"
                          ? "※ Classic → Drop-3D 桥接强制执行 r_centered = r - ctx['r_apex']。"
                          : "※ Classic → Drop-3D enforces r_centered = r - ctx['r_apex']."}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {step === 4 && (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
                  {FIT_MODELS.map((m) => (
                    <div
                      key={m.key}
                      className="rounded-xl border border-black/[0.07] dark:border-white/[0.08] bg-zinc-50 dark:bg-black/50 p-4 hover:border-optical/40 transition-colors"
                    >
                      <div className="flex items-center justify-between gap-2 mb-1.5">
                        <span className="text-sm font-semibold text-zinc-900 dark:text-white">
                          {locale === "zh" ? m.nameZh : m.nameEn}
                        </span>
                        <span className="px-2 py-0.5 rounded-md text-[10px] font-medium bg-black/[0.06] dark:bg-white/[0.08] text-zinc-700 dark:text-zinc-300 shrink-0">
                          {locale === "zh" ? m.bestForZh : m.bestForEn}
                        </span>
                      </div>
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
    </section>
  );
}
