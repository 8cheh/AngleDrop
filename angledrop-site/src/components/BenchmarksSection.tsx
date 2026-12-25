"use client";

import React, { useState } from "react";
import { Maximize2, X, Info } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { BENCHMARK_ROWS, type BenchmarkCategory } from "@/data/content";
import { SectionHeader } from "./SectionHeader";

const BADGE_STYLES = {
  blue: "bg-optical/15 text-optical border-optical/25",
  teal: "bg-teal-500/15 text-teal-700 dark:text-teal-300 border-teal-500/30",
  amber: "bg-amber-500/15 text-amber-800 dark:text-amber-200 border-amber-500/30",
  slate: "bg-black/[0.05] dark:bg-white/[0.08] text-zinc-700 dark:text-zinc-300 border-black/10 dark:border-white/15",
};

export function BenchmarksSection() {
  const { locale } = useLocale();
  const [filter, setFilter] = useState<BenchmarkCategory>("all");
  const [lightboxOpen, setLightboxOpen] = useState(false);

  const visibleRows =
    filter === "all" ? BENCHMARK_ROWS : BENCHMARK_ROWS.filter((r) => r.category === filter);

  const filters: { id: BenchmarkCategory; zh: string; en: string }[] = [
    { id: "all", zh: "全部基准", en: "All" },
    { id: "synthetic", zh: "合成真值", en: "Synthetic GT" },
    { id: "rescue", zh: "低质救回与 OOD", en: "Rescue & OOD" },
    { id: "real", zh: "真实对照与回放", en: "Real & Replay" },
  ];

  return (
    <section
      id="benchmarks"
      className="py-20 sm:py-28 bg-white dark:bg-black border-t border-black/[0.06] dark:border-white/[0.06] transition-colors duration-300"
    >
      <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 mb-8">
          <SectionHeader
            eyebrow={locale === "zh" ? "TECH SPEC 07 · 分层实测精度" : "TECH SPEC 07 · STRATIFIED BENCHMARKS"}
            title={
              locale === "zh"
                ? "每一组数字都标明分母、阈值与数据边界"
                : "Every metric carries its denominator, threshold, and caveat."
            }
          />

          <div className="inline-flex flex-wrap gap-1.5 bg-zinc-100 dark:bg-white/[0.05] p-1 rounded-full border border-black/[0.07] dark:border-white/[0.10] self-start">
            {filters.map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setFilter(f.id)}
                className={`px-3 py-1.5 rounded-full text-xs font-medium transition-colors ${
                  filter === f.id
                    ? "bg-zinc-900 text-white dark:bg-white dark:text-black"
                    : "text-zinc-600 dark:text-zinc-300 hover:bg-black/[0.05] dark:hover:bg-white/[0.08]"
                }`}
              >
                {locale === "zh" ? f.zh : f.en}
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-2xl bg-amber-500/[0.08] border border-amber-500/30 px-5 py-3.5 mb-6 flex items-start gap-3 text-xs sm:text-[13px] text-amber-900 dark:text-amber-100">
          <Info className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
          <p className="leading-relaxed">
            {locale === "zh"
              ? "口径披露：0.1° 为研发目标，尚未经过独立标准样品实物验收。默认生产路径保持纯物理算法（P0），实验性神经定位器 ONNX 权重未放入 DesktopApp/models/（生产 NO-GO）。oneattension-raw-01 属 historical_diagnostic_replay，非独立盲测；blind_test_14 保持封存。"
              : "Disclosure: 0.1° is an R&D target not yet certified on physical standards. The default production path remains pure physics (P0); experimental ONNX weights are withheld (prod NO-GO). oneattension-raw-01 is historical_diagnostic_replay, not a blind test; blind_test_14 remains sealed."}
          </p>
        </div>

        <div className="w-full max-w-full rounded-[24px] bg-white dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] shadow-instrument dark:shadow-none overflow-x-auto">
          <table className="w-full text-left border-collapse min-w-[760px]">
            <thead>
              <tr className="border-b border-black/[0.06] dark:border-white/[0.08] bg-zinc-50 dark:bg-black/40 text-[12px] text-zinc-500 dark:text-zinc-400">
                <th className="py-3.5 px-5 font-semibold">{locale === "zh" ? "场景 / 基准" : "Benchmark"}</th>
                <th className="py-3.5 px-3 font-semibold">{locale === "zh" ? "类别" : "Type"}</th>
                <th className="py-3.5 px-4 font-semibold">{locale === "zh" ? "实测精度 / 指标" : "Metric"}</th>
                <th className="py-3.5 px-4 font-semibold">{locale === "zh" ? "覆盖率与分布" : "Coverage & Dist."}</th>
                <th className="py-3.5 px-5 font-semibold">{locale === "zh" ? "口径说明" : "Provenance Note"}</th>
              </tr>
            </thead>
            <tbody>
              {visibleRows.map((row) => (
                <tr key={row.id} className="border-b border-black/[0.05] dark:border-white/[0.06] last:border-0 hover:bg-zinc-50/70 dark:hover:bg-white/[0.03] transition-colors">
                  <td className="py-4 px-5">
                    <div className="text-sm font-semibold text-zinc-900 dark:text-white">{row.name[locale]}</div>
                    <div className="text-[11.5px] text-zinc-500 dark:text-zinc-400 font-mono mt-0.5">{row.subtitle[locale]}</div>
                  </td>
                  <td className="py-4 px-3 whitespace-nowrap">
                    <span className={`inline-flex px-2.5 py-0.5 rounded-full text-[11px] font-medium border ${BADGE_STYLES[row.badgeTone]}`}>
                      {row.badge[locale]}
                    </span>
                  </td>
                  <td className="py-4 px-4 font-mono text-[13px] font-semibold text-zinc-900 dark:text-zinc-100 whitespace-nowrap">
                    {row.mae[locale]}
                  </td>
                  <td className="py-4 px-4 font-mono text-[12.5px] text-zinc-600 dark:text-zinc-300 whitespace-nowrap">
                    {row.coverage[locale]}
                  </td>
                  <td className="py-4 px-5 text-xs text-zinc-500 dark:text-zinc-400 leading-relaxed max-w-[320px]">
                    {row.note[locale]}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-8 rounded-[24px] bg-[#f5f5f7] dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] shadow-instrument-lg dark:shadow-instrument-lg-dark p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h3 className="text-base font-semibold text-zinc-900 dark:text-white">
                {locale === "zh" ? "AngleDrop 官方精度极限与实测表现一图总览" : "Official Accuracy Summary Sheet (2026-12-24)"}
              </h3>
              <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
                {locale === "zh" ? "点击放大查看原分辨率图表" : "Click to inspect full-resolution chart"}
              </p>
            </div>
            <button
              type="button"
              onClick={() => setLightboxOpen(true)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-white dark:bg-white/[0.08] border border-black/10 dark:border-white/10 text-xs font-medium text-zinc-900 dark:text-white hover:opacity-85 transition-opacity"
            >
              <Maximize2 className="w-3.5 h-3.5" />
              <span>{locale === "zh" ? "放大查看" : "Zoom In"}</span>
            </button>
          </div>
          <button
            type="button"
            onClick={() => setLightboxOpen(true)}
            className="block w-full rounded-xl overflow-hidden border border-black/10 dark:border-white/10 hover:border-optical/50 transition-colors focus:outline-none"
          >
            <img src="/images/accuracy-summary.png" alt="AngleDrop Accuracy Summary" className="w-full h-auto block" />
          </button>
        </div>
      </div>

      {lightboxOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/90 backdrop-blur-md flex items-center justify-center p-4"
          onClick={() => setLightboxOpen(false)}
          role="dialog"
          aria-modal="true"
        >
          <div className="relative max-w-6xl w-full max-h-[92vh] overflow-auto bg-white rounded-2xl p-2 shadow-2xl" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setLightboxOpen(false)}
              className="absolute top-4 right-4 z-10 w-9 h-9 rounded-full bg-black/80 text-white flex items-center justify-center hover:bg-black"
              aria-label={locale === "zh" ? "关闭大图" : "Close preview"}
            >
              <X className="w-4 h-4" />
            </button>
            <img src="/images/accuracy-summary.png" alt="AngleDrop Accuracy Summary" className="w-full h-auto rounded-xl" />
          </div>
        </div>
      )}
    </section>
  );
}
