"use client";

import React from "react";
import { motion } from "framer-motion";
import { ArrowDown, Cpu, ShieldCheck, Zap, Code2, HardDrive } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { SectionHeader } from "./SectionHeader";

function SpotlightCard({
  children,
  className = "",
  delay = 0,
}: {
  children: React.ReactNode;
  className?: string;
  delay?: number;
}) {
  const onMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    e.currentTarget.style.setProperty("--mx", `${e.clientX - rect.left}px`);
    e.currentTarget.style.setProperty("--my", `${e.clientY - rect.top}px`);
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 24 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.18 }}
      transition={{ duration: 0.56, delay, ease: [0.22, 1, 0.36, 1] }}
      onMouseMove={onMove}
      className={`bento-card rounded-[28px] p-6 sm:p-8 ${className}`}
    >
      {children}
    </motion.div>
  );
}

export function BentoShowcase() {
  const { locale } = useLocale();

  return (
    <section
      id="bento"
      className="relative py-24 sm:py-32 bg-[#f5f5f7] dark:bg-[#09090b] border-t border-black/[0.06] dark:border-white/[0.06] transition-colors duration-300"
    >
      <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
        <SectionHeader
          eyebrow="HIGHLIGHTS"
          align="center"
          title={
            locale === "zh"
              ? "极客克制，科研级爆发。"
              : "Built like an instrument. Proven like a paper."
          }
          subtitle={
            locale === "zh"
              ? "移动光标掠过卡片，浏览 AngleDrop 1.3.1 的核心工程指标与科学承诺。"
              : "Hover across each card to inspect the engineering core behind AngleDrop 1.3.1."
          }
          className="mb-14 sm:mb-16"
        />

        <div className="grid grid-cols-1 md:grid-cols-6 gap-4 sm:gap-5">
          {/* 超大卡 0.02° */}
          <SpotlightCard className="md:col-span-4 md:row-span-2 flex flex-col justify-between min-h-[340px]">
            <div>
              <div className="inline-flex items-center gap-2 text-xs font-mono text-zinc-500 dark:text-zinc-400 mb-4">
                <Zap className="w-4 h-4 text-optical dark:text-white" />
                <span>{locale === "zh" ? "亚像素拟合理论极限" : "Sub-Pixel Fitting Ceiling"}</span>
              </div>
              <div className="text-[64px] sm:text-[96px] font-bold font-mono tracking-[-0.055em] leading-[1.12] platinum-accent-gradient">
                0.02°
              </div>
              <p className="mt-4 text-base sm:text-lg text-zinc-700 dark:text-zinc-300 max-w-lg leading-[1.68]">
                {locale === "zh"
                  ? "解析球冠 30–150° 合成真值平均误差仅 0.02°（最大 0.08°）；真实清晰实验图 hist_5（历史诊断回放）组 MAE 0.66°。"
                  : "0.02° mean error (0.08° max) on analytic 30–150° spherical caps; 0.66° group MAE on clear real replay set hist_5."}
              </p>
            </div>

            <div className="mt-8 pt-6 border-t border-black/[0.06] dark:border-white/[0.08]">
              <svg viewBox="0 0 600 90" className="w-full h-auto overflow-visible">
                <defs>
                  <linearGradient id="bentoLineDual" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stopColor="#0071e3" stopOpacity="0.35" />
                    <stop offset="100%" stopColor="#14b8a6" stopOpacity="1" />
                  </linearGradient>
                </defs>
                <line x1="0" y1="74" x2="600" y2="74" stroke="rgba(128,128,128,0.2)" strokeDasharray="4 4" />
                <path
                  d="M0,12 C110,16 180,42 290,58 C400,70 500,72 600,73"
                  fill="none"
                  stroke="url(#bentoLineDual)"
                  strokeWidth="2.8"
                />
                <circle cx="600" cy="73" r="4.5" fill="#14b8a6" />
                <text x="4" y="88" fontSize="10" fill="#71717a" fontFamily="monospace">
                  {locale === "zh"
                    ? "口径：合成真值 · 0.1° 为研发目标未经过标样验收"
                    : "Note: Synth GT · 0.1° R&D target pending certified standards"}
                </text>
              </svg>
            </div>
          </SpotlightCard>

          {/* 77.8 MB */}
          <SpotlightCard delay={0.05} className="md:col-span-2 flex flex-col justify-between min-h-[210px]">
            <div>
              <HardDrive className="w-5 h-5 text-zinc-700 dark:text-zinc-300 mb-3" />
              <div className="text-[42px] sm:text-[48px] font-bold font-mono tracking-[-0.04em] apple-headline-gradient leading-[1.12]">
                77.8<span className="text-xl text-zinc-500 ml-1">MB</span>
              </div>
              <p className="mt-2.5 text-xs sm:text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
                {locale === "zh"
                  ? "Windows 单文件 EXE，零 Python / 零联网 / 仅监听 127.0.0.1。"
                  : "Single-file Win x64 EXE. Zero Python, zero cloud, loopback only."}
              </p>
            </div>
            <div className="mt-4 flex flex-wrap gap-1.5 text-[10.5px] font-mono">
              <span className="px-2 py-0.5 rounded-md bg-black/[0.05] dark:bg-white/[0.06] text-zinc-800 dark:text-zinc-200">
                0 PyTorch
              </span>
              <span className="px-2 py-0.5 rounded-md bg-black/[0.05] dark:bg-white/[0.06] text-zinc-800 dark:text-zinc-200">
                413 Tests
              </span>
            </div>
          </SpotlightCard>

          {/* 5 Gates */}
          <SpotlightCard delay={0.1} className="md:col-span-2 flex flex-col justify-between min-h-[210px]">
            <div>
              <ShieldCheck className="w-5 h-5 text-teal-600 dark:text-teal-400 mb-3" />
              <div className="text-[36px] sm:text-[42px] font-bold font-mono tracking-[-0.04em] text-zinc-900 dark:text-white leading-none">
                5 Gates
              </div>
              <p className="mt-2.5 text-xs sm:text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
                {locale === "zh"
                  ? "任一物理门控越界时，γ 与不确定度强制返回 None。"
                  : "Any failed hard gate forces γ and uncertainty to None."}
              </p>
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-1.5">
              {["Bo", "Wo", "P_s", "Runs", "Asym"].map((g, i) => (
                <span
                  key={g}
                  className={`px-2 py-0.5 rounded text-[10px] font-mono font-semibold border ${
                    i < 4
                      ? "bg-teal-500/10 border-teal-500/30 text-teal-700 dark:text-teal-300"
                      : "bg-amber-500/10 border-amber-500/30 text-amber-700 dark:text-amber-300"
                  }`}
                >
                  {g}
                </span>
              ))}
            </div>
          </SpotlightCard>

          {/* IBP */}
          <SpotlightCard delay={0.05} className="md:col-span-3">
            <div className="text-xs font-mono text-amber-600 dark:text-amber-400 mb-2">
              {locale === "zh" ? "超分回退修复实测" : "SR Fallback Rescue"}
            </div>
            <div className="flex items-baseline gap-3 font-mono">
              <span className="text-3xl sm:text-4xl font-bold text-zinc-400 dark:text-zinc-500 line-through">
                174.0°
              </span>
              <span className="text-zinc-400 dark:text-zinc-600 text-xl">→</span>
              <span className="text-3xl sm:text-4xl font-bold text-zinc-900 dark:text-white">89.1°</span>
            </div>
            <p className="mt-2.5 text-xs sm:text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
              {locale === "zh"
                ? "用双三次 + 8 次 IBP 迭代反投影取代破坏灰度极性的 detailEnhance，彻底告别掩码溢出。"
                : "Replacing detailEnhance with bicubic + 8-iter IBP preserved polarity and fixed mask overflow."}
            </p>
          </SpotlightCard>

          {/* FPN-1M */}
          <SpotlightCard delay={0.1} className="md:col-span-3">
            <div className="flex items-center justify-between mb-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-mono text-zinc-700 dark:text-zinc-300">
                <Cpu className="w-4 h-4" />
                DropLocator-FPN-1M (B580)
              </span>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-red-500/15 border border-red-500/30 text-red-700 dark:text-red-300">
                Prod NO-GO
              </span>
            </div>
            <div className="text-3xl sm:text-4xl font-bold font-mono text-zinc-900 dark:text-white">
              1.25 <span className="text-base font-normal text-zinc-500 dark:text-zinc-400">ms fwd p95 (24T)</span>
            </div>
            <p className="mt-2.5 text-xs sm:text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
              {locale === "zh"
                ? "8 算子白名单 / 4.05 MB；单线程 fwd 5.04 ms、e2e 8.75 ms。未过实拍盲测前保持默认纯物理。"
                : "8-op whitelist / 4.05 MB (1T fwd 5.04 ms / e2e 8.75 ms). Withheld until blind real validation."}
            </p>
          </SpotlightCard>

          {/* Plugin */}
          <SpotlightCard delay={0.12} className="md:col-span-6 flex flex-col md:flex-row md:items-center justify-between gap-6">
            <div className="max-w-xl">
              <div className="inline-flex items-center gap-1.5 text-xs font-mono text-zinc-600 dark:text-zinc-300 mb-2">
                <Code2 className="w-4 h-4 text-teal-600 dark:text-teal-400" />
                {locale === "zh" ? "热重载插件宿主" : "Hot-Reload Plugin Host"}
              </div>
              <h3 className="text-2xl sm:text-3xl font-bold text-zinc-900 dark:text-white tracking-[-0.025em]">
                {locale === "zh"
                  ? "10 行 Python，无需重打包即可扩展算法。"
                  : "10 lines of Python. Zero rebuild."}
              </h3>
              <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
                {locale === "zh"
                  ? "把自定义 .py 丢进 extensions/，点击“重载扩展”立刻生效；单插件异常完全隔离。"
                  : "Drop a .py file in extensions/ and click Reload. Per-plugin sandbox keeps the workbench bulletproof."}
              </p>
            </div>
            <div className="flex flex-wrap gap-2 font-mono text-xs shrink-0">
              {["register_baseline()", "register_edge()", "register_angle()", "register_export()"].map((fn) => (
                <span
                  key={fn}
                  className="px-3 py-1.5 rounded-xl bg-zinc-100 dark:bg-black/70 border border-black/[0.08] dark:border-white/10 text-zinc-800 dark:text-zinc-200"
                >
                  {fn}
                </span>
              ))}
            </div>
          </SpotlightCard>
        </div>

        <div className="mt-24 pt-14 border-t border-black/[0.07] dark:border-white/[0.08] flex flex-col items-center text-center">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-white dark:bg-white/[0.05] border border-black/[0.08] dark:border-white/10 text-[11px] font-mono text-zinc-700 dark:text-zinc-300 mb-4 tracking-wider">
            <span className="w-1.5 h-1.5 rounded-full bg-teal-500" />
            <span>END OF SHOWCASE · TECHNICAL DEEP-DIVE</span>
          </div>
          <h3 className="text-[26px] sm:text-[40px] font-bold tracking-[-0.03em] leading-[1.18] apple-headline-gradient">
            {locale === "zh" ? "技术详情页 · 亲手上手全部实时引擎" : "Technical Deep-Dive & Live Instruments"}
          </h3>
          <a
            href="#tech-specs"
            className="mt-6 inline-flex items-center gap-2 h-11 px-6 rounded-full bg-zinc-900 text-white dark:bg-white dark:text-black text-sm font-semibold hover:opacity-90 transition-opacity"
          >
            <span>{locale === "zh" ? "进入交互仪控台" : "Open Goniometer Terminal"}</span>
            <ArrowDown className="w-4 h-4" />
          </a>
        </div>
      </div>
    </section>
  );
}
