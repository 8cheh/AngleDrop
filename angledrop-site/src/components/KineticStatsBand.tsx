"use client";

import React, { useEffect, useRef, useState } from "react";
import { useInView } from "framer-motion";
import { useLocale } from "@/lib/i18n";

function AnimatedNumber({
  target,
  decimals = 0,
  suffix = "",
}: {
  target: number;
  decimals?: number;
  suffix?: string;
}) {
  const ref = useRef<HTMLSpanElement | null>(null);
  const inView = useInView(ref, { once: true, amount: 0.45 });
  const [val, setVal] = useState(0);

  useEffect(() => {
    if (!inView) return;
    const duration = 1200;
    const start = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      // easeOutExpo
      const eased = t === 1 ? 1 : 1 - Math.pow(2, -10 * t);
      setVal(target * eased);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [inView, target]);

  return (
    <span ref={ref} className="tabular-nums">
      {val.toFixed(decimals)}
      {suffix}
    </span>
  );
}

const FORMULA_CHIPS = [
  "dr/ds = cos(φ)",
  "dz/ds = sin(φ)",
  "dφ/ds = 2 + σ·Bo·z − sin(φ)/r",
  "θ_left = atan2(t_z, t_r)",
  "θ_right = atan2(t_z, −t_r)",
  "Bo ∈ [0.02, 0.60]",
  "Wo ≥ 0.10",
  "P_s ≥ 0.15",
  "OWRK · Wu · Fowkes · van Oss · Zisman",
  "GUM + Monte Carlo + Conformal",
  "127.0.0.1 LOOPBACK ONLY",
  "ZERO PYTORCH RUNTIME",
];

export function KineticStatsBand() {
  const { locale } = useLocale();

  const stats = [
    {
      num: 0.02,
      dec: 2,
      suffix: "°",
      labelZh: "解析球冠合成极限",
      labelEn: "Analytic cap ceiling",
      subZh: "合成真值 · max 0.08°",
      subEn: "Synth GT · max 0.08°",
    },
    {
      num: 0.66,
      dec: 2,
      suffix: "°",
      labelZh: "hist_5 清晰实验回放",
      labelEn: "hist_5 clear replay",
      subZh: "历史诊断回放 · 非盲测",
      subEn: "Diagnostic replay · not blind",
    },
    {
      num: 77.8,
      dec: 1,
      suffix: " MB",
      labelZh: "单文件 Windows EXE",
      labelEn: "Single-file Win EXE",
      subZh: "零 Python · 完全离线",
      subEn: "Zero Python · 100% offline",
    },
    {
      num: 413,
      dec: 0,
      suffix: "",
      labelZh: "自动化回归测试",
      labelEn: "Automated tests",
      subZh: "400 单测 + 13 集成",
      subEn: "400 unit + 13 integration",
    },
  ];

  return (
    <section className="py-16 sm:py-20 bg-white dark:bg-black border-y border-black/[0.06] dark:border-white/[0.07] overflow-hidden transition-colors duration-300">
      <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-8 lg:gap-6">
          {stats.map((s) => (
            <div key={s.labelEn} className="flex flex-col">
              <div className="text-[36px] sm:text-[50px] lg:text-[58px] font-bold font-mono tracking-[-0.045em] leading-none text-zinc-900 dark:text-white">
                <AnimatedNumber target={s.num} decimals={s.dec} suffix={s.suffix} />
              </div>
              <div className="mt-3 text-sm font-semibold text-zinc-800 dark:text-zinc-200">
                {locale === "zh" ? s.labelZh : s.labelEn}
              </div>
              <div className="mt-1 text-xs font-mono text-zinc-500 dark:text-zinc-500">
                {locale === "zh" ? s.subZh : s.subEn}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* 无限滚动物理方程与架构微标流（悬停自动暂停） */}
      <div className="mt-14 pt-6 border-t border-black/[0.06] dark:border-white/[0.06] overflow-hidden">
        <div className="marquee-track flex items-center gap-4 px-4">
          {[...FORMULA_CHIPS, ...FORMULA_CHIPS].map((chip, idx) => (
            <span
              key={`${chip}-${idx}`}
              className="px-4 py-1.5 rounded-full text-[11.5px] font-mono text-zinc-600 dark:text-zinc-400 bg-zinc-100/90 dark:bg-white/[0.04] border border-black/[0.06] dark:border-white/[0.08] whitespace-nowrap shrink-0"
            >
              {chip}
            </span>
          ))}
        </div>
      </div>
    </section>
  );
}
