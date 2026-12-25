"use client";

import React from "react";
import { Cpu, GitCommit, OctagonX, CheckCircle2, Compass } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { RESEARCH_STAGES } from "@/data/content";
import { SectionHeader } from "./SectionHeader";

export function ResearchSection() {
  const { locale } = useLocale();

  return (
    <section
      id="research"
      className="py-20 sm:py-28 bg-[#f5f5f7] dark:bg-[#09090b] border-t border-black/[0.06] dark:border-white/[0.06] transition-colors duration-300"
    >
      <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
        <SectionHeader
          eyebrow={locale === "zh" ? "TECH SPEC 08 · 开放科研与纪律" : "TECH SPEC 08 · OPEN RESEARCH"}
          title={
            locale === "zh"
              ? "敢把 NO-GO 写进首页，才是真的工程可信"
              : "Publishing our NO-GO gates alongside our breakthroughs."
          }
          subtitle={
            locale === "zh"
              ? "在本地消费级显卡 Intel Arc B580 上自建物理光学仿真与 DropLocator-FPN-1M 训练栈，严格执行预注册 AND 硬门槛与封存盲测。"
              : "Physics-optical simulator & DropLocator-FPN-1M built on Intel Arc B580 under pre-registered hard gates and sealed blind tests."
          }
          className="mb-10"
        />

        <div className="rounded-2xl bg-zinc-900 dark:bg-black text-white border border-white/[0.10] p-5 sm:p-6 mb-10 grid grid-cols-2 lg:grid-cols-4 gap-5 shadow-instrument dark:shadow-none">
          <div className="flex items-start gap-3">
            <Cpu className="w-5 h-5 text-zinc-300 shrink-0 mt-0.5" />
            <div>
              <div className="text-lg font-mono font-bold">1,012,425</div>
              <div className="text-xs text-zinc-400">
                {locale === "zh" ? "参数量 · 4.05 MB FP32 ONNX" : "Params · 4.05 MB FP32 ONNX"}
              </div>
            </div>
          </div>
          <div>
            <div className="text-lg font-mono font-bold text-teal-300">8 Ops</div>
            <div className="text-xs text-zinc-400">
              {locale === "zh" ? "OpenCV DNN 白名单算子（零 Torch）" : "OpenCV DNN whitelist (0 Torch)"}
            </div>
          </div>
          <div>
            <div className="text-lg font-mono font-bold text-emerald-300">1.25 / 5.43 ms</div>
            <div className="text-xs text-zinc-400">
              {locale === "zh" ? "24 线程 CPU: fwd p95 / e2e p95" : "24T CPU: fwd / e2e p95"}
            </div>
          </div>
          <div>
            <div className="text-lg font-mono font-bold text-amber-300">5.04 / 8.75 ms</div>
            <div className="text-xs text-zinc-400">
              {locale === "zh" ? "单线程 CPU: fwd p95 / e2e p95" : "1T CPU: fwd / e2e p95"}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {RESEARCH_STAGES.map((st) => {
            const tone =
              st.status === "frozen"
                ? "border-optical/40 bg-optical/[0.06] dark:bg-optical/10"
                : st.status === "nogo"
                  ? "border-red-500/35 bg-red-500/[0.05]"
                  : st.status === "next"
                    ? "border-teal-500/35 bg-teal-500/[0.05]"
                    : "border-black/[0.08] dark:border-white/[0.08] bg-white dark:bg-titanium";

            const pill =
              st.status === "frozen"
                ? "bg-optical text-white"
                : st.status === "nogo"
                  ? "bg-red-600 text-white"
                  : st.status === "next"
                    ? "bg-teal-600 text-white"
                    : "bg-black/[0.07] dark:bg-white/[0.10] text-zinc-700 dark:text-zinc-200";

            const Icon =
              st.status === "frozen"
                ? CheckCircle2
                : st.status === "nogo"
                  ? OctagonX
                  : st.status === "next"
                    ? Compass
                    : GitCommit;

            return (
              <div key={st.stage} className={`rounded-2xl border p-5 flex flex-col justify-between ${tone}`}>
                <div>
                  <div className="flex items-center justify-between gap-2 mb-3">
                    <div className="flex items-center gap-2">
                      <Icon className="w-4 h-4 text-zinc-700 dark:text-zinc-300" />
                      <span className="text-sm font-mono font-bold text-zinc-900 dark:text-white">{st.stage}</span>
                      <span className="text-[11px] font-mono text-zinc-500">{st.commit}</span>
                    </div>
                    <span className={`px-2 py-0.5 rounded-full text-[10.5px] font-semibold ${pill}`}>
                      {st.statusLabel[locale]}
                    </span>
                  </div>
                  <h3 className="text-[15.5px] font-semibold text-zinc-900 dark:text-white mb-2">{st.title[locale]}</h3>
                  <p className="text-xs leading-[1.7] text-zinc-600 dark:text-zinc-400">{st.summary[locale]}</p>
                </div>

                <ul className="mt-4 pt-3.5 border-t border-black/[0.06] dark:border-white/[0.08] space-y-1.5">
                  {st.metrics[locale].map((m) => (
                    <li key={m} className="text-[11.5px] font-mono text-zinc-700 dark:text-zinc-300 flex gap-2">
                      <span className="text-optical shrink-0">·</span>
                      <span>{m}</span>
                    </li>
                  ))}
                </ul>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
