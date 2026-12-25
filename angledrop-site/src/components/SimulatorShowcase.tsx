"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { ShieldCheck, ShieldX, Sliders, Syringe, Sparkles } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { useTheme } from "@/lib/theme";
import { solveSessileYoungLaplace } from "@/lib/physics";
import { SectionHeader } from "./SectionHeader";

type StageStatus = "pass" | "fail" | "skip";

export function SimulatorShowcase() {
  const { locale } = useLocale();
  const { theme } = useTheme();

  const [blurPx, setBlurPx] = useState(0.8);
  const [noisePct, setNoisePct] = useState(4);
  const [tiltDeg, setTiltDeg] = useState(1.5);
  const [needleOcclusion, setNeedleOcclusion] = useState(false);
  const [doubleEdge, setDoubleEdge] = useState(true);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [cw, setCw] = useState(560);

  const sol = useMemo(() => solveSessileYoungLaplace(114, 0.35, 180), []);

  // 实时计算纯物理主路径 P0 与实验性 FPN-1M 5 阶段诊断状态（用于演示门控逻辑）
  const diag = useMemo(() => {
    const hardness =
      blurPx * 18 + noisePct * 2.1 + Math.abs(tiltDeg) * 5.2 + (needleOcclusion ? 38 : 0) + (doubleEdge ? 14 : 0);

    const p0Pass = hardness <= 46;
    const s1 = blurPx <= 4.1 && noisePct <= 22;
    const s2 = s1 && Math.abs(tiltDeg) <= 8.5;
    const s3 = s2 && !(needleOcclusion && noisePct > 17);
    const s4 = s3 && hardness <= 108;
    const s5 = s4 && blurPx <= 3.7;

    const fpnRescued = !p0Pass && s5;
    const stages: { code: string; labelZh: string; labelEn: string; status: StageStatus }[] = [
      { code: "S1_VALIDATE", labelZh: "质量与拓扑门", labelEn: "Quality & Topology", status: s1 ? "pass" : "fail" },
      { code: "S2_BASELINE", labelZh: "双假设基线精化", labelEn: "Dual-Hypothesis Base", status: !s1 ? "skip" : s2 ? "pass" : "fail" },
      { code: "S3_FLANKS", labelZh: "旋正掩膜侧缘", labelEn: "Rotated Flank Trace", status: !s2 ? "skip" : s3 ? "pass" : "fail" },
      { code: "S4_FIT_QC", labelZh: "局部毛细拟合 QC", labelEn: "Local Capillary QC", status: !s3 ? "skip" : s4 ? "pass" : "fail" },
      { code: "S5_PERTURB_QC", labelZh: "法向扰动不确定度", labelEn: "Perturbation QC", status: !s4 ? "skip" : s5 ? "pass" : "fail" },
    ];
    return { p0Pass, fpnRescued, allRefused: !p0Pass && !s5, stages };
  }, [blurPx, noisePct, tiltDeg, needleOcclusion, doubleEdge]);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const upd = () => setCw(el.getBoundingClientRect().width || 560);
    upd();
    const ro = new ResizeObserver(upd);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // 高保真绘制仿真光学相机画面（支持散焦、噪声、倾角、针头遮挡、反光双边缘）
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const ch = 330;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // 真实相机灰度背光背景
    const bg = ctx.createRadialGradient(cw * 0.5, ch * 0.4, 20, cw * 0.5, ch * 0.48, cw * 0.7);
    bg.addColorStop(0, "#e9edf2");
    bg.addColorStop(1, "#b8c2ce");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cw, ch);

    ctx.save();
    ctx.filter = blurPx > 0.05 ? `blur(${blurPx.toFixed(1)}px)` : "none";
    ctx.translate(cw * 0.5, ch * 0.68);
    ctx.rotate((tiltDeg * Math.PI) / 180);

    const maxR = Math.max(...sol.points.map((p) => p.r), 0.1);
    const scale = Math.min((ch * 0.42) / sol.height, (cw * 0.25) / maxR);

    // 基板
    ctx.fillStyle = "#262b33";
    ctx.fillRect(-cw, 0, cw * 2, ch);

    // 反光双边缘基板亮条
    if (doubleEdge) {
      ctx.fillStyle = "rgba(255,255,255,0.68)";
      ctx.fillRect(-cw, -2, cw * 2, 4);
      ctx.fillStyle = "rgba(255,255,255,0.28)";
      ctx.fillRect(-cw, 14, cw * 2, 5);
    }

    // 液滴倒影
    ctx.save();
    ctx.beginPath();
    ctx.rect(-cw, 0, cw * 2, ch);
    ctx.clip();
    ctx.globalAlpha = 0.28;
    ctx.beginPath();
    const pts = sol.points;
    ctx.moveTo(pts[pts.length - 1].r * scale, (sol.height - pts[pts.length - 1].z) * scale);
    for (let i = pts.length - 2; i >= 0; i--) {
      ctx.lineTo(pts[i].r * scale, (sol.height - pts[i].z) * scale);
    }
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(-pts[i].r * scale, (sol.height - pts[i].z) * scale);
    }
    ctx.closePath();
    ctx.fillStyle = "#0e1319";
    ctx.fill();
    ctx.restore();

    // 主暗液滴轮廓（模拟平行背光实拍）
    ctx.beginPath();
    ctx.moveTo(pts[pts.length - 1].r * scale, -(sol.height - pts[pts.length - 1].z) * scale);
    for (let i = pts.length - 2; i >= 0; i--) {
      ctx.lineTo(pts[i].r * scale, -(sol.height - pts[i].z) * scale);
    }
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(-pts[i].r * scale, -(sol.height - pts[i].z) * scale);
    }
    ctx.closePath();
    const dg = ctx.createRadialGradient(0, -sol.height * scale * 0.45, 2, 0, -sol.height * scale * 0.4, maxR * scale * 1.15);
    dg.addColorStop(0, "#dbe2ea");
    dg.addColorStop(0.28, "#3e4652");
    dg.addColorStop(0.85, "#11151b");
    dg.addColorStop(1, "#07090c");
    ctx.fillStyle = dg;
    ctx.fill();

    // 针头遮挡
    if (needleOcclusion) {
      ctx.fillStyle = "#161a20";
      ctx.fillRect(-14, -ch, 28, ch - sol.height * scale * 0.72);
    }

    ctx.restore();

    // 传感器散粒噪声（伪随机确定性平铺，保持极速）
    if (noisePct > 0.5) {
      const count = Math.round(noisePct * 180);
      for (let i = 0; i < count; i++) {
        const s1 = Math.sin(i * 12.9898) * 43758.5453;
        const s2 = Math.sin(i * 78.233) * 43758.5453;
        const nx = (s1 - Math.floor(s1)) * cw;
        const ny = (s2 - Math.floor(s2)) * ch;
        const bright = i % 2 === 0;
        ctx.fillStyle = bright
          ? `rgba(255,255,255,${Math.min(0.45, noisePct * 0.015)})`
          : `rgba(0,0,0,${Math.min(0.45, noisePct * 0.015)})`;
        ctx.fillRect(nx, ny, 2, 2);
      }
    }

    // 叠印检测到基线与角标
    ctx.save();
    ctx.translate(cw * 0.5, ch * 0.68);
    ctx.rotate((tiltDeg * Math.PI) / 180);
    if (diag.p0Pass || diag.fpnRescued) {
      ctx.strokeStyle = diag.p0Pass ? "#14b8a6" : "#f59e0b";
      ctx.lineWidth = 1.8;
      ctx.setLineDash(diag.p0Pass ? [] : [5, 4]);
      ctx.beginPath();
      ctx.moveTo(-cw * 0.45, 0);
      ctx.lineTo(cw * 0.45, 0);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();

    // 顶部角标
    ctx.fillStyle = "rgba(0,0,0,0.68)";
    ctx.beginPath();
    ctx.roundRect(12, 12, 188, 24, 999);
    ctx.fill();
    ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#f4f4f5";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("drop3d/simulator.py · SYNTH", 24, 24.5);
  }, [sol, blurPx, noisePct, tiltDeg, needleOcclusion, doubleEdge, cw, diag, theme]);

  return (
    <section
      id="simulator"
      className="py-20 sm:py-28 bg-[#f5f5f7] dark:bg-[#09090b] border-t border-black/[0.06] dark:border-white/[0.06] transition-colors duration-300"
    >
      <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
        <SectionHeader
          eyebrow={locale === "zh" ? "TECH SPEC 06 · 物理光学仿真器" : "TECH SPEC 06 · OPTICAL SIMULATOR"}
          title={
            locale === "zh"
              ? "主动把图像拍烂，压测每一道拒测防线"
              : "Break the image on purpose. Watch every gate respond."
          }
          subtitle={
            locale === "zh"
              ? "复刻内置物理光学仿真器（散焦、噪声、倾角、反光双边缘与针头遮挡），直观对比纯物理主路径 P0 与实验性 FPN-1M 诊断管线的分层响应（演示逻辑，默认生产路径未启用 ONNX）。"
              : "Simulate defocus, sensor noise, tilt, double-edge reflections, and needle occlusion to inspect how P0 physics and experimental FPN-1M diagnostic stages respond."
          }
          className="mb-12"
        />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left: Simulated Camera Viewport + Controls */}
          <div className="lg:col-span-7 rounded-[24px] bg-white dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] shadow-instrument dark:shadow-instrument-lg-dark overflow-hidden">
            <div ref={wrapRef} className="relative w-full">
              <canvas ref={canvasRef} className="block w-full h-[330px]" />
            </div>

            <div className="p-6 border-t border-black/[0.06] dark:border-white/[0.08] space-y-5">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-5">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="text-zinc-600 dark:text-zinc-300">
                      {locale === "zh" ? "散焦模糊 σ" : "Defocus σ"}
                    </span>
                    <span className="font-mono font-semibold text-zinc-900 dark:text-white">
                      {blurPx.toFixed(1)} px
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={4.5}
                    step={0.1}
                    value={blurPx}
                    onChange={(e) => setBlurPx(Number(e.target.value))}
                    className="lab-slider-theme"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="text-zinc-600 dark:text-zinc-300">
                      {locale === "zh" ? "传感器噪声" : "Sensor Noise"}
                    </span>
                    <span className="font-mono font-semibold text-zinc-900 dark:text-white">
                      {noisePct}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={25}
                    step={1}
                    value={noisePct}
                    onChange={(e) => setNoisePct(Number(e.target.value))}
                    className="lab-slider-theme"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="text-zinc-600 dark:text-zinc-300">
                      {locale === "zh" ? "基板倾角" : "Stage Tilt"}
                    </span>
                    <span className="font-mono font-semibold text-zinc-900 dark:text-white">
                      {tiltDeg > 0 ? "+" : ""}
                      {tiltDeg.toFixed(1)}°
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-10}
                    max={10}
                    step={0.5}
                    value={tiltDeg}
                    onChange={(e) => setTiltDeg(Number(e.target.value))}
                    className="lab-slider-theme"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2.5 pt-1">
                <button
                  type="button"
                  onClick={() => setDoubleEdge((v) => !v)}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-medium border transition-colors ${
                    doubleEdge
                      ? "bg-zinc-900 text-white border-zinc-900 dark:bg-white dark:text-black dark:border-white"
                      : "bg-transparent border-black/15 dark:border-white/15 text-zinc-600 dark:text-zinc-300"
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  {locale === "zh" ? "反光双边缘" : "Double Reflection"}
                </button>
                <button
                  type="button"
                  onClick={() => setNeedleOcclusion((v) => !v)}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-medium border transition-colors ${
                    needleOcclusion
                      ? "bg-zinc-900 text-white border-zinc-900 dark:bg-white dark:text-black dark:border-white"
                      : "bg-transparent border-black/15 dark:border-white/15 text-zinc-600 dark:text-zinc-300"
                  }`}
                >
                  <Syringe className="w-3.5 h-3.5" />
                  {locale === "zh" ? "针头遮挡" : "Needle Occlusion"}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setBlurPx(2.4);
                    setNoisePct(12);
                    setTiltDeg(4.5);
                    setNeedleOcclusion(true);
                    setDoubleEdge(true);
                  }}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-medium border border-amber-500/40 text-amber-700 dark:text-amber-300 bg-amber-500/10 hover:bg-amber-500/20 transition-colors"
                >
                  <Sliders className="w-3.5 h-3.5" />
                  {locale === "zh" ? "一键严苛低质" : "Harsh Preset"}
                </button>
              </div>
            </div>
          </div>

          {/* Right: P0 + Experimental 5-stage FPN Diagnostic Pipeline */}
          <div className="lg:col-span-5 space-y-4">
            <div
              className={`rounded-2xl border p-5 transition-colors ${
                diag.p0Pass
                  ? "bg-emerald-500/10 border-emerald-500/35"
                  : diag.fpnRescued
                    ? "bg-amber-500/10 border-amber-500/35"
                    : "bg-red-500/10 border-red-500/35"
              }`}
            >
              <div className="flex items-center gap-2 mb-1.5">
                {diag.allRefused ? (
                  <ShieldX className="w-5 h-5 text-red-500" />
                ) : (
                  <ShieldCheck
                    className={`w-5 h-5 ${diag.p0Pass ? "text-emerald-500" : "text-amber-500"}`}
                  />
                )}
                <span className="text-xs font-mono font-bold uppercase tracking-wider text-zinc-900 dark:text-white">
                  {diag.p0Pass
                    ? "P0 PURE PHYSICS · PASS"
                    : diag.fpnRescued
                      ? "P0 REFUSED → R&D RESCUE SIGNAL"
                      : "BOTH REFUSED · HARD STOP"}
                </span>
              </div>
              <p className="text-xs leading-relaxed text-zinc-700 dark:text-zinc-300">
                {diag.p0Pass
                  ? locale === "zh"
                    ? "成像条件清晰，纯物理主路径 P0 直接通过（不触发神经定位器，零退化）。"
                    : "Image is clean — default pure-physics P0 measures directly."
                  : diag.fpnRescued
                    ? locale === "zh"
                      ? "P0 因退化主动拒测；研究分支 Stage 2.3 Phase 1 五阶段门控示意可救回（生产默认仍保持纯物理）。"
                      : "P0 refuses safely; R&D Stage 2.3 Phase 1 passes all 5 diagnostic gates (prod stays pure physics)."
                    : locale === "zh"
                      ? "退化已超出所有安全边界，系统诚实拒测，绝不返回虚假角度。"
                      : "Degradation exceeds all safety bounds — honestly refused."}
              </p>
            </div>

            <div className="rounded-2xl bg-white dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] p-5 space-y-2.5 shadow-instrument dark:shadow-none">
              <div className="flex items-center justify-between text-[11px] font-mono text-zinc-500 dark:text-zinc-400 mb-1">
                <span>diagnose_frame() · 5-STAGE</span>
                <span>{locale === "zh" ? "实验示意" : "R&D Demo"}</span>
              </div>
              {diag.stages.map((st) => (
                <div
                  key={st.code}
                  className="flex items-center justify-between gap-2 rounded-xl px-3.5 py-2.5 bg-zinc-50 dark:bg-black/45 border border-black/[0.05] dark:border-white/[0.06]"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${
                        st.status === "pass"
                          ? "bg-emerald-500"
                          : st.status === "fail"
                            ? "bg-red-500"
                            : "bg-zinc-400/50"
                      }`}
                    />
                    <div className="min-w-0">
                      <div className="text-xs font-mono font-semibold text-zinc-900 dark:text-white truncate">
                        {st.code}
                      </div>
                      <div className="text-[11px] text-zinc-500 dark:text-zinc-400 truncate">
                        {locale === "zh" ? st.labelZh : st.labelEn}
                      </div>
                    </div>
                  </div>
                  <span
                    className={`text-[10.5px] font-mono font-semibold px-2 py-0.5 rounded-full shrink-0 ${
                      st.status === "pass"
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : st.status === "fail"
                          ? "bg-red-500/15 text-red-700 dark:text-red-300"
                          : "bg-zinc-200/70 dark:bg-white/[0.06] text-zinc-500"
                    }`}
                  >
                    {st.status.toUpperCase()}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
