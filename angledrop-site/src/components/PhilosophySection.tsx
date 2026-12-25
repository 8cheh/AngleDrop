"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Ruler, ShieldAlert, Crosshair } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { computeBaselineSensitivity } from "@/lib/physics";
import { SectionHeader } from "./SectionHeader";

const REF_ANGLES = [45, 90, 135, 155];

export function PhilosophySection() {
  const { locale } = useLocale();
  const [refAngle, setRefAngle] = useState(135);
  const [deltaY, setDeltaY] = useState(0.0);
  const [probeFlash, setProbeFlash] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(500);

  const sens = useMemo(
    () => computeBaselineSensitivity(refAngle, 0.25, 110, deltaY),
    [refAngle, deltaY]
  );

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const upd = () => setWidth(el.getBoundingClientRect().width || 500);
    upd();
    const ro = new ResizeObserver(upd);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const height = 270;
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#08080a";
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = "rgba(255,255,255,0.05)";
    ctx.lineWidth = 1;
    for (let x = 24; x < width; x += 24) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, height);
      ctx.stroke();
    }
    for (let y = 24; y < height; y += 24) {
      ctx.beginPath();
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(width, y + 0.5);
      ctx.stroke();
    }

    const zoom = 26;
    const maxR = Math.max(...sens.sol.points.map((p) => p.r), 0.1);
    const pxPerUnit = sens.dropRadiusPx / maxR;
    const originX = width * 0.56;
    const originY = height * 0.56;
    const toX = (r: number) => originX + (r - sens.contactRTrue) * pxPerUnit * zoom;
    const toY = (zDown: number) => originY + (zDown - sens.contactZTrue) * pxPerUnit * zoom;

    ctx.save();
    ctx.beginPath();
    const pts = sens.sol.points;
    let started = false;
    for (let i = 0; i < pts.length; i++) {
      const sx = toX(pts[i].r);
      const sy = toY(pts[i].z);
      if (sy < -80 || sy > height + 80) continue;
      if (!started) {
        ctx.moveTo(sx, sy);
        started = true;
      } else {
        ctx.lineTo(sx, sy);
      }
    }
    ctx.lineTo(-40, height + 40);
    ctx.lineTo(-40, -40);
    ctx.closePath();
    const fillG = ctx.createLinearGradient(0, 0, originX, 0);
    fillG.addColorStop(0, "rgba(255,255,255,0.06)");
    fillG.addColorStop(1, "rgba(20,184,166,0.22)");
    ctx.fillStyle = fillG;
    ctx.fill();
    ctx.restore();

    ctx.beginPath();
    started = false;
    for (let i = 0; i < pts.length; i++) {
      const sx = toX(pts[i].r);
      const sy = toY(pts[i].z);
      if (sy < -80 || sy > height + 80) continue;
      if (!started) {
        ctx.moveTo(sx, sy);
        started = true;
      } else {
        ctx.lineTo(sx, sy);
      }
    }
    ctx.strokeStyle = "#f4f4f5";
    ctx.lineWidth = 2.6;
    ctx.stroke();

    ctx.save();
    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = "rgba(45,212,191,0.65)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(0, originY);
    ctx.lineTo(width, originY);
    ctx.stroke();
    ctx.restore();

    const shiftedY = originY + deltaY * zoom;
    ctx.strokeStyle = Math.abs(deltaY) > 0.01 ? "#f59e0b" : "#0071e3";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(0, shiftedY);
    ctx.lineTo(width, shiftedY);
    ctx.stroke();

    const scx = toX(sens.contactRShifted);
    const phiA = (sens.apparentAngleDeg * Math.PI) / 180;
    const len = 76;
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(scx, shiftedY);
    ctx.lineTo(scx - Math.cos(phiA) * len, shiftedY - Math.sin(phiA) * len);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(originX, originY, 5, 0, Math.PI * 2);
    ctx.fillStyle = "#14b8a6";
    ctx.fill();

    if (Math.abs(deltaY) > 0.01) {
      ctx.beginPath();
      ctx.arc(scx, shiftedY, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = "#f59e0b";
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    ctx.font = "500 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(161,161,170,0.9)";
    ctx.fillText("26× RETICLE · RIGHT CONTACT POINT", 14, 22);
    // 真实基线标注放右侧，偏移基线标注放左侧，彻底杜绝两者重叠
    ctx.textAlign = "right";
    ctx.fillStyle = "#5eead4";
    ctx.fillText(locale === "zh" ? "真实基线 y₀" : "True baseline y₀", width - 14, originY - 10);
    if (Math.abs(deltaY) > 0.01) {
      ctx.textAlign = "left";
      ctx.fillStyle = "#fcd34d";
      ctx.fillText(
        `Δy = ${deltaY > 0 ? "+" : ""}${deltaY.toFixed(2)} px`,
        14,
        Math.min(height - 14, Math.max(44, shiftedY + (deltaY > 0 ? 18 : -12)))
      );
    }
  }, [sens, deltaY, width, locale]);

  const runProbe02 = () => {
    setDeltaY(0.2);
    setProbeFlash(
      locale === "zh"
        ? `±0.2 px 复测完成：最大角变 ${sens.probe02MaxDeltaDeg.toFixed(3)}°${sens.needsReview ? "（建议复核基线）" : "（稳定）"}`
        : `±0.2 px probe: max shift ${sens.probe02MaxDeltaDeg.toFixed(3)}°`
    );
  };

  return (
    <section
      id="philosophy"
      className="py-20 sm:py-28 bg-white dark:bg-[#09090b] border-t border-black/[0.06] dark:border-white/[0.06] transition-colors duration-300"
    >
      <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
        <SectionHeader
          eyebrow={locale === "zh" ? "TECH SPEC 02 · 设计承诺" : "TECH SPEC 02 · DESIGN COMMITMENTS"}
          title={
            locale === "zh"
              ? "在科学测量里，诚实比“永远给出数字”更重要"
              : "Honest uncertainty beats a confident wrong number."
          }
          className="mb-12"
        />

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-10">
          <div className="rounded-2xl bg-[#f5f5f7] dark:bg-titanium border border-black/[0.06] dark:border-white/[0.08] p-7">
            <div className="w-11 h-11 rounded-xl bg-white dark:bg-white/[0.08] border border-black/[0.06] dark:border-white/10 text-zinc-900 dark:text-white flex items-center justify-center mb-4">
              <Ruler className="w-5 h-5" />
            </div>
            <h3 className="text-xl font-semibold text-zinc-900 dark:text-white mb-2">
              {locale === "zh"
                ? "没有误差棒的读数，不是完整测量"
                : "A number without an error bar is not a measurement."}
            </h3>
            <p className="text-[14.5px] leading-[1.7] text-zinc-600 dark:text-zinc-400">
              {locale === "zh"
                ? "同步输出亚像素残差（px）、±0.2 px 基线扰动灵敏度（°/px）、悬滴 GUM/MC 误差预算与 SFE 模型间离散范围。"
                : "Ships alongside residual RMS (px), ±0.2 px sensitivity (°/px), GUM/MC budgets, and inter-model SFE spread."}
            </p>
          </div>

          <div className="rounded-2xl bg-[#f5f5f7] dark:bg-titanium border border-black/[0.06] dark:border-white/[0.08] p-7">
            <div className="w-11 h-11 rounded-xl bg-white dark:bg-white/[0.08] border border-black/[0.06] dark:border-white/10 text-amber-600 dark:text-amber-300 flex items-center justify-center mb-4">
              <ShieldAlert className="w-5 h-5" />
            </div>
            <h3 className="text-xl font-semibold text-zinc-900 dark:text-white mb-2">
              {locale === "zh"
                ? "拒测（Refusal）是一等合法结果"
                : "Refusing to answer is a first-class outcome."}
            </h3>
            <p className="text-[14.5px] leading-[1.7] text-zinc-600 dark:text-zinc-400">
              {locale === "zh"
                ? "超出物理假设域时直接返回错误码与原因——包括对未获实拍验收的神经权重果断说 NO-GO。"
                : "Returns structured error codes when physics assumptions break — including NO-GO on unvalidated ML weights."}
            </p>
          </div>
        </div>

        <div className="rounded-[24px] border border-black/[0.08] dark:border-white/[0.10] bg-white dark:bg-titanium shadow-instrument-lg dark:shadow-instrument-lg-dark overflow-hidden">
          <div className="px-6 py-4 border-b border-black/[0.06] dark:border-white/[0.08] flex flex-wrap items-center justify-between gap-3 bg-zinc-50 dark:bg-black/40">
            <div className="flex items-center gap-2.5">
              <Crosshair className="w-4 h-4 text-teal-600 dark:text-teal-400" />
              <h3 className="text-[15px] font-semibold text-zinc-900 dark:text-white">
                {locale === "zh"
                  ? "±0.2 px 基线灵敏度 26× 光学放大镜"
                  : "±0.2 px Baseline Sensitivity 26× Reticle"}
              </h3>
            </div>
            <button
              type="button"
              onClick={runProbe02}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-zinc-900 text-white dark:bg-white dark:text-black text-xs font-semibold hover:opacity-90 transition-opacity"
            >
              {locale === "zh" ? "一键测试基线移动 ±0.2 px" : "Test ±0.2 px Shift"}
            </button>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12">
            <div ref={wrapRef} className="lg:col-span-6 min-w-0 bg-[#08080a]">
              <canvas ref={canvasRef} className="block w-full h-[270px]" />
            </div>

            <div className="lg:col-span-6 min-w-0 p-5 sm:p-6 flex flex-col justify-between gap-5">
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium text-zinc-600 dark:text-zinc-300">
                    {locale === "zh" ? "基准真实接触角" : "True Contact Angle"}
                  </span>
                  <div className="flex gap-1.5">
                    {REF_ANGLES.map((a) => (
                      <button
                        key={a}
                        type="button"
                        onClick={() => {
                          setRefAngle(a);
                          setProbeFlash(null);
                        }}
                        className={`px-2.5 py-1 rounded-full text-xs font-mono font-medium transition-colors ${
                          refAngle === a
                            ? "bg-zinc-900 text-white dark:bg-white dark:text-black"
                            : "bg-black/[0.05] dark:bg-white/[0.07] text-zinc-600 dark:text-zinc-300"
                        }`}
                      >
                        {a}°
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="flex items-center justify-between mb-2">
                    <label htmlFor="baseline-shift" className="text-xs font-medium text-zinc-600 dark:text-zinc-300">
                      {locale === "zh" ? "模拟基线偏移 Δy（向下为正）" : "Baseline shift Δy (+ = down)"}
                    </label>
                    <span className="text-sm font-mono font-semibold text-zinc-900 dark:text-white">
                      {deltaY > 0 ? "+" : ""}
                      {deltaY.toFixed(2)} px
                    </span>
                  </div>
                  <input
                    id="baseline-shift"
                    type="range"
                    min={-1.5}
                    max={1.5}
                    step={0.05}
                    value={deltaY}
                    onChange={(e) => {
                      setDeltaY(Number(e.target.value));
                      setProbeFlash(null);
                    }}
                    className="lab-slider-theme"
                  />
                  <div className="flex justify-between text-[11px] font-mono text-zinc-400 mt-1">
                    <span>-1.5 px</span>
                    <button type="button" onClick={() => setDeltaY(0)} className="text-optical hover:underline">
                      {locale === "zh" ? "归零" : "Reset 0"}
                    </button>
                    <span>+1.5 px</span>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-xl bg-zinc-50 dark:bg-black/45 border border-black/[0.06] dark:border-white/[0.08] p-3">
                  <div className="text-[11px] text-zinc-500">{locale === "zh" ? "表观角度" : "Apparent θ"}</div>
                  <div className="text-lg font-mono font-bold text-zinc-900 dark:text-white mt-0.5">
                    {sens.apparentAngleDeg.toFixed(2)}°
                  </div>
                </div>
                <div className="rounded-xl bg-zinc-50 dark:bg-black/45 border border-black/[0.06] dark:border-white/[0.08] p-3">
                  <div className="text-[11px] text-zinc-500">{locale === "zh" ? "角度误差 Δθ" : "Error Δθ"}</div>
                  <div
                    className={`text-lg font-mono font-bold mt-0.5 ${
                      Math.abs(sens.deltaThetaDeg) > 0.1
                        ? "text-amber-600 dark:text-amber-400"
                        : "text-emerald-600 dark:text-emerald-400"
                    }`}
                  >
                    {sens.deltaThetaDeg > 0 ? "+" : ""}
                    {sens.deltaThetaDeg.toFixed(2)}°
                  </div>
                </div>
                <div className="rounded-xl bg-zinc-50 dark:bg-black/45 border border-black/[0.06] dark:border-white/[0.08] p-3">
                  <div className="text-[11px] text-zinc-500">{locale === "zh" ? "灵敏度" : "Sensitivity"}</div>
                  <div className="text-lg font-mono font-bold text-optical mt-0.5">
                    {sens.sensitivityDegPerPx.toFixed(2)}
                    <span className="text-[10px] font-normal text-zinc-500">°/px</span>
                  </div>
                </div>
              </div>

              <div
                className={`rounded-xl px-4 py-2.5 text-xs flex items-start gap-2 border ${
                  sens.needsReview
                    ? "bg-amber-500/10 border-amber-500/30 text-amber-800 dark:text-amber-200"
                    : "bg-emerald-500/10 border-emerald-500/30 text-emerald-800 dark:text-emerald-200"
                }`}
              >
                {sens.needsReview ? (
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-500" />
                ) : (
                  <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5 text-emerald-500" />
                )}
                <span>
                  {probeFlash ||
                    (locale === "zh"
                      ? `±0.2 px 探针最大角变 ${sens.probe02MaxDeltaDeg.toFixed(3)}°（液滴半径 110 px）。高角处误差放大显著。`
                      : `±0.2 px probe max shift: ${sens.probe02MaxDeltaDeg.toFixed(3)}° (110 px drop radius).`)}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
