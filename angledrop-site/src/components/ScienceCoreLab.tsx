"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { motion } from "framer-motion";
import { ShieldCheck, ShieldX, AlertTriangle, Beaker, Droplets } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { useTheme } from "@/lib/theme";
import {
  evaluatePendantGates,
  computeSfeModels,
  DEMO_PROBES,
} from "@/lib/physics";
import { SectionHeader } from "./SectionHeader";

export function ScienceCoreLab() {
  const { locale } = useLocale();
  const { theme } = useTheme();
  const isLight = theme === "light";

  const [tab, setTab] = useState<"pendant" | "sfe">("pendant");
  const [bond, setBond] = useState(0.32);
  const [worthington, setWorthington] = useState(0.48);
  const [rmsPct, setRmsPct] = useState(0.6);
  const [asymPct, setAsymPct] = useState(0.4);
  const [sfeAngles, setSfeAngles] = useState({
    water: 75,
    diiodomethane: 45,
    ethylene_glycol: 52,
  });

  const evalResult = useMemo(
    () =>
      evaluatePendantGates({
        bond,
        worthington,
        rmsFrac: rmsPct / 100,
        asymFrac: asymPct / 100,
      }),
    [bond, worthington, rmsPct, asymPct]
  );

  const sfeResult = useMemo(() => computeSfeModels(sfeAngles), [sfeAngles]);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [cWidth, setCWidth] = useState(440);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el || tab !== "pendant") return;
    const upd = () => setCWidth(el.getBoundingClientRect().width || 440);
    upd();
    const ro = new ResizeObserver(upd);
    ro.observe(el);
    return () => ro.disconnect();
  }, [tab]);

  useEffect(() => {
    if (tab !== "pendant") return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const height = 340;
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    canvas.width = Math.round(cWidth * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = isLight ? "#f4f5f7" : "#070709";
    ctx.fillRect(0, 0, cWidth, height);

    ctx.strokeStyle = isLight ? "rgba(0,0,0,0.045)" : "rgba(255,255,255,0.045)";
    ctx.lineWidth = 1;
    for (let x = 28; x < cWidth; x += 28) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, height);
      ctx.stroke();
    }
    for (let y = 28; y < height; y += 28) {
      ctx.beginPath();
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(cWidth, y + 0.5);
      ctx.stroke();
    }

    const sol = evalResult.solution;
    const maxZ = Math.max(...sol.points.map((p) => p.z), 1.6);
    const maxR = Math.max(sol.equatorR, 0.8);
    const apexY = height - 42;
    const cx = cWidth * 0.5;
    const scale = Math.min((height - 108) / maxZ, (cWidth * 0.34) / maxR);
    const toX = (r: number) => cx + r * scale;
    const toY = (z: number) => apexY - z * scale;

    const topPt = sol.points[sol.points.length - 1];
    const needleW = Math.max(24, Math.min(cWidth * 0.30, topPt.r * 2 * scale));
    const needleTopY = 30;
    const needleY = Math.max(needleTopY + 12, toY(topPt.z));
    ctx.fillStyle = isLight ? "#52525b" : "#27272a";
    ctx.fillRect(cx - needleW / 2, needleTopY, needleW, needleY - needleTopY + 2);

    const isRejected = evalResult.verdict === "reject";
    ctx.beginPath();
    const pts = sol.points;
    ctx.moveTo(toX(pts[pts.length - 1].r), toY(pts[pts.length - 1].z));
    for (let i = pts.length - 2; i >= 0; i--) ctx.lineTo(toX(pts[i].r), toY(pts[i].z));
    for (let i = 1; i < pts.length; i++) ctx.lineTo(toX(-pts[i].r), toY(pts[i].z));
    ctx.closePath();

    const dropG = ctx.createRadialGradient(
      cx - maxR * scale * 0.25,
      apexY - sol.equatorZ * scale,
      4,
      cx,
      apexY - sol.equatorZ * scale,
      Math.max(maxR, maxZ) * scale * 0.9
    );
    if (isRejected) {
      dropG.addColorStop(0, "rgba(255,95,86,0.45)");
      dropG.addColorStop(1, "rgba(225,29,72,0.52)");
    } else if (isLight) {
      dropG.addColorStop(0, "rgba(255,255,255,0.92)");
      dropG.addColorStop(0.5, "rgba(186,210,235,0.45)");
      dropG.addColorStop(1, "rgba(40,65,95,0.55)");
    } else {
      dropG.addColorStop(0, "rgba(255,255,255,0.68)");
      dropG.addColorStop(0.5, "rgba(148,163,184,0.34)");
      dropG.addColorStop(1, "rgba(24,24,27,0.72)");
    }
    ctx.fillStyle = dropG;
    ctx.fill();
    ctx.strokeStyle = isRejected ? "#ff3b30" : isLight ? "#18181b" : "#f4f4f5";
    ctx.lineWidth = 2;
    ctx.stroke();

    const eqY = toY(sol.equatorZ);
    const eqL = toX(-sol.equatorR);
    const eqR = toX(sol.equatorR);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#14b8a6";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(eqL, eqY);
    ctx.lineTo(eqR, eqY);
    ctx.stroke();
    ctx.restore();

    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = isLight ? "#0f766e" : "#5eead4";
    ctx.textAlign = "left";
    ctx.fillText(`D_e`, Math.min(cWidth - 36, eqR + 8), eqY + 4);

    if (sol.selectedPlaneR !== null && toY(2.0) > needleY + 8) {
      const dsY = toY(2.0);
      const dsL = toX(-sol.selectedPlaneR);
      const dsR = toX(sol.selectedPlaneR);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(dsL, dsY);
      ctx.lineTo(dsR, dsY);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = isLight ? "#b45309" : "#fcd34d";
      ctx.fillText(`D_s`, Math.min(cWidth - 36, dsR + 8), dsY + 4);
    }

    ctx.beginPath();
    ctx.arc(cx, apexY, 3.8, 0, Math.PI * 2);
    ctx.fillStyle = isLight ? "#18181b" : "#ffffff";
    ctx.fill();

    ctx.fillStyle = isLight ? "#52525b" : "rgba(161,161,170,0.85)";
    ctx.textAlign = "left";
    ctx.fillText(`PENDANT Y–L  Bo=${bond.toFixed(3)}`, 14, 22);
    ctx.textAlign = "right";
    ctx.fillStyle = isRejected ? "#e11d48" : isLight ? "#0f766e" : "#5eead4";
    ctx.fillText(
      isRejected ? (locale === "zh" ? "硬门拒绝" : "HARD REJECT") : locale === "zh" ? "可解算域" : "VALID DOMAIN",
      cWidth - 14,
      22
    );
  }, [evalResult, bond, cWidth, tab, locale, isLight]);

  return (
    <section
      id="science-lab"
      className="py-20 sm:py-28 bg-white dark:bg-black border-t border-black/[0.06] dark:border-white/[0.06] transition-colors duration-300"
    >
      <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 mb-10">
          <SectionHeader
            eyebrow={locale === "zh" ? "TECH SPEC 05 · DROP-3D 科学核心" : "TECH SPEC 05 · DROP-3D CORE LAB"}
            title={
              locale === "zh"
                ? "把论文级门控与多模型对比，搬进你的浏览器"
                : "Test the 5-gate refusal logic & SFE models live."
            }
          />

          <div className="inline-flex flex-wrap bg-zinc-100 dark:bg-white/[0.06] p-1 rounded-full border border-black/[0.07] dark:border-white/[0.10] self-start max-w-full">
            {[
              { id: "pendant" as const, icon: Droplets, zh: "悬滴 5 门拒测", en: "Pendant 5-Gate" },
              { id: "sfe" as const, icon: Beaker, zh: "表面自由能 5 模型", en: "SFE 5-Model" },
            ].map((t) => {
              const Icon = t.icon;
              const act = tab === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setTab(t.id)}
                  className={`relative inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full text-xs sm:text-sm font-medium transition-colors ${
                    act
                      ? "text-white dark:text-black"
                      : "text-zinc-600 dark:text-zinc-300 hover:text-black dark:hover:text-white"
                  }`}
                >
                  {act && (
                    <motion.span
                      layoutId="sciTabPill"
                      transition={{ type: "spring", stiffness: 420, damping: 32 }}
                      className="absolute inset-0 rounded-full bg-zinc-900 dark:bg-white"
                    />
                  )}
                  <span className="relative z-10 inline-flex items-center gap-1.5">
                    <Icon className="w-3.5 h-3.5" />
                    <span>{locale === "zh" ? t.zh : t.en}</span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {tab === "pendant" ? (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-5 min-w-0 rounded-[24px] bg-[#f5f5f7] dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] overflow-hidden shadow-instrument dark:shadow-none">
              <div ref={wrapRef} className="w-full">
                <canvas ref={canvasRef} className="block w-full h-[340px]" />
              </div>
              <div className="p-5 space-y-4 border-t border-black/[0.06] dark:border-white/[0.08] bg-white dark:bg-[#0d0d10]">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="text-zinc-600 dark:text-zinc-300">Bond 数 (Bo) · 0.02–0.60</span>
                    <span className="font-mono font-semibold text-zinc-900 dark:text-white">{bond.toFixed(3)}</span>
                  </div>
                  <input type="range" min={0.005} max={0.72} step={0.005} value={bond} onChange={(e) => setBond(Number(e.target.value))} className="lab-slider-theme" />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="text-zinc-600 dark:text-zinc-300">Worthington 数 (Wo) · ≥ 0.10</span>
                    <span className="font-mono font-semibold text-zinc-900 dark:text-white">{worthington.toFixed(2)}</span>
                  </div>
                  <input type="range" min={0.03} max={0.95} step={0.01} value={worthington} onChange={(e) => setWorthington(Number(e.target.value))} className="lab-slider-theme" />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="text-zinc-600 dark:text-zinc-300">{locale === "zh" ? "轮廓残差 RMS (% of R0) · ≤ 2.0%" : "Residual RMS (% of R0) · ≤ 2.0%"}</span>
                    <span className="font-mono font-semibold text-zinc-900 dark:text-white">{rmsPct.toFixed(2)}%</span>
                  </div>
                  <input type="range" min={0.1} max={3.5} step={0.05} value={rmsPct} onChange={(e) => setRmsPct(Number(e.target.value))} className="lab-slider-theme" />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <span className="text-zinc-600 dark:text-zinc-300">{locale === "zh" ? "左右非对称度（软门）· ≤ 1.0%" : "Asymmetry (soft) · ≤ 1.0%"}</span>
                    <span className="font-mono font-semibold text-zinc-900 dark:text-white">{asymPct.toFixed(2)}%</span>
                  </div>
                  <input type="range" min={0.0} max={2.4} step={0.05} value={asymPct} onChange={(e) => setAsymPct(Number(e.target.value))} className="lab-slider-theme" />
                </div>
              </div>
            </div>

            <div className="lg:col-span-7 min-w-0 space-y-4">
              <div
                className={`rounded-2xl border p-6 transition-colors ${
                  evalResult.verdict === "reject"
                    ? "bg-red-500/10 border-red-500/40"
                    : evalResult.verdict === "accept_with_warning"
                      ? "bg-amber-500/10 border-amber-500/40"
                      : "bg-emerald-500/10 border-emerald-500/35"
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2 mb-2">
                      {evalResult.verdict === "reject" ? (
                        <ShieldX className="w-5 h-5 text-red-500" />
                      ) : evalResult.verdict === "accept_with_warning" ? (
                        <AlertTriangle className="w-5 h-5 text-amber-500" />
                      ) : (
                        <ShieldCheck className="w-5 h-5 text-emerald-500" />
                      )}
                      <span className="text-xs font-mono font-semibold uppercase tracking-wider text-zinc-900 dark:text-zinc-100">
                        {evalResult.verdict === "reject"
                          ? evalResult.primaryErrorCode
                          : evalResult.verdict === "accept_with_warning"
                            ? "ACCEPT_WITH_WARNING"
                            : "ACCEPT · ALL HARD GATES PASSED"}
                      </span>
                    </div>
                    <div className="text-xs text-zinc-500 dark:text-zinc-400 mb-1">
                      {locale === "zh" ? "界面张力 γ（演示标称值）" : "Surface Tension γ (demo nominal)"}
                    </div>
                    <div className="text-4xl font-mono font-bold tracking-tight text-zinc-900 dark:text-white">
                      {evalResult.gammaMnM !== null ? (
                        <>
                          {evalResult.gammaMnM.toFixed(2)}{" "}
                          <span className="text-lg font-normal text-zinc-500 dark:text-zinc-400">
                            ± {evalResult.uncertaintyMnM?.toFixed(2)} mN/m
                          </span>
                        </>
                      ) : (
                        <span className="text-red-500">None</span>
                      )}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-xs text-zinc-500 dark:text-zinc-400">
                      {locale === "zh" ? "相对不确定度" : "Rel. Uncertainty"}
                    </div>
                    <div className="text-xl font-mono font-semibold mt-1 text-zinc-900 dark:text-zinc-100">
                      {evalResult.relativeUncertaintyPct !== null ? `± ${evalResult.relativeUncertaintyPct.toFixed(1)}%` : "—"}
                    </div>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-2.5">
                {evalResult.gates.map((g) => (
                  <div
                    key={g.id}
                    className={`rounded-xl border px-4 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2 ${
                      g.status === "reject"
                        ? "bg-red-500/[0.07] border-red-500/35"
                        : g.status === "warn"
                          ? "bg-amber-500/[0.08] border-amber-500/35"
                          : "bg-zinc-50 dark:bg-titanium border-black/[0.06] dark:border-white/[0.08]"
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span
                          className={`w-2 h-2 rounded-full shrink-0 ${
                            g.status === "reject" ? "bg-red-500" : g.status === "warn" ? "bg-amber-500" : "bg-emerald-500"
                          }`}
                        />
                        <span className="text-sm font-semibold text-zinc-900 dark:text-white">
                          {locale === "zh" ? g.labelZh : g.labelEn}
                        </span>
                        <span className="text-[10.5px] font-mono px-1.5 py-0.5 rounded bg-black/[0.05] dark:bg-white/[0.08] text-zinc-500 dark:text-zinc-400">
                          {g.isHard ? (locale === "zh" ? "硬门" : "HARD") : locale === "zh" ? "软门" : "SOFT"}
                        </span>
                      </div>
                      <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">
                        {locale === "zh" ? g.reasonZh : g.reasonEn}
                      </p>
                    </div>
                    <div className="sm:text-right shrink-0 font-mono">
                      <div
                        className={`text-sm font-semibold ${
                          g.status === "reject"
                            ? "text-red-500"
                            : g.status === "warn"
                              ? "text-amber-600 dark:text-amber-400"
                              : "text-emerald-600 dark:text-emerald-400"
                        }`}
                      >
                        {g.valueText}
                      </div>
                      <div className="text-[11px] text-zinc-400">{g.thresholdText}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-4 rounded-[24px] bg-[#f5f5f7] dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] p-6 space-y-5">
              <div>
                <h3 className="text-base font-semibold text-zinc-900 dark:text-white">
                  {locale === "zh" ? "探针液体接触角（示例交互）" : "Probe Liquid Angles (Interactive Demo)"}
                </h3>
                <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1 leading-relaxed">
                  {locale === "zh"
                    ? "采用 drop3d/surface_energy.py 的 20°C 文献常数。拖动滑块感受模型间离散范围。"
                    : "Uses exact 20°C literature constants from drop3d/surface_energy.py."}
                </p>
              </div>
              {DEMO_PROBES.map((p) => (
                <div key={p.key} className="space-y-1.5">
                  <div className="flex justify-between items-baseline text-xs">
                    <span className="font-medium text-zinc-800 dark:text-zinc-200">
                      {locale === "zh" ? p.nameZh : p.nameEn}
                    </span>
                    <span className="font-mono text-sm font-semibold text-optical">
                      {sfeAngles[p.key]}°
                    </span>
                  </div>
                  <input
                    type="range"
                    min={15}
                    max={125}
                    step={1}
                    value={sfeAngles[p.key]}
                    onChange={(e) => setSfeAngles((prev) => ({ ...prev, [p.key]: Number(e.target.value) }))}
                    className="lab-slider-theme"
                  />
                  <div className="text-[10.5px] font-mono text-zinc-500">
                    γ_L={p.total} · d={p.disp} · p={p.polar} (mN/m)
                  </div>
                </div>
              ))}
              <button
                type="button"
                onClick={() => setSfeAngles({ water: 75, diiodomethane: 45, ethylene_glycol: 52 })}
                className="w-full py-2 rounded-full border border-black/15 dark:border-white/15 text-xs text-zinc-700 dark:text-zinc-300 hover:bg-black/[0.04] dark:hover:bg-white/[0.08] transition-colors"
              >
                {locale === "zh" ? "恢复示例角度 (75° / 45° / 52°)" : "Reset Example (75° / 45° / 52°)"}
              </button>
            </div>

            <div className="lg:col-span-8 space-y-4">
              <div className="rounded-2xl bg-[#f5f5f7] dark:bg-titanium border border-black/[0.08] dark:border-white/[0.12] p-6 flex flex-wrap items-center justify-between gap-4">
                <div>
                  <div className="text-xs font-mono text-zinc-500 dark:text-zinc-400 uppercase tracking-wider mb-1">
                    {locale === "zh" ? "模型间离散范围（SFE Spread）" : "Inter-Model Spread"}
                  </div>
                  <div className="text-3xl sm:text-4xl font-mono font-bold text-zinc-900 dark:text-white">
                    {sfeResult.spread !== null ? `${sfeResult.spread.toFixed(1)} mJ/m²` : "—"}
                  </div>
                </div>
                <div className="text-right font-mono">
                  <div className="text-xs text-zinc-500">{locale === "zh" ? "有效模型区间" : "Valid Range"}</div>
                  <div className="text-lg font-semibold text-optical mt-0.5">
                    {sfeResult.minTotal !== null && sfeResult.maxTotal !== null
                      ? `${sfeResult.minTotal.toFixed(1)} – ${sfeResult.maxTotal.toFixed(1)} mJ/m²`
                      : "—"}
                  </div>
                </div>
              </div>

              <div className="rounded-[24px] bg-white dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] overflow-x-auto shadow-instrument dark:shadow-none">
                <table className="w-full text-left border-collapse text-xs sm:text-sm">
                  <thead>
                    <tr className="border-b border-black/[0.06] dark:border-white/[0.08] text-zinc-500 text-xs">
                      <th className="py-3.5 px-4 font-medium">{locale === "zh" ? "模型" : "Model"}</th>
                      <th className="py-3.5 px-3 font-medium text-right">γ_total</th>
                      <th className="py-3.5 px-3 font-medium text-right">γ_disp</th>
                      <th className="py-3.5 px-3 font-medium text-right">γ_polar</th>
                      <th className="py-3.5 px-3 font-medium text-right">RMS (°)</th>
                      <th className="py-3.5 px-4 font-medium">{locale === "zh" ? "说明" : "Note"}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sfeResult.rows.map((r) => (
                      <tr key={r.model} className="border-b border-black/[0.05] dark:border-white/[0.06] last:border-0">
                        <td className="py-3.5 px-4 font-semibold text-zinc-900 dark:text-white whitespace-nowrap">{r.model}</td>
                        <td className="py-3.5 px-3 text-right font-mono font-semibold text-optical">
                          {r.ok && r.total !== null ? r.total.toFixed(2) : "—"}
                        </td>
                        <td className="py-3.5 px-3 text-right font-mono text-zinc-700 dark:text-zinc-300">
                          {r.ok && r.dispersive !== null ? r.dispersive.toFixed(2) : "—"}
                        </td>
                        <td className="py-3.5 px-3 text-right font-mono text-zinc-700 dark:text-zinc-300">
                          {r.ok && r.polar !== null ? r.polar.toFixed(2) : "—"}
                        </td>
                        <td className="py-3.5 px-3 text-right font-mono text-zinc-500">
                          {r.ok && r.rmsDeg !== null ? r.rmsDeg.toFixed(2) : "—"}
                        </td>
                        <td className="py-3.5 px-4 text-xs">
                          <span className={r.ok ? "text-zinc-600 dark:text-zinc-300" : "text-red-500"}>
                            {locale === "zh" ? r.noteZh : r.noteEn}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
