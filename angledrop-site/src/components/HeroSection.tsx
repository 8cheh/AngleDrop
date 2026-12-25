"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Sun, Moon, Layers, ShieldCheck, Terminal } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { solveSessileYoungLaplace } from "@/lib/physics";

const PRESET_ANGLES = [35, 90, 125, 158];

export function HeroSection() {
  const { locale } = useLocale();
  const [thetaDeg, setThetaDeg] = useState(112);
  const [bond, setBond] = useState(0.35);
  const [polarity, setPolarity] = useState<"dark_drop" | "bright_drop">("bright_drop");
  const [showReflection, setShowReflection] = useState(true);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ width: 640, height: 390 });

  const [solveMs, setSolveMs] = useState(0.45);

  const sol = useMemo(() => {
    return solveSessileYoungLaplace(thetaDeg, bond, 240);
  }, [thetaDeg, bond]);

  useEffect(() => {
    const t0 = performance.now();
    solveSessileYoungLaplace(thetaDeg, bond, 240);
    const t1 = performance.now();
    setSolveMs(Math.max(0.05, t1 - t0));
  }, [thetaDeg, bond]);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) setSize({ width: rect.width, height: rect.height });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const { width, height } = size;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isBrightDrop = polarity === "bright_drop";
    const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
    if (isBrightDrop) {
      bgGrad.addColorStop(0, "#050507");
      bgGrad.addColorStop(0.72, "#111115");
      bgGrad.addColorStop(1, "#040406");
    } else {
      bgGrad.addColorStop(0, "#eceef2");
      bgGrad.addColorStop(0.72, "#f8f9fb");
      bgGrad.addColorStop(1, "#dfe3ea");
    }
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = isBrightDrop ? "rgba(255,255,255,0.045)" : "rgba(0,0,0,0.045)";
    ctx.lineWidth = 1;
    for (let x = 32; x < width; x += 32) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, height);
      ctx.stroke();
    }
    for (let y = 32; y < height; y += 32) {
      ctx.beginPath();
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(width, y + 0.5);
      ctx.stroke();
    }

    const maxR = Math.max(...sol.points.map((p) => p.r), 0.1);
    const maxZ = Math.max(sol.height, 0.1);
    const baseY = showReflection ? height * 0.69 : height * 0.77;
    const cx = width * 0.5;
    // 同时限制高度和半宽（保证 18° 极平亲水液滴也不越界挤掉右侧角度标签）
    const scale = Math.min((baseY - 66) / maxZ, (width * 0.28) / maxR);
    const toScreenX = (r: number) => cx + r * scale;

    ctx.fillStyle = isBrightDrop ? "#151519" : "#d4d8e0";
    ctx.fillRect(0, baseY, width, height - baseY);

    const buildDropPath = (mirror: boolean) => {
      ctx.beginPath();
      const pts = sol.points;
      const sy = (zDown: number) =>
        mirror ? baseY + (sol.height - zDown) * scale : baseY - (sol.height - zDown) * scale;
      ctx.moveTo(toScreenX(pts[pts.length - 1].r), sy(pts[pts.length - 1].z));
      for (let i = pts.length - 2; i >= 0; i--) ctx.lineTo(toScreenX(pts[i].r), sy(pts[i].z));
      for (let i = 1; i < pts.length; i++) ctx.lineTo(toScreenX(-pts[i].r), sy(pts[i].z));
      ctx.closePath();
    };

    if (showReflection) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, baseY, width, height - baseY);
      ctx.clip();
      ctx.globalAlpha = 0.22;
      buildDropPath(true);
      const refG = ctx.createLinearGradient(0, baseY, 0, baseY + sol.height * scale * 0.78);
      refG.addColorStop(0, isBrightDrop ? "rgba(255,255,255,0.6)" : "rgba(24,24,27,0.55)");
      refG.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = refG;
      ctx.fill();
      ctx.restore();
    }

    if (Math.abs(sol.circleBiasDeg) > 0.25) {
      const capTheta = (sol.circleFitAngleDeg * Math.PI) / 180;
      const rc = sol.rContact * scale;
      const h = sol.height * scale;
      const Rcap = (rc * rc + h * h) / (2 * h);
      const centerY = baseY - (h - Rcap);
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = isBrightDrop ? "rgba(245,158,11,0.75)" : "rgba(217,119,6,0.75)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(cx, centerY, Rcap, Math.PI * 0.5 - capTheta, Math.PI * 0.5 + capTheta, true);
      ctx.stroke();
      ctx.restore();
    }

    buildDropPath(false);
    const dropGrad = ctx.createRadialGradient(
      cx - maxR * scale * 0.24,
      baseY - sol.height * scale * 0.62,
      scale * 0.05,
      cx,
      baseY - sol.height * scale * 0.35,
      Math.max(maxR, sol.height) * scale * 1.15
    );
    if (isBrightDrop) {
      dropGrad.addColorStop(0, "rgba(255,255,255,0.92)");
      dropGrad.addColorStop(0.32, "rgba(180,192,210,0.58)");
      dropGrad.addColorStop(0.75, "rgba(63,68,78,0.62)");
      dropGrad.addColorStop(1, "rgba(18,18,22,0.92)");
    } else {
      dropGrad.addColorStop(0, "rgba(110,120,136,0.28)");
      dropGrad.addColorStop(0.45, "rgba(38,42,48,0.78)");
      dropGrad.addColorStop(1, "rgba(10,10,12,0.97)");
    }
    ctx.fillStyle = dropGrad;
    ctx.fill();
    buildDropPath(false);
    ctx.strokeStyle = isBrightDrop ? "rgba(255,255,255,0.78)" : "#18181b";
    ctx.lineWidth = 1.7;
    ctx.stroke();

    ctx.strokeStyle = "#0071e3";
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    ctx.moveTo(20, baseY);
    ctx.lineTo(width - 20, baseY);
    ctx.stroke();

    const lx = toScreenX(-sol.rContact);
    const rx = toScreenX(sol.rContact);
    const tanLen = Math.min(82, Math.max(54, width * 0.13));
    const phiRad = (sol.thetaDeg * Math.PI) / 180;
    const rdx = -Math.cos(phiRad);
    const rdy = -Math.sin(phiRad);
    const ldx = Math.cos(phiRad);
    const ldy = -Math.sin(phiRad);

    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.3;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(rx, baseY);
    ctx.lineTo(rx + rdx * tanLen, baseY + rdy * tanLen);
    ctx.moveTo(lx, baseY);
    ctx.lineTo(lx + ldx * tanLen, baseY + ldy * tanLen);
    ctx.stroke();

    [lx, rx].forEach((px) => {
      ctx.beginPath();
      ctx.arc(px, baseY, 7, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(20,184,166,0.22)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(px, baseY, 4, 0, Math.PI * 2);
      ctx.fillStyle = "#14b8a6";
      ctx.fill();
      ctx.strokeStyle = isBrightDrop ? "#000" : "#fff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });

    ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    const labelText = `${sol.thetaDeg.toFixed(1)}°`;
    const tw = ctx.measureText(labelText).width + 14;
    const boxX = Math.min(width - tw - 14, Math.max(14, rx + 26 - tw / 2));
    const boxY = Math.max(44, Math.min(baseY - 28, baseY + rdy * 52 - 12));
    ctx.fillStyle = isBrightDrop ? "rgba(9,9,11,0.88)" : "rgba(255,255,255,0.92)";
    ctx.strokeStyle = "rgba(245,158,11,0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(boxX, boxY, tw, 22, 999);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = isBrightDrop ? "#fcd34d" : "#b45309";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(labelText, boxX + tw / 2, boxY + 11.5);

    if (cursor) {
      ctx.save();
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = isBrightDrop ? "rgba(45,212,191,0.38)" : "rgba(0,113,227,0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cursor.x, 0);
      ctx.lineTo(cursor.x, height);
      ctx.moveTo(0, cursor.y);
      ctx.lineTo(width, cursor.y);
      ctx.stroke();
      ctx.restore();
    }

    ctx.textAlign = "left";
    ctx.font = "500 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = isBrightDrop ? "rgba(212,212,216,0.78)" : "rgba(63,63,70,0.85)";
    ctx.fillText(`t_r=${sol.trRight.toFixed(3)}  t_z=${sol.tzRight.toFixed(3)}  Bo=${sol.bond.toFixed(2)}`, 16, 20);
    if (Math.abs(sol.circleBiasDeg) > 0.25) {
      ctx.textAlign = "right";
      ctx.fillStyle = isBrightDrop ? "#fbbf24" : "#b45309";
      ctx.fillText(
        locale === "zh"
          ? `虚线: 等效球冠 (${sol.circleBiasDeg > 0 ? "+" : ""}${sol.circleBiasDeg.toFixed(1)}°)`
          : `Dashed: cap (${sol.circleBiasDeg > 0 ? "+" : ""}${sol.circleBiasDeg.toFixed(1)}°)`,
        width - 16,
        20
      );
    }
    ctx.textAlign = "left";
    ctx.fillStyle = "#0071e3";
    ctx.fillText(locale === "zh" ? "固-液基线 z = 0" : "Substrate baseline z = 0", 22, baseY + 18);
  }, [sol, polarity, showReflection, size, locale, cursor]);

  const wettingState =
    thetaDeg < 90
      ? locale === "zh"
        ? "亲水表面"
        : "Hydrophilic"
      : thetaDeg < 150
        ? locale === "zh"
          ? "疏水表面"
          : "Hydrophobic"
        : locale === "zh"
          ? "超疏水表面"
          : "Superhydrophobic";

  return (
    <section
      id="tech-specs"
      className="relative py-20 sm:py-28 bg-[#f5f5f7] dark:bg-black border-t border-black/[0.06] dark:border-white/[0.06] overflow-hidden transition-colors duration-300"
    >
      <div className="absolute inset-0 optical-grid-theme pointer-events-none opacity-75" />
      <div className="relative max-w-[1380px] mx-auto px-4 sm:px-8 grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-center">
        <div className="lg:col-span-5 min-w-0">
          <div className="inline-flex items-center gap-2 text-[11px] font-mono uppercase tracking-[0.2em] text-zinc-500 dark:text-zinc-400 mb-3">
            <Terminal className="w-3.5 h-3.5" />
            <span>{locale === "zh" ? "TECH SPEC 01 · 实时仪控台" : "TECH SPEC 01 · LIVE GONIOMETER"}</span>
          </div>
          <h2 className="text-[30px] sm:text-[42px] font-bold tracking-[-0.036em] leading-[1.18] apple-headline-gradient">
            {locale === "zh" ? "全参数实时 Young–Laplace 求解器" : "Interactive Young–Laplace Console"}
          </h2>
          <p className="mt-4 text-[15px] leading-[1.72] text-zinc-600 dark:text-zinc-400 max-w-[500px]">
            {locale === "zh"
              ? "浏览器端直接运行 4 阶 Runge–Kutta 积分方程组，完整还原 AngleDrop Studio 的亮暗极性、反光基板上沿定位与无 abs 签名切线角。移入画布自动激活十字准星。"
              : "Runs pure 4th-order Runge–Kutta integration live in your browser, mirroring Studio’s polarity switch, reflection plane, and signed tangents."}
          </p>

          <div className="mt-7 grid grid-cols-2 gap-3 font-mono">
            {[
              { k: "SOLVER", v: "RK4 ODE", sub: `${solveMs.toFixed(2)} ms` },
              { k: "RANGE", v: "18°–165°", sub: "No abs() flip" },
              { k: "DESKTOP", v: "77.8 MB", sub: "Win x64 Offline" },
              { k: "RUNTIME", v: "0 Torch", sub: "NumPy + SciPy" },
            ].map((item) => (
              <div
                key={item.k}
                className="rounded-2xl bg-white dark:bg-titanium border border-black/[0.07] dark:border-white/[0.08] px-4 py-3.5 shadow-instrument dark:shadow-none"
              >
                <div className="text-[10px] tracking-[0.14em] text-zinc-400 dark:text-zinc-500">{item.k}</div>
                <div className="text-lg font-bold text-zinc-900 dark:text-white mt-0.5">{item.v}</div>
                <div className="text-[11px] text-optical">{item.sub}</div>
              </div>
            ))}
          </div>

          <div className="mt-5 flex items-center gap-2 text-[11.5px] text-zinc-500 dark:text-zinc-400">
            <ShieldCheck className="w-4 h-4 text-teal-600 dark:text-teal-400 shrink-0" />
            <span>
              {locale === "zh"
                ? "默认生产路径为纯物理算法；0.1° 为研发目标，未经实物标样验收。"
                : "Default production path is pure physics; 0.1° is an R&D target."}
            </span>
          </div>
        </div>

        <div className="lg:col-span-7 min-w-0">
          <div className="rounded-[24px] bg-white dark:bg-titanium border border-black/[0.08] dark:border-white/[0.10] shadow-instrument-lg dark:shadow-instrument-lg-dark overflow-hidden">
            <div className="px-5 py-3.5 border-b border-black/[0.06] dark:border-white/[0.08] flex flex-wrap items-center justify-between gap-2 bg-zinc-50/80 dark:bg-black/40">
              <div className="flex items-center gap-2.5">
                <div className="flex gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-zinc-300 dark:bg-white/15" />
                  <span className="w-2.5 h-2.5 rounded-full bg-zinc-300 dark:bg-white/15" />
                  <span className="w-2.5 h-2.5 rounded-full bg-zinc-300 dark:bg-white/15" />
                </div>
                <span className="text-xs font-mono text-zinc-600 dark:text-zinc-300">goniometer://sessile-rk4</span>
                <span className="px-2 py-0.5 rounded-full text-[10.5px] font-medium bg-optical/10 border border-optical/25 text-optical">
                  {wettingState}
                </span>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setPolarity((p) => (p === "dark_drop" ? "bright_drop" : "dark_drop"))}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-medium border border-black/10 dark:border-white/15 text-zinc-700 dark:text-zinc-200 hover:bg-black/[0.05] dark:hover:bg-white/10 transition-colors"
                >
                  {polarity === "dark_drop" ? (
                    <>
                      <Moon className="w-3.5 h-3.5" />
                      <span>{locale === "zh" ? "暗液滴" : "Dark"}</span>
                    </>
                  ) : (
                    <>
                      <Sun className="w-3.5 h-3.5 text-amber-500" />
                      <span>{locale === "zh" ? "亮液滴" : "Bright"}</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => setShowReflection((v) => !v)}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-medium border transition-colors ${
                    showReflection
                      ? "bg-zinc-900 text-white border-zinc-900 dark:bg-white dark:text-black dark:border-white"
                      : "border-black/10 dark:border-white/15 text-zinc-500 dark:text-zinc-400"
                  }`}
                >
                  <Layers className="w-3.5 h-3.5" />
                  <span>{locale === "zh" ? "倒影" : "Reflect"}</span>
                </button>
              </div>
            </div>

            <div
              ref={wrapRef}
              className="relative w-full h-[330px] sm:h-[385px] cursor-crosshair"
              onMouseMove={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                setCursor({ x: e.clientX - rect.left, y: e.clientY - rect.top });
              }}
              onMouseLeave={() => setCursor(null)}
            >
              <canvas ref={canvasRef} className="block w-full h-full" />
              {cursor && (
                <div className="absolute bottom-3 right-3 px-2 py-0.5 rounded-full bg-black/75 border border-teal-400/35 text-[10.5px] font-mono text-teal-300 pointer-events-none">
                  x={cursor.x.toFixed(0)} y={cursor.y.toFixed(0)}
                </div>
              )}
            </div>

            <div className="px-5 py-2.5 border-t border-black/[0.06] dark:border-white/[0.06] bg-zinc-50 dark:bg-black/35 flex flex-wrap items-center justify-between gap-2 text-[11.5px] text-zinc-500 dark:text-zinc-400">
              <div className="flex items-center gap-4">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3.5 h-[2.5px] rounded-full bg-[#0071e3]" />
                  {locale === "zh" ? "基线" : "Baseline"}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3.5 h-[2.5px] rounded-full bg-[#f59e0b]" />
                  {locale === "zh" ? "切线" : "Tangent"}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-[#14b8a6]" />
                  {locale === "zh" ? "接触点" : "Contact pt"}
                </span>
              </div>
              <div className="font-mono text-zinc-700 dark:text-zinc-300">
                H/W={sol.hwRatio.toFixed(3)} · Cap={sol.circleFitAngleDeg.toFixed(1)}°
              </div>
            </div>

            <div className="p-5 border-t border-black/[0.06] dark:border-white/[0.08] grid grid-cols-1 sm:grid-cols-2 gap-5 bg-white dark:bg-[#0d0d10]">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <label htmlFor="hero-theta" className="text-xs font-medium text-zinc-600 dark:text-zinc-300">
                    {locale === "zh" ? "接触角 θ（RK4 实时求解）" : "Contact Angle θ (RK4)"}
                  </label>
                  <span className="text-sm font-mono font-semibold text-zinc-900 dark:text-white">
                    {thetaDeg.toFixed(0)}°
                  </span>
                </div>
                <input
                  id="hero-theta"
                  type="range"
                  min={18}
                  max={165}
                  step={1}
                  value={thetaDeg}
                  onChange={(e) => setThetaDeg(Number(e.target.value))}
                  className="lab-slider-theme"
                />
                <div className="flex items-center gap-1.5 mt-2.5">
                  {PRESET_ANGLES.map((a) => (
                    <button
                      key={a}
                      type="button"
                      onClick={() => setThetaDeg(a)}
                      className={`px-2.5 py-0.5 rounded-full text-[11px] font-mono font-medium transition-colors ${
                        thetaDeg === a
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
                  <label htmlFor="hero-bond" className="text-xs font-medium text-zinc-600 dark:text-zinc-300">
                    {locale === "zh" ? "重力 Bond 数 (Bo)" : "Gravity Bond Number (Bo)"}
                  </label>
                  <span className="text-sm font-mono font-semibold text-zinc-900 dark:text-white">
                    {bond.toFixed(2)}
                  </span>
                </div>
                <input
                  id="hero-bond"
                  type="range"
                  min={0}
                  max={1.8}
                  step={0.05}
                  value={bond}
                  onChange={(e) => setBond(Number(e.target.value))}
                  className="lab-slider-theme"
                />
                <p className="text-[11px] text-zinc-500 dark:text-zinc-400 mt-2">
                  {locale === "zh"
                    ? `圆拟合系统偏差 ${sol.circleBiasDeg > 0 ? "+" : ""}${sol.circleBiasDeg.toFixed(2)}°`
                    : `Cap fit bias: ${sol.circleBiasDeg > 0 ? "+" : ""}${sol.circleBiasDeg.toFixed(2)}°`}
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
