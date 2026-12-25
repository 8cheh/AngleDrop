"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ChevronLeft,
  ChevronRight,
  ArrowDown,
  ShieldX,
  ShieldCheck,
  Sparkles,
  Play,
  Pause,
  RotateCcw,
  Droplets,
} from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { useTheme } from "@/lib/theme";
import { LiquidDropCanvas, type LiquidDropState } from "./LiquidDropCanvas";

interface ActMeta {
  index: number;
  code: string;
  labelZh: string;
  labelEn: string;
  eyebrowZh: string;
  eyebrowEn: string;
  titleZh: string;
  titleEn: string;
  subZh: string;
  subEn: string;
  theta: number;
  bond: number;
  pendant: number;
}

const ACTS: ActMeta[] = [
  {
    index: 0,
    code: "01",
    labelZh: "液态",
    labelEn: "Optics",
    eyebrowZh: "ANGLEDROP 1.3.1 · LIQUID PHYSICS",
    eyebrowEn: "ANGLEDROP 1.3.1 · LIQUID PHYSICS",
    titleZh: "重新定义接触角。",
    titleEn: "Interfacial physics, reimagined.",
    subZh: "轻点液滴激起毛细涟漪，拖拽实时改变曲率，拨动滚轮逐幕解构。",
    subEn: "Tap for capillary ripples. Drag to flex curvature. Scroll through seven acts.",
    theta: 108,
    bond: 0.14,
    pendant: 0,
  },
  {
    index: 1,
    code: "02",
    labelZh: "极性",
    labelEn: "Polarity",
    eyebrowZh: "02 · AUTO POLARITY SCAN",
    eyebrowEn: "02 · AUTO POLARITY SCAN",
    titleZh: "明暗极性，自动辨识。",
    titleEn: "Bright or dark. Detected automatically.",
    subZh: "光幕扫过反光基板双侧边缘，自动在暗背景亮液滴与亮背景暗液滴间切换。",
    subEn: "Scans upper reflective edges and switches automatically between light and dark drops.",
    theta: 112,
    bond: 0.18,
    pendant: 0,
  },
  {
    index: 2,
    code: "03",
    labelZh: "锁线",
    labelEn: "Laser",
    eyebrowZh: "03 · SIGNED TANGENT CONTINUITY",
    eyebrowEn: "03 · SIGNED TANGENT CONTINUITY",
    titleZh: "跨越 90°，绝不翻转。",
    titleEn: "Cross 90° without a sign flip.",
    subZh: "切线角全程不取 abs()，从亲水 55° 平滑呼吸到超疏水 150°。",
    subEn: "Signed atan2 without abs() glides continuously from 55° to 150°.",
    theta: 102,
    bond: 0.20,
    pendant: 0,
  },
  {
    index: 3,
    code: "04",
    labelZh: "重力",
    labelEn: "Gravity",
    eyebrowZh: "04 · GRAVITY DEFORMATION",
    eyebrowEn: "04 · GRAVITY DEFORMATION",
    titleZh: "圆拟合在重力下会撒谎。",
    titleEn: "Circles lie when gravity pulls.",
    subZh: "高 Bond 数压扁液滴，琥珀虚线等效球冠当场揭秘 −19° 系统偏差。",
    subEn: "High Bond numbers flatten drops — dashed caps expose −19° systematic error.",
    theta: 122,
    bond: 1.48,
    pendant: 0,
  },
  {
    index: 4,
    code: "05",
    labelZh: "微扰",
    labelEn: "±0.2px",
    eyebrowZh: "05 · LIVE PERTURBATION",
    eyebrowEn: "05 · LIVE PERTURBATION",
    titleZh: "0.2 像素，决定结论真伪。",
    titleEn: "0.2 pixels changes the verdict.",
    subZh: "拖动下方基线微调拨片，亲眼看切线在高接触角处的误差放大。",
    subEn: "Slide the live baseline detent below and watch tangent sensitivity spike.",
    theta: 138,
    bond: 0.30,
    pendant: 0,
  },
  {
    index: 5,
    code: "06",
    labelZh: "动态",
    labelEn: "Video",
    eyebrowZh: "06 · DYNAMIC SPREADING",
    eyebrowEn: "06 · DYNAMIC SPREADING",
    titleZh: "固定机位，逐帧锁定。",
    titleEn: "Locked baseline. 50,000 frames.",
    subZh: "铺展过程自动演示一次，完成后即可亲手拖动滑块回放任意时刻。",
    subEn: "Plays once on arrival, then hands control to you via the scrub slider.",
    theta: 92,
    bond: 0.26,
    pendant: 0,
  },
  {
    index: 6,
    code: "07",
    labelZh: "五门",
    labelEn: "5 Gates",
    eyebrowZh: "07 · HARD REFUSAL CONTRACT",
    eyebrowEn: "07 · HARD REFUSAL CONTRACT",
    titleZh: "越界即拒测，绝不编造数字。",
    titleEn: "Refuse by design. Never guess γ.",
    subZh: "点击按钮模拟病态 Bond 数，触发红宝石态并锁死 γ = None。",
    subEn: "Trigger an ill-conditioned Bond number to watch all gates lock γ to None.",
    theta: 112,
    bond: 0.34,
    pendant: 1,
  },
];

const VERNIER_TICKS = Array.from({ length: 37 }, (_, i) => i);

export function ScrollShowcase() {
  const { locale } = useLocale();
  const { theme } = useTheme();
  const [act, setAct] = useState(0);
  const [deltaYPx, setDeltaYPx] = useState(0);
  const [forceReject, setForceReject] = useState(false);
  const [autoPlay, setAutoPlay] = useState(false);
  // Act 6 动态铺展进度：只播一次（0 -> 1），完成后交权给用户自由拖动
  const [spreadProgress, setSpreadProgress] = useState(0);
  const spreadRafRef = useRef<number | null>(null);
  const spreadPlayedOnceRef = useRef(false);

  const actRef = useRef(0);
  const wheelLockRef = useRef(false);
  const wheelAccumRef = useRef(0);
  const touchStartYRef = useRef<number | null>(null);

  const dropStateRef = useRef<LiquidDropState>({
    act: 0,
    thetaDeg: ACTS[0].theta,
    bond: ACTS[0].bond,
    pendantMix: 0,
    refusalMix: 0,
    deltaYPx: 0,
    spreadProgress: 0,
    dripTriggerId: 0,
    dragThetaOffset: 0,
    dragBondOffset: 0,
    theme,
    locale,
  });

  // 支持 URL ?act=0..6 直达指定幕次（便于分享与逐幕验收）
  useEffect(() => {
    try {
      const q = new URLSearchParams(window.location.search).get("act");
      if (q !== null) {
        const parsed = parseInt(q, 10);
        if (!Number.isNaN(parsed) && parsed >= 0 && parsed < ACTS.length) {
          setAct(parsed);
          actRef.current = parsed;
          if (parsed === 5) setSpreadProgress(1);
        }
      }
    } catch {
      // 忽略
    }
  }, []);

  const playSpreadOnce = useCallback(() => {
    if (spreadRafRef.current) cancelAnimationFrame(spreadRafRef.current);
    setSpreadProgress(0);
    const start = performance.now();
    const duration = 2600;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      setSpreadProgress(eased);
      if (t < 1) {
        spreadRafRef.current = requestAnimationFrame(tick);
      } else {
        spreadRafRef.current = null;
      }
    };
    spreadRafRef.current = requestAnimationFrame(tick);
  }, []);

  // 切入 Act 6 时仅自动播放一次，播完停在终态等待用户手动拉
  useEffect(() => {
    if (act === 5 && !spreadPlayedOnceRef.current) {
      spreadPlayedOnceRef.current = true;
      playSpreadOnce();
    }
    return () => {
      if (spreadRafRef.current && act !== 5) {
        cancelAnimationFrame(spreadRafRef.current);
        spreadRafRef.current = null;
      }
    };
  }, [act, playSpreadOnce]);

  useEffect(() => {
    const meta = ACTS[act];
    actRef.current = act;
    dropStateRef.current.act = act;
    dropStateRef.current.thetaDeg = meta.theta;
    dropStateRef.current.bond = meta.bond;
    dropStateRef.current.pendantMix = meta.pendant;
    dropStateRef.current.refusalMix = act === 6 && forceReject ? 1 : 0;
    dropStateRef.current.deltaYPx = act === 4 ? deltaYPx : 0;
    dropStateRef.current.spreadProgress = spreadProgress;
    dropStateRef.current.theme = theme;
    dropStateRef.current.locale = locale;
  }, [act, deltaYPx, forceReject, spreadProgress, theme, locale]);

  useEffect(() => {
    if (!autoPlay) return;
    const timer = window.setInterval(() => {
      setAct((prev) => (prev + 1) % ACTS.length);
      setForceReject(false);
      setDeltaYPx(0);
    }, 4800);
    return () => window.clearInterval(timer);
  }, [autoPlay]);

  const stepAct = useCallback((delta: number, manual = true) => {
    if (manual) setAutoPlay(false);
    const next = Math.max(0, Math.min(ACTS.length - 1, actRef.current + delta));
    if (next !== actRef.current) {
      actRef.current = next;
      setAct(next);
      if (next !== 6) setForceReject(false);
      if (next !== 4) setDeltaYPx(0);
    }
  }, []);

  const jumpToFilmstrip = useCallback(() => {
    setAutoPlay(false);
    document.getElementById("drop-journey")?.scrollIntoView({ behavior: "smooth" });
  }, []);

  useEffect(() => {
    const triggerDetent = (dir: 1 | -1) => {
      const fromAct = actRef.current;
      const toAct = Math.max(0, Math.min(ACTS.length - 1, fromAct + dir));
      // 跨座滴↔悬滴大形变（06 ↔ 07）放宽冷却到 950ms，让用户完整欣赏慢放转场！
      const cooldown = (fromAct === 5 && toAct === 6) || (fromAct === 6 && toAct === 5) ? 950 : 500;
      wheelLockRef.current = true;
      wheelAccumRef.current = 0;
      stepAct(dir, true);
      window.setTimeout(() => {
        wheelLockRef.current = false;
      }, cooldown);
    };

    const onWheel = (e: WheelEvent) => {
      if (window.scrollY > 36) return;
      const dir = e.deltaY > 0 ? 1 : -1;
      if (dir === 1 && actRef.current === ACTS.length - 1) return;
      if (dir === -1 && actRef.current === 0) return;

      e.preventDefault();
      if (wheelLockRef.current) return;
      wheelAccumRef.current += e.deltaY;
      if (Math.abs(wheelAccumRef.current) >= 26) {
        triggerDetent(wheelAccumRef.current > 0 ? 1 : -1);
      }
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (window.scrollY > 36) return;
      if (e.key === "ArrowDown" || e.key === "ArrowRight") {
        if (actRef.current < ACTS.length - 1) {
          e.preventDefault();
          if (!wheelLockRef.current) triggerDetent(1);
        }
      } else if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
        if (actRef.current > 0) {
          e.preventDefault();
          if (!wheelLockRef.current) triggerDetent(-1);
        }
      }
    };

    const onTouchStart = (e: TouchEvent) => {
      if (window.scrollY > 36) return;
      touchStartYRef.current = e.touches[0].clientY;
    };

    const onTouchMove = (e: TouchEvent) => {
      if (window.scrollY > 36 || touchStartYRef.current === null) return;
      const dy = touchStartYRef.current - e.touches[0].clientY;
      if (Math.abs(dy) < 38) return;
      if (dy > 0 && actRef.current === ACTS.length - 1) return;
      if (dy < 0 && actRef.current === 0) return;
      e.preventDefault();
      if (!wheelLockRef.current) {
        triggerDetent(dy > 0 ? 1 : -1);
        touchStartYRef.current = e.touches[0].clientY;
      }
    };

    window.addEventListener("wheel", onWheel, { passive: false });
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("touchstart", onTouchStart, { passive: true });
    window.addEventListener("touchmove", onTouchMove, { passive: false });

    return () => {
      window.removeEventListener("wheel", onWheel);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("touchstart", onTouchStart);
      window.removeEventListener("touchmove", onTouchMove);
    };
  }, [stepAct]);

  const current = ACTS[act];
  const isRefused = act === 6 && forceReject;
  const isPolarityAct = act === 1;
  const spreadAngle = 128 - spreadProgress * 60;

  return (
    <section
      id="showcase"
      className="relative h-[100svh] min-h-[700px] w-full overflow-hidden bg-white dark:bg-black select-none transition-colors duration-300"
    >
      <LiquidDropCanvas stateRef={dropStateRef} />

      {/* 顶部极简遥测与自动放映开关 */}
      <div className="absolute top-[66px] inset-x-5 sm:inset-x-10 flex items-center justify-between text-[11px] font-mono z-20 pointer-events-none">
        <div
          className={`flex items-center gap-2 px-2.5 py-1 rounded-full backdrop-blur-md ${
            isPolarityAct
              ? "bg-black/45 text-white border border-white/15"
              : "text-zinc-500 dark:text-zinc-400"
          }`}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full status-pulse ${
              isRefused ? "bg-[#ff3b30]" : "bg-[#14b8a6]"
            }`}
          />
          <span className={`font-semibold ${isPolarityAct ? "text-white" : "text-zinc-900 dark:text-zinc-100"}`}>
            {current.code} / 07
          </span>
          <span className="hidden sm:inline opacity-70">· WEBGL2 + RK4</span>
        </div>

        <div className="flex items-center gap-3 pointer-events-auto">
          <div
            className={`hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded-full ${
              isPolarityAct ? "bg-white/65 text-zinc-800 backdrop-blur-md" : "text-zinc-500 dark:text-zinc-400"
            }`}
          >
            <Sparkles className="w-3 h-3" />
            <span>{locale === "zh" ? "点击液滴激起涟漪 · 拖拽形变" : "Click for ripples · Drag to flex"}</span>
          </div>
          <button
            type="button"
            onClick={() => setAutoPlay((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-white/80 dark:bg-[#121216]/80 backdrop-blur-xl border border-black/10 dark:border-white/15 text-[11px] font-medium text-zinc-800 dark:text-zinc-200 hover:bg-white dark:hover:bg-white/15 transition-colors shadow-sm"
          >
            {autoPlay ? (
              <>
                <Pause className="w-3 h-3" />
                <span>{locale === "zh" ? "暂停放映" : "Pause"}</span>
              </>
            ) : (
              <>
                <Play className="w-3 h-3" />
                <span>{locale === "zh" ? "自动放映" : "Auto Play"}</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* 顶部安全带字幕（严格固定在 11%–29% 高度内，永不触碰针头/虚线/液滴！） */}
      <div className="pointer-events-none absolute inset-x-0 top-[11vh] sm:top-[11.5vh] px-5 text-center z-20">
        <AnimatePresence mode="wait">
          <motion.div
            key={`${current.index}-${locale}`}
            initial={{ opacity: 0, y: 18, scale: 0.97, filter: "blur(8px)" }}
            animate={{ opacity: 1, y: 0, scale: 1, filter: "blur(0px)" }}
            exit={{ opacity: 0, y: -14, scale: 1.02, filter: "blur(6px)" }}
            transition={{ duration: 0.44, ease: [0.22, 1, 0.36, 1] }}
            className={`max-w-[860px] mx-auto ${
              isPolarityAct ? "px-6 py-3.5 rounded-3xl bg-black/55 backdrop-blur-xl border border-white/15 text-white" : ""
            }`}
          >
            <div
              className={`text-[10.5px] font-mono uppercase tracking-[0.22em] mb-2 ${
                isPolarityAct ? "text-zinc-300" : "text-zinc-500 dark:text-zinc-400"
              }`}
            >
              {locale === "zh" ? current.eyebrowZh : current.eyebrowEn}
            </div>
            <h1
              className={`text-[30px] sm:text-[48px] lg:text-[58px] font-bold tracking-[-0.04em] leading-[1.18] ${
                isPolarityAct ? "text-white" : "apple-headline-gradient"
              }`}
            >
              {locale === "zh" ? current.titleZh : current.titleEn}
            </h1>
            <p
              className={`mt-2.5 text-[13px] sm:text-[15px] max-w-[540px] mx-auto leading-[1.6] ${
                isPolarityAct ? "text-zinc-200" : "text-zinc-600 dark:text-zinc-400"
              }`}
            >
              {locale === "zh" ? current.subZh : current.subEn}
            </p>
          </motion.div>
        </AnimatePresence>
      </div>

      {/* 剧场内嵌互动微控件（Act 5 基线微扰 / Act 6 手动铺展滑块 / Act 7 随水滴下坠拉片 + 红宝石拒测） */}
      <div className="absolute inset-x-0 bottom-[118px] sm:bottom-[124px] flex justify-center px-4 z-20 pointer-events-none">
        <AnimatePresence mode="wait">
          {act === 4 && (
            <motion.div
              key="act5-ctrl"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 8 }}
              className="pointer-events-auto flex flex-wrap items-center gap-3 px-4 py-2.5 rounded-full bg-white/90 dark:bg-[#121216]/90 backdrop-blur-2xl border border-black/10 dark:border-white/[0.14] shadow-xl"
            >
              <span className="text-[11px] font-mono text-zinc-500 dark:text-zinc-400">Δy</span>
              <input
                type="range"
                min={-3}
                max={3}
                step={0.1}
                value={deltaYPx}
                onChange={(e) => setDeltaYPx(Number(e.target.value))}
                className="w-32 sm:w-44 lab-slider-theme"
                aria-label="Baseline perturbation"
              />
              <span className="text-xs font-mono font-semibold text-amber-600 dark:text-amber-300 w-14 text-right">
                {deltaYPx > 0 ? "+" : ""}
                {deltaYPx.toFixed(1)}px
              </span>
              <button
                type="button"
                onClick={() => setDeltaYPx((v) => (Math.abs(v - 0.2) < 0.05 ? -0.2 : 0.2))}
                className="px-2.5 py-1 rounded-full bg-black/[0.06] dark:bg-white/[0.08] hover:bg-black/[0.12] dark:hover:bg-white/[0.16] text-[11px] font-mono text-zinc-900 dark:text-white transition-colors"
              >
                ±0.2px
              </button>
            </motion.div>
          )}

          {act === 5 && (
            <motion.div
              key="act6-ctrl"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 8 }}
              className="pointer-events-auto flex flex-wrap items-center gap-3 px-4 py-2.5 rounded-full bg-white/90 dark:bg-[#121216]/90 backdrop-blur-2xl border border-black/10 dark:border-white/[0.14] shadow-xl"
            >
              <span className="text-[11px] font-mono text-zinc-500 dark:text-zinc-400">
                {locale === "zh" ? "铺展进度" : "Spread"}
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={spreadProgress}
                onChange={(e) => {
                  if (spreadRafRef.current) {
                    cancelAnimationFrame(spreadRafRef.current);
                    spreadRafRef.current = null;
                  }
                  setSpreadProgress(Number(e.target.value));
                }}
                className="w-32 sm:w-48 lab-slider-theme"
                aria-label="Spreading progress"
              />
              <span className="text-xs font-mono font-semibold text-zinc-900 dark:text-white w-12 text-right tabular-nums">
                {spreadAngle.toFixed(0)}°
              </span>
              <button
                type="button"
                onClick={playSpreadOnce}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-black/[0.06] dark:bg-white/[0.08] hover:bg-black/[0.12] dark:hover:bg-white/[0.16] text-[11px] font-medium text-zinc-900 dark:text-white transition-colors"
              >
                <RotateCcw className="w-3 h-3" />
                <span>{locale === "zh" ? "重播" : "Replay"}</span>
              </button>
            </motion.div>
          )}

          {act === 6 && (
            <motion.div
              key="act7-ctrl"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 8 }}
              className="pointer-events-auto flex flex-wrap items-center justify-center gap-2.5"
            >
              <button
                type="button"
                onClick={jumpToFilmstrip}
                className="inline-flex items-center gap-2 h-10 px-5 rounded-full text-xs sm:text-sm font-semibold border backdrop-blur-2xl bg-zinc-900 text-white border-zinc-900 dark:bg-white dark:text-black dark:border-white hover:opacity-90 transition-all shadow-lg"
              >
                <Droplets className="w-4 h-4" />
                <span>{locale === "zh" ? "随水滴下坠拉片 ↓" : "Follow Drop Filmstrip ↓"}</span>
              </button>

              <button
                type="button"
                onClick={() => setForceReject((v) => !v)}
                className={`inline-flex items-center gap-2 h-10 px-5 rounded-full text-xs sm:text-sm font-semibold border backdrop-blur-2xl transition-all shadow-lg ${
                  forceReject
                    ? "bg-red-500/15 border-red-500/60 text-red-700 dark:text-red-200 shadow-[0_0_28px_rgba(255,59,48,0.28)]"
                    : "bg-white/90 dark:bg-[#121216]/90 border-black/10 dark:border-white/[0.16] text-zinc-900 dark:text-white hover:bg-white dark:hover:bg-white/[0.14]"
                }`}
              >
                {forceReject ? (
                  <>
                    <ShieldX className="w-4 h-4 text-[#ff3b30]" />
                    <span>
                      {locale === "zh" ? "已触发硬拒测 · γ = None（点击恢复）" : "REJECTED · γ = None (Click to reset)"}
                    </span>
                  </>
                ) : (
                  <>
                    <ShieldCheck className="w-4 h-4 text-[#14b8a6]" />
                    <span>
                      {locale === "zh" ? "模拟病态 Bo · 触发红宝石硬拒测" : "Simulate bad Bo · Trigger Hard Reject"}
                    </span>
                  </>
                )}
              </button>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* 底部 Leica / Apple 机械游标卡尺拨片栏 */}
      <div className="absolute bottom-4 sm:bottom-5 inset-x-0 flex flex-col items-center gap-2 px-3 z-30">
        <div className="hidden sm:flex relative items-end justify-center w-[320px] h-3.5 overflow-hidden pointer-events-none">
          <motion.div
            animate={{ x: (3 - act) * 24 }}
            transition={{ type: "spring", stiffness: 280, damping: 28 }}
            className="flex items-end gap-[7px]"
          >
            {VERNIER_TICKS.map((tick) => {
              const major = tick % 5 === 0;
              return (
                <span
                  key={tick}
                  className={`block w-px rounded-full ${
                    major ? "h-3 bg-zinc-700/70 dark:bg-white/60" : "h-1.5 bg-zinc-400/50 dark:bg-white/25"
                  }`}
                />
              );
            })}
          </motion.div>
          <span className="absolute bottom-0 left-1/2 -translate-x-1/2 w-[2px] h-3.5 rounded-full bg-optical shadow-[0_0_8px_rgba(0,113,227,0.75)]" />
        </div>

        <div className="flex items-center gap-1 sm:gap-2 px-2 sm:px-3 py-1.5 rounded-full bg-white/85 dark:bg-[#121216]/85 backdrop-blur-2xl border border-black/[0.10] dark:border-white/[0.13] shadow-[0_14px_40px_rgba(0,0,0,0.12)] dark:shadow-[0_16px_48px_rgba(0,0,0,0.72)] max-w-full overflow-x-auto">
          <button
            type="button"
            onClick={() => stepAct(-1, true)}
            disabled={act === 0}
            className="w-7 h-7 rounded-full flex items-center justify-center text-zinc-600 dark:text-zinc-300 hover:text-black dark:hover:text-white hover:bg-black/[0.06] dark:hover:bg-white/10 disabled:opacity-25 transition-colors shrink-0"
            aria-label={locale === "zh" ? "上一幕" : "Previous act"}
          >
            <ChevronLeft className="w-4 h-4" />
          </button>

          <div className="flex items-center gap-0.5">
            {ACTS.map((item) => {
              const active = act === item.index;
              return (
                <button
                  key={item.index}
                  type="button"
                  onClick={() => stepAct(item.index - act, true)}
                  className={`relative px-2 sm:px-2.5 py-1.5 rounded-full text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active ? "text-white dark:text-black" : "text-zinc-600 dark:text-zinc-400 hover:text-black dark:hover:text-white"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="actDialPill"
                      transition={{ type: "spring", stiffness: 460, damping: 32 }}
                      className="absolute inset-0 rounded-full bg-zinc-900 dark:bg-white shadow-sm"
                    />
                  )}
                  <span className="relative z-10 flex items-center gap-1 font-mono">
                    <span>{item.code}</span>
                    <span className="hidden md:inline font-sans">
                      {locale === "zh" ? item.labelZh : item.labelEn}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => (act === ACTS.length - 1 ? jumpToFilmstrip() : stepAct(1, true))}
            className="w-7 h-7 rounded-full flex items-center justify-center text-zinc-600 dark:text-zinc-300 hover:text-black dark:hover:text-white hover:bg-black/[0.06] dark:hover:bg-white/10 transition-colors shrink-0"
            aria-label={locale === "zh" ? "下一幕" : "Next act"}
          >
            <ChevronRight className="w-4 h-4" />
          </button>

          <span className="hidden lg:block w-px h-4 bg-black/10 dark:bg-white/15 mx-0.5 shrink-0" />

          <button
            type="button"
            onClick={jumpToFilmstrip}
            className="hidden lg:inline-flex items-center gap-1 px-3 py-1 rounded-full text-[11.5px] font-medium text-zinc-700 dark:text-zinc-200 hover:text-black dark:hover:text-white hover:bg-black/[0.06] dark:hover:bg-white/10 transition-colors whitespace-nowrap shrink-0"
          >
            <span>{locale === "zh" ? "水滴拉片" : "Drop Film"}</span>
            <ArrowDown className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </section>
  );
}
