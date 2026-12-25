"use client";

import React, { useEffect, useState } from "react";
import { Menu, X, Github, Globe, Sun, Moon } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { useTheme } from "@/lib/theme";
import { REPO_URL } from "@/data/content";

export function BrandLogo({ className = "w-5 h-6" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 36 40"
      aria-hidden="true"
      className={className}
      style={{ filter: "drop-shadow(0 0 6px rgba(0, 113, 227, 0.35))" }}
    >
      <defs>
        <linearGradient id="navWaterUnified" x1="0" y1="0" x2="0.5" y2="1">
          <stop offset="0%" stopColor="#7dd3fc" />
          <stop offset="70%" stopColor="#0071e3" />
          <stop offset="100%" stopColor="#0044aa" />
        </linearGradient>
      </defs>
      <path
        d="M18 1C15 8 3 16 3 25a15 14 0 1 0 30 0C33 16 21 8 18 1Z"
        fill="url(#navWaterUnified)"
      />
      <path
        d="M8 26a10 10 0 0 0 12 8"
        stroke="white"
        strokeWidth="2.6"
        strokeLinecap="round"
        fill="none"
      />
    </svg>
  );
}

const NAV_ITEMS = [
  { href: "#showcase", zh: "剧场", en: "Showcase" },
  { href: "#drop-journey", zh: "拉片", en: "Filmstrip" },
  { href: "#bento", zh: "亮点", en: "Highlights" },
  { href: "#tech-specs", zh: "仪控台", en: "Lab" },
  { href: "#pipeline", zh: "算法", en: "Pipeline" },
  { href: "#science-lab", zh: "科学核心", en: "Science" },
  { href: "#simulator", zh: "仿真器", en: "Simulator" },
  { href: "#benchmarks", zh: "基准", en: "Benchmarks" },
  { href: "#research", zh: "科研", en: "Research" },
];

export function Navbar() {
  const { locale, setLocale } = useLocale();
  const { theme, toggleTheme } = useTheme();
  const [scrolled, setScrolled] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 18);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <header
      className={`fixed top-0 inset-x-0 z-50 transition-all duration-300 ${
        scrolled
          ? "bg-white/85 dark:bg-black/85 backdrop-blur-2xl border-b border-black/[0.08] dark:border-white/[0.10]"
          : "bg-white/60 dark:bg-black/50 backdrop-blur-md border-b border-transparent dark:border-white/[0.04]"
      }`}
    >
      <nav className="max-w-[1400px] mx-auto px-4 sm:px-8 h-[56px] flex items-center justify-between gap-2 sm:gap-4">
        <a
          href="#showcase"
          className="flex items-center gap-2 shrink-0 group focus:outline-none"
        >
          <BrandLogo className="w-5 h-6 transition-transform group-hover:scale-105" />
          <div className="flex items-baseline gap-2">
            <span className="text-[17px] sm:text-[18px] font-semibold tracking-[-0.03em] text-zinc-900 dark:text-white">
              AngleDrop
            </span>
            <span className="hidden sm:inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono text-zinc-600 dark:text-zinc-300 bg-black/[0.05] dark:bg-white/[0.08] border border-black/[0.08] dark:border-white/[0.14]">
              1.3.1
            </span>
          </div>
        </a>

        {/* Apple-style minimalist center links */}
        <div className="hidden xl:flex items-center gap-0.5">
          {NAV_ITEMS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="px-3 py-1 rounded-full text-[12.5px] font-medium text-zinc-600 dark:text-zinc-300 hover:text-black dark:hover:text-white hover:bg-black/[0.05] dark:hover:bg-white/[0.08] transition-colors whitespace-nowrap"
            >
              {locale === "zh" ? item.zh : item.en}
            </a>
          ))}
        </div>

        {/* Right controls: Theme Toggle + Locale + GitHub + Download */}
        <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
          {/* 黑白双主题切换按钮 */}
          <button
            type="button"
            onClick={toggleTheme}
            className="w-8 h-8 rounded-full inline-flex items-center justify-center bg-black/[0.05] dark:bg-white/[0.07] border border-black/[0.08] dark:border-white/[0.12] text-zinc-700 dark:text-zinc-200 hover:bg-black/[0.09] dark:hover:bg-white/[0.14] transition-colors overflow-hidden"
            aria-label={
              theme === "dark"
                ? locale === "zh"
                  ? "切换为浅色主题"
                  : "Switch to light theme"
                : locale === "zh"
                  ? "切换为暗黑主题"
                  : "Switch to dark theme"
            }
            title={
              theme === "dark"
                ? locale === "zh"
                  ? "浅色模式"
                  : "Light mode"
                : locale === "zh"
                  ? "暗黑模式"
                  : "Dark mode"
            }
          >
            {theme === "dark" ? (
              <Sun className="w-3.5 h-3.5 text-amber-300" />
            ) : (
              <Moon className="w-3.5 h-3.5 text-zinc-700" />
            )}
          </button>

          <div
            className="inline-flex items-center bg-black/[0.05] dark:bg-white/[0.06] p-0.5 rounded-full border border-black/[0.08] dark:border-white/[0.12]"
            role="group"
            aria-label={locale === "zh" ? "语言切换" : "Language switcher"}
          >
            <Globe className="w-3 h-3 text-zinc-500 dark:text-zinc-400 ml-1.5 mr-1 hidden sm:block" />
            <button
              type="button"
              onClick={() => setLocale("zh")}
              className={`px-2 py-0.5 rounded-full text-[11px] font-medium transition-all ${
                locale === "zh"
                  ? "bg-zinc-900 text-white dark:bg-white dark:text-black"
                  : "text-zinc-600 dark:text-zinc-300 hover:text-black dark:hover:text-white"
              }`}
              aria-pressed={locale === "zh"}
            >
              中文
            </button>
            <button
              type="button"
              onClick={() => setLocale("en")}
              className={`px-2 py-0.5 rounded-full text-[11px] font-medium transition-all ${
                locale === "en"
                  ? "bg-zinc-900 text-white dark:bg-white dark:text-black"
                  : "text-zinc-600 dark:text-zinc-300 hover:text-black dark:hover:text-white"
              }`}
              aria-pressed={locale === "en"}
            >
              EN
            </button>
          </div>

          <a
            href={REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="hidden sm:inline-flex items-center gap-1.5 h-8 px-3 rounded-full bg-black/[0.05] dark:bg-white/[0.06] border border-black/[0.08] dark:border-white/[0.12] text-[12px] font-medium text-zinc-700 dark:text-zinc-200 hover:bg-black/[0.09] dark:hover:bg-white/[0.12] transition-colors whitespace-nowrap"
          >
            <Github className="w-3.5 h-3.5" />
            <span>GitHub</span>
          </a>

          <a
            href="#get-started"
            className="hidden md:inline-flex items-center h-8 px-3.5 rounded-full bg-optical text-white text-[12px] font-semibold hover:bg-optical-dark transition-colors whitespace-nowrap"
          >
            {locale === "zh" ? "下载" : "Get App"}
          </a>

          <button
            type="button"
            onClick={() => setMenuOpen((v) => !v)}
            className="xl:hidden inline-flex items-center justify-center w-8 h-8 rounded-full bg-black/[0.05] dark:bg-white/[0.08] border border-black/[0.08] dark:border-white/[0.12] text-zinc-900 dark:text-white"
            aria-label={locale === "zh" ? "切换导航菜单" : "Toggle menu"}
          >
            {menuOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
          </button>
        </div>
      </nav>

      {/* Mobile / Tablet drawer */}
      {menuOpen && (
        <div className="xl:hidden bg-white/95 dark:bg-[#0a0a0d]/95 backdrop-blur-2xl border-b border-black/10 dark:border-white/10 px-4 pb-4 pt-2 shadow-2xl">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 mb-3">
            {NAV_ITEMS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                onClick={() => setMenuOpen(false)}
                className="px-3 py-2 rounded-xl text-sm font-medium text-zinc-700 dark:text-zinc-200 bg-black/[0.04] dark:bg-white/[0.05] hover:bg-optical/15 hover:text-optical"
              >
                {locale === "zh" ? item.zh : item.en}
              </a>
            ))}
          </div>
          <div className="flex gap-2">
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="flex-1 inline-flex items-center justify-center gap-1.5 h-9 rounded-full border border-black/15 dark:border-white/15 text-xs font-medium text-zinc-800 dark:text-white"
            >
              <Github className="w-3.5 h-3.5" /> GitHub
            </a>
            <a
              href="#get-started"
              onClick={() => setMenuOpen(false)}
              className="flex-1 inline-flex items-center justify-center h-9 rounded-full bg-optical text-white text-xs font-semibold"
            >
              {locale === "zh" ? "获取软件" : "Get App"}
            </a>
          </div>
        </div>
      )}
    </header>
  );
}
