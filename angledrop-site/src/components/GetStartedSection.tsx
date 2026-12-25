"use client";

import React, { useState } from "react";
import { Copy, Check, Download, Terminal, FolderCog, Github, ArrowUpRight } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { PLUGIN_CODE_SNIPPET, RELEASES_URL, REPO_URL } from "@/data/content";
import { BrandLogo } from "./Navbar";
import { SectionHeader } from "./SectionHeader";

function CopyBtn({ text }: { text: string }) {
  const { locale } = useLocale();
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // 忽略剪贴板权限拒绝
    }
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-white/[0.10] hover:bg-white/[0.18] text-zinc-100 text-[11px] font-mono transition-colors shrink-0"
      aria-label={locale === "zh" ? "复制命令" : "Copy command"}
    >
      {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
      <span>{copied ? (locale === "zh" ? "已复制" : "Copied") : locale === "zh" ? "复制" : "Copy"}</span>
    </button>
  );
}

export function GetStartedSection() {
  const { locale } = useLocale();
  const sourceCmd = `pip install numpy opencv-python scipy Flask pywebview\npython -X utf8 DesktopApp/app.py --browser`;
  const batchCmd = `python -B -X utf8 validation/run_folder.py --videos "录像目录" --out "结果目录"`;

  return (
    <>
      <section
        id="get-started"
        className="py-20 sm:py-28 bg-white dark:bg-black border-t border-black/[0.06] dark:border-white/[0.06] transition-colors duration-300"
      >
        <div className="max-w-[1380px] mx-auto px-4 sm:px-8">
          <SectionHeader
            eyebrow={locale === "zh" ? "GET STARTED · 扩展与部署" : "GET STARTED · DEPLOY"}
            title={
              locale === "zh"
                ? "双击即用的仪器级桌面端，10 行代码可扩展"
                : "Zero-setup desktop binary. Extensible in 10 lines of Python."
            }
            className="mb-12"
          />

          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-10">
            {[
              { k: "77.8 MB", v: locale === "zh" ? "PyInstaller 单文件便携版" : "Single-file Win x64 EXE" },
              { k: "127.0.0.1", v: locale === "zh" ? "完全离线，无联网遥测" : "Offline loopback only" },
              { k: "413 Tests", v: locale === "zh" ? "400 单测 + 13 集成测试" : "400 unit + 13 integration" },
              { k: "0 Torch", v: locale === "zh" ? "纯 NumPy + SciPy + OpenCV" : "Zero PyTorch / ORT runtime" },
            ].map((b) => (
              <div key={b.k} className="rounded-2xl bg-[#f5f5f7] dark:bg-titanium border border-black/[0.06] dark:border-white/[0.08] px-5 py-4">
                <div className="text-xl font-mono font-bold text-zinc-900 dark:text-white">{b.k}</div>
                <div className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">{b.v}</div>
              </div>
            ))}
          </div>

          <div className="rounded-[24px] bg-[#0b0b0e] border border-white/[0.10] overflow-hidden mb-10 shadow-instrument-lg dark:shadow-instrument-lg-dark">
            <div className="px-5 py-3.5 border-b border-white/[0.08] flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-mono text-zinc-300">
                <FolderCog className="w-4 h-4 text-teal-400" />
                <span>extensions/my_method.py</span>
                <span className="hidden sm:inline text-zinc-500">
                  · {locale === "zh" ? "热重载插件示例" : "Hot-reload plugin example"}
                </span>
              </div>
              <CopyBtn text={PLUGIN_CODE_SNIPPET} />
            </div>
            <pre className="p-5 sm:p-6 overflow-x-auto text-[12.5px] sm:text-[13.5px] leading-relaxed font-mono text-zinc-100">
              <code>{PLUGIN_CODE_SNIPPET}</code>
            </pre>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="rounded-2xl bg-[#f5f5f7] dark:bg-titanium border border-black/[0.06] dark:border-white/[0.08] p-6 flex flex-col justify-between min-w-0">
              <div>
                <div className="w-10 h-10 rounded-xl bg-white dark:bg-white/[0.08] border border-black/[0.06] dark:border-white/10 text-optical flex items-center justify-center mb-4">
                  <Download className="w-5 h-5" />
                </div>
                <h3 className="text-lg font-semibold text-zinc-900 dark:text-white mb-2">
                  {locale === "zh" ? "Windows 成品直用" : "Windows Portable EXE"}
                </h3>
                <p className="text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
                  {locale === "zh"
                    ? "无需安装 Python、无需联网、无需管理员权限。双击 AngleDrop.exe（约 3–6 秒带启动画面）即可测量。"
                    : "No Python, no internet, no admin rights. Double-click AngleDrop.exe (v1.3.1, 77.8 MB) and start measuring."}
                </p>
              </div>
              <a
                href={RELEASES_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-5 inline-flex items-center justify-center gap-2 h-10 px-4 rounded-full bg-optical text-white text-sm font-semibold hover:bg-optical-dark transition-colors"
              >
                <span>{locale === "zh" ? "下载 v1.3.1 (.exe)" : "Download v1.3.1 (.exe)"}</span>
                <ArrowUpRight className="w-4 h-4" />
              </a>
            </div>

            <div className="rounded-2xl bg-[#f5f5f7] dark:bg-titanium border border-black/[0.06] dark:border-white/[0.08] p-6 flex flex-col justify-between min-w-0">
              <div className="min-w-0">
                <div className="w-10 h-10 rounded-xl bg-white dark:bg-white/[0.08] border border-black/[0.06] dark:border-white/10 text-zinc-900 dark:text-white flex items-center justify-center mb-4">
                  <Terminal className="w-5 h-5" />
                </div>
                <h3 className="text-lg font-semibold text-zinc-900 dark:text-white mb-2">
                  {locale === "zh" ? "从源码运行" : "Run from Source"}
                </h3>
                <p className="text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed mb-4">
                  {locale === "zh"
                    ? "推荐浏览器模式，完整保留 Studio、Classic 与 Science 三大模块。"
                    : "Launches Studio, Classic, and Science routes on a local loopback port."}
                </p>
                <div className="rounded-xl bg-[#0b0b0e] border border-white/[0.08] p-3 font-mono text-[11.5px] text-zinc-100 overflow-x-auto max-w-full">
                  <div className="flex justify-end mb-1.5">
                    <CopyBtn text={sourceCmd} />
                  </div>
                  <code className="whitespace-pre">{sourceCmd}</code>
                </div>
              </div>
            </div>

            <div className="rounded-2xl bg-[#f5f5f7] dark:bg-titanium border border-black/[0.06] dark:border-white/[0.08] p-6 flex flex-col justify-between min-w-0">
              <div className="min-w-0">
                <div className="w-10 h-10 rounded-xl bg-white dark:bg-white/[0.08] border border-black/[0.06] dark:border-white/10 text-teal-600 dark:text-teal-300 flex items-center justify-center mb-4">
                  <Terminal className="w-5 h-5" />
                </div>
                <h3 className="text-lg font-semibold text-zinc-900 dark:text-white mb-2">
                  {locale === "zh" ? "批量视频复核 CLI" : "Batch Video Audit CLI"}
                </h3>
                <p className="text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed mb-4">
                  {locale === "zh"
                    ? "与工作台完全一致的测量与预览接口，不读取仪器自带角度。"
                    : "Runs the exact workbench pipeline headless over raw AVI/MP4 folders."}
                </p>
                <div className="rounded-xl bg-[#0b0b0e] border border-white/[0.08] p-3 font-mono text-[11.5px] text-zinc-100 overflow-x-auto max-w-full">
                  <div className="flex justify-end mb-1.5">
                    <CopyBtn text={batchCmd} />
                  </div>
                  <code className="whitespace-pre">{batchCmd}</code>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <footer className="bg-[#f5f5f7] dark:bg-black border-t border-black/[0.06] dark:border-white/[0.08] py-10 transition-colors duration-300">
        <div className="max-w-[1380px] mx-auto px-4 sm:px-8 flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <BrandLogo className="w-6 h-7" />
            <div>
              <div className="text-sm font-semibold text-zinc-900 dark:text-white">AngleDrop 1.3.1</div>
              <div className="text-xs text-zinc-500">
                {locale === "zh"
                  ? "完全离线 · 开源界面科学工作台 · feat/drop3d-core-algorithms"
                  : "Fully offline · Open-source interfacial science workbench"}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-5 text-xs text-zinc-500 dark:text-zinc-400">
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 hover:text-optical transition-colors font-medium"
            >
              <Github className="w-4 h-4" />
              <span>8cheh/AngleDrop</span>
            </a>
            <a href="#benchmarks" className="hover:text-optical transition-colors">
              {locale === "zh" ? "精度口径说明" : "Accuracy Disclosures"}
            </a>
            <a href="#research" className="hover:text-optical transition-colors">
              {locale === "zh" ? "科研路线图" : "Research Roadmap"}
            </a>
          </div>
        </div>
      </footer>
    </>
  );
}
