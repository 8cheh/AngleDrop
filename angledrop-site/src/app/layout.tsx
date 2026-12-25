import type { Metadata } from "next";
import "./globals.css";
import { LocaleProvider } from "@/lib/i18n";
import { ThemeProvider } from "@/lib/theme";

export const metadata: Metadata = {
  title: "AngleDrop — 重新定义接触角与界面物理",
  description:
    "全离线、零云端、零深度学习运行时依赖的接触角与悬滴界面科学工作台。配备 WebGL2 实时折射液滴剧场、Young–Laplace 求解器、5 门硬拒测与诚实不确定度。",
  keywords: [
    "AngleDrop",
    "contact angle",
    "接触角",
    "Young-Laplace",
    "pendant drop",
    "悬滴法",
    "surface free energy",
    "表面自由能",
    "interfacial science",
  ],
  openGraph: {
    title: "AngleDrop — Interfacial Physics, Reimagined",
    description:
      "Apple-grade optical showcase & geek-level technical deep-dive for offline Young–Laplace goniometry, 5-gate hard refusal, and honest error bars.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN" className="dark" suppressHydrationWarning>
      <body className="min-h-screen antialiased">
        <ThemeProvider>
          <LocaleProvider>{children}</LocaleProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
