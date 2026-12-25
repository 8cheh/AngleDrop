import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        obsidian: "#000000",
        "lab-void": "#09090b",
        titanium: "#121216",
        "titanium-light": "#18181c",
        alabaster: "#f5f5f7",
        optical: {
          DEFAULT: "#0071e3",
          dark: "#005bb5",
          soft: "rgba(0, 113, 227, 0.12)",
        },
        "cyan-reticle": {
          DEFAULT: "#14b8a6",
          bright: "#2dd4bf",
          soft: "rgba(20, 184, 166, 0.12)",
        },
        "amber-ray": {
          DEFAULT: "#f59e0b",
          soft: "rgba(245, 158, 11, 0.14)",
        },
      },
      fontFamily: {
        sans: [
          "-apple-system",
          "BlinkMacSystemFont",
          '"SF Pro Display"',
          '"Segoe UI Variable"',
          '"Segoe UI"',
          '"PingFang SC"',
          '"Hiragino Sans GB"',
          '"Microsoft YaHei UI"',
          "sans-serif",
        ],
        mono: [
          '"JetBrains Mono"',
          '"Cascadia Code"',
          '"SFMono-Regular"',
          "Menlo",
          "Monaco",
          "Consolas",
          "monospace",
        ],
      },
      boxShadow: {
        instrument: "0 4px 24px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04)",
        "instrument-dark": "0 1px 0 rgba(255,255,255,0.06) inset, 0 12px 32px rgba(0,0,0,0.5)",
        "instrument-lg": "0 18px 50px rgba(0,0,0,0.09), 0 2px 8px rgba(0,0,0,0.04)",
        "instrument-lg-dark": "0 1px 0 rgba(255,255,255,0.09) inset, 0 28px 80px rgba(0,0,0,0.75)",
      },
    },
  },
  plugins: [],
};

export default config;
