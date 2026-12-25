"use client";

import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowDown } from "lucide-react";
import { useLocale } from "@/lib/i18n";
import { useTheme } from "@/lib/theme";

interface PhaseMeta {
  index: number;
  code: string;
  tagZh: string;
  tagEn: string;
  shortZh: string;
  shortEn: string;
  range: [number, number];
}

const PHASES: PhaseMeta[] = [
  { index: 0, code: "01", tagZh: "临界断颈", tagEn: "PINCH-OFF", shortZh: "断颈", shortEn: "Pinch", range: [0.0, 0.18] },
  { index: 1, code: "02", tagZh: "穿幕重构", tagEn: "PRISM VEIL", shortZh: "穿幕", shortEn: "Prism", range: [0.18, 0.38] },
  { index: 2, code: "03", tagZh: "穿越五门", tagEn: "5 LASER GATES", shortZh: "五门", shortEn: "Gates", range: [0.38, 0.60] },
  { index: 3, code: "04", tagZh: "极速内核", tagEn: "ZERO-WEIGHT", shortZh: "内核", shortEn: "Core", range: [0.60, 0.80] },
  { index: 4, code: "05", tagZh: "触底落定", tagEn: "SESSILE 90°", shortZh: "落定", shortEn: "Settle", range: [0.80, 1.0] },
];

const GATES_DATA = [
  { key: "Bo", cond: "[0.02, 0.60]", zh: "Bond 数 · 重力可辨识", en: "Bond number · identifiable", pAt: 0.415, hard: true },
  { key: "Wo", cond: "≥ 0.10", zh: "Worthington · 液量充足", en: "Worthington · sufficient volume", pAt: 0.448, hard: true },
  { key: "P_s", cond: "≥ 0.15", zh: "形状参数 · 轮廓非圆退化", en: "Shape factor · non-spherical", pAt: 0.482, hard: true },
  { key: "Runs", cond: "≤ 2% / |z|≤2.58", zh: "残差白噪声 · 拒绝系统失配", en: "White-noise residuals", pAt: 0.520, hard: true },
  { key: "Asym", cond: "≤ 1.0%", zh: "轴对称性（软门告警提示）", en: "Axisymmetry (soft warning)", pAt: 0.556, hard: false },
];

const VERT_SRC = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vec2 p = POS[gl_VertexID];
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

// 10,000 FPS 显微液态玻璃摄影级着色器：
// 覆盖 临界断颈 + 卫星微滴 + 斜切激光穿幕 + 五道激光面折射 + 景深散景光丝 + 触底压扁涟漪与 90° 座滴
const FRAG_SRC = `#version 300 es
precision highp float;

uniform vec2 uRes;
uniform float uTime;
uniform float uP;          // 滚动拉片进度 [0..1]
uniform float uVel;        // 瞬时滚动速度
uniform float uLightMode;  // 0 = Obsidian Dark, 1 = Alabaster Light
uniform vec2 uDropPos;     // 液滴中心（aspect-corrected 坐标）
uniform vec2 uDropRad;     // 主液滴半径 (rx, ry)
uniform float uDropAlpha;  // 主独立水滴显隐
uniform float uNeckP;      // Act I 缩颈进度 [0..1]
uniform float uPinchMix;   // Act I 悬滴显隐
uniform float uScanMix;    // Act II 激光斜幕显隐
uniform float uGateMix;    // Act III 五门水平光幕显隐
uniform float uAlertMix;   // Act III 红宝石拒测瞬闪
uniform float uSpeedMix;   // Act IV 极速散景光丝显隐
uniform float uFloorMix;   // Act V 镜面光学基板升起
uniform float uFloorY;     // Act V 基板 y 坐标
uniform float uImpact;     // Act V 撞击涟漪时间 [0..1]
uniform float uSessMix;    // Act V 稳态座滴混合度
uniform float uSessR;      // Act V 座滴半径
uniform float uSatAlpha;   // 卫星微滴透明度
uniform float uPendNeedleY; // 真实 ODE 悬滴顶部针口 y
uniform float uPendH;       // 真实 ODE 悬滴总高
uniform float uPendScaleX;  // 真实 ODE 悬滴赤道半径 eqR
uniform float uPendNeedleW; // 金属毛细针头半宽
uniform float uPendR2[128]; // 真实 RK4 Young-Laplace 悬滴 r²(u) 轮廓

in vec2 vUv;
out vec4 fragColor;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

// 统一摄影棚背景 + 随滚动速度飞掠的景深散景光丝
vec3 studioEnv(vec2 p, float aspect, float lightM, float alertM, float scanM, float speedM, float pScroll) {
  float rad = length(vec2(p.x * 0.72, (p.y - 0.52) * 1.15));
  vec3 darkBg = mix(vec3(0.016, 0.019, 0.026), vec3(0.001, 0.0012, 0.0025), smoothstep(0.04, 1.05, rad));
  vec3 lightBg = mix(vec3(0.975, 0.982, 0.992), vec3(0.895, 0.910, 0.935), smoothstep(0.05, 1.05, rad));

  // 微弱顶部摄影柔光箱漫射
  float soft = exp(-pow(p.x * 1.6, 2.0)) * exp(-pow((p.y - 0.98) * 2.2, 2.0));
  darkBg += vec3(0.024, 0.030, 0.042) * soft;
  lightBg += vec3(0.04, 0.04, 0.05) * soft;

  // Act III 病态红宝石环境脉冲
  darkBg += vec3(0.18, 0.015, 0.022) * alertM * exp(-rad * 1.4);
  lightBg = mix(lightBg, vec3(0.99, 0.89, 0.89), alertM * 0.28 * exp(-rad * 1.2));

  // Act II 穿幕斜切青绿光晕
  if (scanM > 0.01) {
    float slantD = abs((p.y - 0.48) - (p.x - uDropPos.x) * 0.28);
    float veil = exp(-pow(slantD * 5.2, 2.0));
    darkBg += vec3(0.018, 0.11, 0.105) * veil * scanM * 0.65;
    lightBg = mix(lightBg, vec3(0.88, 0.97, 0.96), veil * scanM * 0.45);
  }

  vec3 col = mix(darkBg, lightBg, lightM);

  // 电影景深微粒 & 极速下落散景光丝（白底改用减色冷青灰细流线，瞬间拉满自由落体速度感！）
  float streakLen = 0.022 + speedM * 0.115 + abs(uVel) * 0.95;
  for (int i = 0; i < 18; i++) {
    float fi = float(i);
    float rx = (hash21(vec2(fi * 1.73, 3.17)) - 0.5) * aspect * 0.96;
    float seedY = hash21(vec2(fi * 2.91, 7.41));
    float spd = 1.1 + hash21(vec2(fi * 4.13, 1.91)) * 2.1;
    float ry = fract(seedY + pScroll * spd * 4.8 + uTime * 0.024 * (0.6 + speedM));
    float rSize = 0.0032 + hash21(vec2(fi * 5.31, 2.13)) * 0.0085;
    vec2 dp = vec2(p.x - rx, (p.y - ry) / (1.0 + streakLen / max(rSize, 0.004)));
    float b = smoothstep(rSize, 0.0, length(dp));
    float edgeFade = smoothstep(0.0, 0.08, ry) * (1.0 - smoothstep(0.92, 1.0, ry));
    float alpha = (0.085 + speedM * 0.22 + min(0.18, abs(uVel) * 2.2)) * edgeFade;
    if (lightM > 0.5) {
      vec3 lineLight = i > 13 ? vec3(0.12, 0.52, 0.56) : vec3(0.42, 0.52, 0.64);
      col = mix(col, lineLight, clamp(b * alpha * 1.25, 0.0, 0.52));
    } else {
      vec3 bCol = i > 13 ? vec3(0.32, 0.85, 0.78) : vec3(0.62, 0.78, 0.95);
      col += bCol * b * alpha;
    }
  }

  return col;
}

// 高级液态玻璃 PBR 着色器：动态扫动双光源 + 物理薄膜干涉虹彩 + 真实明场阴影光学暗缘
vec3 shadeLiquidGlass(vec3 n, float depth, float radius, vec2 p, float aspect, float lightM, float alertM, float laserGlow, float prismClean) {
  vec3 N = normalize(n);
  vec3 V = vec3(0.0, 0.0, 1.0);
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fresnel = pow(1.0 - ndv, 2.5);
  float rimBand = smoothstep(0.16, 0.88, 1.0 - ndv);

  // 背景折射扭曲 + 三通道 RGB 物理色散
  vec2 refractDir = N.xy * (depth / max(radius, 0.02)) * 0.11;
  float dispAmt = (1.0 - ndv) * 0.036;
  vec3 envR = studioEnv(p + refractDir * (1.0 + dispAmt), aspect, lightM, alertM, 0.0, 0.0, uP);
  vec3 envG = studioEnv(p + refractDir, aspect, lightM, alertM, 0.0, 0.0, uP);
  vec3 envB = studioEnv(p + refractDir * (1.0 - dispAmt), aspect, lightM, alertM, 0.0, 0.0, uP);
  vec3 bodyRefract = vec3(envR.r, envG.g, envB.b);

  // 随滚轮进度 uP 与时间流动的双光源 + 移动摄影棚光带反射（拉片光影变幻！）
  float lPhase = uP * 5.2 + uTime * 0.28;
  vec3 L1 = normalize(vec3(-0.55 * cos(lPhase * 0.72) - 0.15, 0.72 * sin(lPhase * 0.85) + 0.25, 0.62));
  vec3 L2 = normalize(vec3(0.66 * sin(lPhase * 0.65) + 0.18, -0.58 * cos(lPhase * 0.80) - 0.12, 0.56));
  vec3 R = reflect(-V, N);
  float spec1 = pow(max(dot(reflect(-L1, N), V), 0.0), 30.0);
  float specSharp = pow(max(dot(reflect(-L1, N), V), 0.0), 170.0);
  float spec2 = pow(max(dot(reflect(-L2, N), V), 0.0), 22.0);
  float studioStrip = smoothstep(0.64, 0.96, sin((R.x * 2.1 - R.y * 1.4) + lPhase * 0.65) * 0.5 + 0.5) * 0.65;
  float windowBox = smoothstep(0.58, 0.94, dot(N, normalize(vec3(-0.36 + 0.22 * sin(lPhase * 0.5), 0.50 + 0.12 * cos(lPhase * 0.6), 0.77))));

  // 物理薄膜干涉虹彩光谱（蓝宝石 → 翠青 → 琥珀金 → 紫罗兰，随视角与 uP 流动）
  float iriPhase = ndv * 1.55 + uP * 2.4 + N.x * 0.42 - N.y * 0.36 + uTime * 0.08;
  vec3 iriRaw = 0.5 + 0.5 * cos(6.28318 * (iriPhase + vec3(0.0, 0.33, 0.67)));
  // 适度压深白底虹彩色值，形成高饱和减色棱镜色环，绝不发灰发白
  vec3 iriLight = mix(vec3(0.08, 0.14, 0.28), iriRaw * vec3(0.76, 0.82, 0.96), 0.86);
  float iriRing = smoothstep(0.18, 0.85, 1.0 - ndv) * (1.0 - smoothstep(0.88, 1.0, 1.0 - ndv) * 0.35);
  float iriCaustic = exp(-pow((ndv - 0.52) / 0.20, 2.0));

  // ---- 暗黑模式（纯黑曜石暗房 + 宝石级流动虹彩） ----
  vec3 glassDark = bodyRefract * 1.45 + vec3(0.055, 0.070, 0.105) * (0.45 + 0.55 * fresnel);
  float causticBottom = exp(-pow((N.y + 0.56) * 2.9, 2.0)) * (1.0 - fresnel * 0.40);
  glassDark += vec3(0.30, 0.40, 0.56) * causticBottom * 0.52;
  glassDark += iriRaw * (iriRing * 0.68 + iriCaustic * 0.22);
  glassDark += vec3(0.45, 0.58, 0.78) * studioStrip * (0.14 + 0.32 * fresnel);

  // ---- 白色模式（真实明场阴影光学 Brightfield Shadowgraphy + 深海炭蓝暗缘 + 流动减色虹彩） ----
  vec3 coreGlass = mix(vec3(0.70, 0.79, 0.89), vec3(0.95, 0.975, 1.0), smoothstep(0.42, 0.94, ndv));
  vec3 glassLight = mix(bodyRefract * 0.92, coreGlass, 0.62);
  // 底部汇聚透镜微亮光斑
  glassLight = mix(glassLight, vec3(0.97, 0.99, 1.0), causticBottom * 0.58);
  // 内部焦散流动虹彩弧（减色混合保持鲜明高级质感）
  glassLight = mix(glassLight, iriLight, iriCaustic * 0.34 + iriRing * 0.44);
  // 锐利深海炭蓝折射暗缘（保证白底一眼清晰立体！）
  vec3 darkRim = vec3(0.075, 0.115, 0.205);
  glassLight = mix(glassLight, darkRim, pow(rimBand, 1.45) * 0.86);
  // 移动摄影棚光带带来的细腻明暗滑移
  glassLight = mix(glassLight, vec3(0.98, 0.99, 1.0), studioStrip * (1.0 - rimBand * 0.72) * 0.34);

  // Act II 穿幕前带微妙畸变暖红，穿幕后瞬间纯净青绿
  vec3 preDistort = vec3(0.94, 0.22, 0.20);
  glassDark = mix(glassDark, mix(glassDark, preDistort, fresnel * 0.65), (1.0 - prismClean) * uScanMix);
  glassLight = mix(glassLight, mix(glassLight, vec3(0.82, 0.16, 0.18), fresnel * 0.55), (1.0 - prismClean) * uScanMix);
  glassDark += vec3(0.10, 0.92, 0.78) * laserGlow * (0.35 + fresnel * 0.65);
  glassLight = mix(glassLight, vec3(0.03, 0.62, 0.58), laserGlow * (0.28 + fresnel * 0.45));

  // Act III 红宝石硬拒测色
  vec3 ruby = vec3(1.0, 0.16, 0.20);
  glassDark = mix(glassDark, ruby * (0.28 + 0.95 * fresnel + causticBottom * 0.55), alertM * 0.85);
  glassLight = mix(glassLight, vec3(0.86, 0.12, 0.18), alertM * 0.62);

  vec3 col = mix(glassDark, glassLight, lightM);
  col += vec3(1.0, 1.0, 1.0) * (spec1 * mix(0.75, 0.52, lightM) + specSharp * mix(1.55, 1.15, lightM) + windowBox * mix(0.28, 0.42, lightM));
  col += mix(vec3(0.65, 0.78, 0.95), vec3(1.0), lightM) * spec2 * mix(0.42, 0.32, lightM);
  return col;
}

// 128 点 r²(u) Catmull-Rom 三次样条采样（与主剧场 LiquidDropCanvas 一致，零折角、零极点锯齿）
vec2 samplePendCatmull(float p0, float p1, float p2, float p3, float t) {
  float t2 = t * t;
  float t3 = t2 * t;
  float r2 = 0.5 * (
    (2.0 * p1) +
    (-p0 + p2) * t +
    (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
    (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
  );
  float dr2du = 0.5 * (
    (-p0 + p2) +
    2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t +
    3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t2
  ) * 127.0;
  return vec2(max(r2, 0.0), dr2du);
}

vec2 samplePendProfile(float u) {
  float f = clamp(u, 0.0, 1.0) * 127.0;
  float idx = floor(f);
  int i1 = int(clamp(idx, 0.0, 127.0));
  int i0 = clamp(i1 - 1, 0, 127);
  int i2 = clamp(i1 + 1, 0, 127);
  int i3 = clamp(i1 + 2, 0, 127);
  float t = f - idx;
  return samplePendCatmull(uPendR2[i0], uPendR2[i1], uPendR2[i2], uPendR2[i3], t);
}

// 辅助绘制旋转椭球（卫星微珠 / 飞溅微珠 / 主下落水滴）
vec4 evalEllipsoid(vec2 p, vec2 c, vec2 r, float aspect, float lightM, float alertM, float laserGlow, float prismClean, float alphaMul) {
  vec2 d = p - c;
  vec2 qv = d / max(r, vec2(0.001));
  float q = dot(qv, qv);
  if (q >= 1.0 || alphaMul < 0.004) return vec4(0.0);
  float nz = sqrt(max(1.0 - q, 0.0));
  vec3 N = normalize(vec3(qv.x / r.x, qv.y / r.y, nz / max(r.x, r.y)));
  float depth = nz * r.x;
  float grad = max(length(vec2(2.0 * qv.x / r.x, 2.0 * qv.y / r.y)), 1e-3);
  float dist = (1.0 - q) / grad;
  float aa = smoothstep(0.0, max(fwidth(dist) * 1.4, 0.0018), dist);
  vec3 col = shadeLiquidGlass(N, depth, r.x, p, aspect, lightM, alertM, laserGlow, prismClean);
  return vec4(col, aa * alphaMul);
}

void main() {
  float aspect = uRes.x / max(uRes.y, 1.0);
  vec2 p = vec2((vUv.x - 0.5) * aspect, vUv.y);
  float L = uLightMode;

  vec3 col = studioEnv(p, aspect, L, uAlertMix, uScanMix, uSpeedMix, uP);

  // ---------------- Act I: 真实 RK4 Young-Laplace 悬滴 ODE + Catmull-Rom 样条渲染 ----------------
  if (uPinchMix > 0.005) {
    // 1) 先绘制真实 Young-Laplace 悬滴主体（u = 0 针口 → u = 1 底端极点）
    float dyPend = uPendNeedleY - p.y;
    if (dyPend >= -0.002 && dyPend <= uPendH + 0.002) {
      float u = clamp(dyPend / max(uPendH, 1e-4), 0.0, 1.0);
      vec2 prof = samplePendProfile(u);
      float r2Surf = prof.x * uPendScaleX * uPendScaleX;
      float dr2dy = prof.y * uPendScaleX * uPendScaleX / max(uPendH, 1e-4);
      float val = r2Surf - p.x * p.x;
      if (val > 0.0 && r2Surf > 1e-6) {
        float depth = sqrt(max(val, 0.0));
        float gradLen = max(length(vec2(-2.0 * p.x, -dr2dy)), 1e-4);
        float euclidDist = val / gradLen;
        // 严格外法线：dy = needleY - y 增大即 y 减小，故 ny = +0.5 * dr2dy
        vec3 N = normalize(vec3(p.x, 0.5 * dr2dy, depth));
        vec3 lCol = shadeLiquidGlass(N, depth, uPendScaleX, p, aspect, L, 0.0, 0.0, 0.72);
        float aa = smoothstep(0.0, max(fwidth(euclidDist) * 1.35, 0.0016), euclidDist);
        col = mix(col, lCol, aa * uPinchMix);
      }
    }

    // 2) 后绘制金属毛细针头，底沿下探 0.002 严丝合缝压接液面顶端，消除 1px 暗缝
    if (p.y >= uPendNeedleY - 0.002 && p.y <= 1.02 && abs(p.x) <= uPendNeedleW) {
      float nx = p.x / uPendNeedleW;
      float cyl = sqrt(max(1.0 - nx * nx, 0.0));
      vec3 nDark = vec3(0.055, 0.058, 0.072) + vec3(0.42, 0.45, 0.52) * pow(cyl, 2.6) * 0.55;
      vec3 nLight = vec3(0.76, 0.78, 0.82) - vec3(0.32, 0.34, 0.38) * abs(nx) * 0.85;
      nDark += vec3(0.85, 0.90, 0.98) * exp(-pow((nx + 0.32) * 5.2, 2.0)) * 0.55;
      nLight += vec3(0.24) * exp(-pow((nx + 0.32) * 5.2, 2.0));
      float nAa = smoothstep(uPendNeedleW, uPendNeedleW - 0.0025, abs(p.x));
      col = mix(col, mix(nDark, nLight, L), nAa * uPinchMix);
    }
  }

  // ---------------- Act II: 斜切体积激光扫描光幕 ----------------
  if (uScanMix > 0.01) {
    float slantD = (p.y - 0.49) - (p.x - uDropPos.x) * 0.28;
    float core = exp(-pow(slantD * 220.0, 2.0));
    float glow = exp(-pow(slantD * 18.0, 2.0));
    if (L > 0.5) {
      vec3 lLight = vec3(0.0, 0.50, 0.60);
      col = mix(col, lLight, clamp((core * 0.85 + glow * 0.18) * uScanMix, 0.0, 0.88));
    } else {
      col += vec3(0.18, 0.95, 0.82) * (core * 1.15 + glow * 0.24) * uScanMix;
    }
  }

  // ---------------- Act III: 五道横向激光面（迎面向上疾掠扫过下坠水滴赤道！） ----------------
  if (uGateMix > 0.01) {
    float gPs[5] = float[5](0.415, 0.448, 0.482, 0.520, 0.556);
    for (int i = 0; i < 5; i++) {
      float gY = 0.50 + (uP - gPs[i]) * 5.2;
      if (gY < 0.04 || gY > 0.96) continue;
      float gd = abs(p.y - gY);
      float hMask = smoothstep(-0.04, 0.05, p.x) * smoothstep(aspect * 0.49, aspect * 0.34, p.x);
      float passed = smoothstep(gPs[i] - 0.012, gPs[i] + 0.012, uP);
      float activeNow = exp(-pow((uP - gPs[i]) / 0.018, 2.0));
      float line = exp(-pow(gd * 360.0, 2.0));
      float halo = exp(-pow(gd * 40.0, 2.0)) * activeNow;
      vec3 gCol = (i == 3 && uAlertMix > 0.2)
        ? vec3(0.95, 0.16, 0.22)
        : mix(
            mix(vec3(0.45, 0.52, 0.62), vec3(0.12, 0.92, 0.80), passed),
            mix(vec3(0.55, 0.62, 0.70), vec3(0.0, 0.56, 0.64), passed),
            L
          );
      float gStrength = line * (0.42 + 0.95 * activeNow) + halo * 0.40;
      if (L > 0.5) {
        col = mix(col, gCol, clamp(gStrength * 0.62 * hMask * uGateMix, 0.0, 0.82));
      } else {
        col += gCol * gStrength * hMask * uGateMix;
      }
    }
  }

  // ---------------- Act V: 镜面光学基板 + 倒影 + 同心毛细冲击波涟漪 ----------------
  if (uFloorMix > 0.005 && p.y <= uFloorY) {
    float dyF = uFloorY - p.y;
    vec3 fDark = mix(vec3(0.032, 0.035, 0.045), vec3(0.005, 0.006, 0.009), clamp(dyF * 3.0, 0.0, 1.0));
    vec3 fLight = mix(vec3(0.955, 0.960, 0.972), vec3(0.865, 0.880, 0.905), clamp(dyF * 2.8, 0.0, 1.0));

    // 座滴真实镜面倒影
    vec2 rP = vec2(p.x - uDropPos.x, dyF * 1.15);
    float rQ = dot(rP / max(vec2(uSessR * 1.02, uSessR * 0.86), vec2(0.01)), rP / max(vec2(uSessR * 1.02, uSessR * 0.86), vec2(0.01)));
    float refl = smoothstep(1.02, 0.72, rQ) * exp(-dyF * 4.2) * uSessMix;
    fDark += vec3(0.32, 0.36, 0.44) * refl * 0.55;
    fLight = mix(fLight, vec3(0.72, 0.77, 0.84), refl * 0.45);

    // 撞击瞬间沿台面扩散的椭圆同心焦散涟漪
    if (uImpact > 0.01 && uImpact < 0.98) {
      float rx = abs(p.x - uDropPos.x);
      float er = length(vec2(rx, dyF * 4.2));
      float waveR = uImpact * 0.42;
      float ring = exp(-pow((er - waveR) * 42.0, 2.0)) * (1.0 - uImpact);
      vec3 ringCol = mix(vec3(0.42, 0.92, 0.88), vec3(0.0, 0.50, 0.86), L);
      fDark += ringCol * ring * 0.65;
      fLight = mix(fLight, ringCol, ring * 0.35);
    }

    // 基板边缘锐利光学高光带
    float edge = exp(-pow(dyF * 340.0, 2.0));
    fDark += vec3(0.55, 0.62, 0.72) * edge * 0.35;
    fLight -= vec3(0.10, 0.12, 0.14) * edge * 0.55;

    float fAa = smoothstep(0.0, 0.0025, dyF);
    col = mix(col, mix(fDark, fLight, L), fAa * uFloorMix);
  }

  // ---------------- 主自由下落 3D 水滴（Act I-V 连续过渡） ----------------
  if (uDropAlpha > 0.005) {
    float slantD = (p.y - 0.49) - (p.x - uDropPos.x) * 0.28;
    float prismClean = uScanMix > 0.01 ? smoothstep(-0.04, 0.06, -slantD) : 1.0;
    float laserGlow = uScanMix * exp(-pow(slantD * 14.0, 2.0)) * 0.85;
    if (uGateMix > 0.01) {
      float gPs2[5] = float[5](0.415, 0.448, 0.482, 0.520, 0.556);
      for (int i = 0; i < 5; i++) {
        float gY2 = 0.50 + (uP - gPs2[i]) * 5.2;
        laserGlow += exp(-pow((p.y - gY2) * 24.0, 2.0)) * 0.48 * uGateMix;
      }
    }
    vec4 dropC = evalEllipsoid(p, uDropPos, uDropRad, aspect, L, uAlertMix, clamp(laserGlow, 0.0, 1.0), prismClean, uDropAlpha);
    col = mix(col, dropC.rgb, dropC.a);
  }

  // ---------------- Act I 断颈卫星微水珠 ----------------
  if (uSatAlpha > 0.005) {
    vec2 s1 = vec2(uDropPos.x + 0.012, uDropPos.y + uDropRad.y + 0.068);
    vec2 s2 = vec2(uDropPos.x - 0.016, uDropPos.y + uDropRad.y + 0.135);
    vec4 sc1 = evalEllipsoid(p, s1, vec2(0.017, 0.020), aspect, L, 0.0, 0.15, 1.0, uSatAlpha);
    vec4 sc2 = evalEllipsoid(p, s2, vec2(0.009, 0.011), aspect, L, 0.0, 0.10, 1.0, uSatAlpha * 0.9);
    col = mix(col, sc1.rgb, sc1.a);
    col = mix(col, sc2.rgb, sc2.a);
  }

  // ---------------- Act V 撞击飞溅微珠 ----------------
  if (uImpact > 0.04 && uImpact < 0.82) {
    float t = (uImpact - 0.04) / 0.78;
    float arcY = uFloorY + 0.02 + sin(t * 3.1415926) * 0.125;
    float arcX = 0.055 + t * 0.165;
    float spA = sin(t * 3.1415926) * 0.92;
    vec4 spL = evalEllipsoid(p, vec2(-arcX, arcY), vec2(0.012, 0.012), aspect, L, 0.0, 0.25, 1.0, spA);
    vec4 spR = evalEllipsoid(p, vec2(arcX * 0.92, arcY * 0.985), vec2(0.010, 0.011), aspect, L, 0.0, 0.25, 1.0, spA);
    col = mix(col, spL.rgb, spL.a);
    col = mix(col, spR.rgb, spR.a);
  }

  // ---------------- Act V 稳态 90° 镜面座滴（由撞击平滑接棒） ----------------
  if (uSessMix > 0.005) {
    vec2 sP = p - vec2(uDropPos.x, uFloorY);
    if (sP.y >= 0.0 && length(sP) <= uSessR * 1.15) {
      float q = dot(sP / uSessR, sP / uSessR);
      if (q < 1.0) {
        float nz = sqrt(max(1.0 - q, 0.0));
        vec3 N = normalize(vec3(sP.x / uSessR, sP.y / uSessR, nz));
        vec3 sCol = shadeLiquidGlass(N, nz * uSessR, uSessR, p, aspect, L, 0.0, 0.18, 1.0);
        float sDist = (1.0 - q) * uSessR * 0.5;
        float sAa = smoothstep(0.0, max(fwidth(sDist) * 1.4, 0.0018), sDist);
        col = mix(col, sCol, sAa * uSessMix);
      }
    }
  }

  vec3 toneDark = col / (col + vec3(0.86));
  toneDark = pow(clamp(toneDark, 0.0, 1.0), vec3(1.0 / 1.48));
  toneDark = smoothstep(0.015, 0.985, toneDark);
  vec3 toneLight = clamp(col, 0.0, 1.0);
  fragColor = vec4(mix(toneDark, toneLight, L), 1.0);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string) {
  const s = gl.createShader(type);
  if (!s) return null;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    console.warn("Descent shader compile failed:", gl.getShaderInfoLog(s));
    gl.deleteShader(s);
    return null;
  }
  return s;
}

function getPhaseIndex(p: number): number {
  if (p < 0.18) return 0;
  if (p < 0.38) return 1;
  if (p < 0.60) return 2;
  if (p < 0.80) return 3;
  return 4;
}

function smoothstep(e0: number, e1: number, x: number) {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(e1 - e0, 1e-6)));
  return t * t * (3 - 2 * t);
}

/** 电影 S 形运镜轨迹：返回 normalized aspect-corrected x 比例 (乘 aspect) */
function computeDropXFactor(p: number): number {
  if (p < 0.18) return 0;
  if (p < 0.28) return -0.175 * smoothstep(0.18, 0.27, p);
  if (p < 0.36) return -0.175;
  if (p < 0.46) return -0.175 + 0.35 * smoothstep(0.36, 0.45, p);
  if (p < 0.58) return 0.175;
  if (p < 0.67) return 0.175 * (1 - smoothstep(0.58, 0.66, p));
  return 0;
}

function formatTimecode(p: number): string {
  const totalMs = Math.round(Math.max(0, Math.min(1, p)) * 2400);
  const sec = Math.floor(totalMs / 1000);
  const ms = totalMs % 1000;
  return `00:00:0${sec}.${String(ms).padStart(3, "0")}`;
}

interface RealPendantProfile {
  r2: Float32Array;
  hOverEq: number;
  neckU: number;
  neckOverEq: number;
  eqU: number;
}

const N_PEND_PROF = 128;

/**
 * 4 阶 Runge–Kutta 精确求解 Bashforth–Adams / Young–Laplace 悬滴微分方程：
 * dr/ds = cos(φ), dz/ds = sin(φ), dφ/ds = 2 - Bo·z - sin(φ)/r
 * 在固定针口比 r / eqR == targetTopOverEq 处线性插值精确截断，
 * 返回 128 点归一化平方半径 r²(u) 数组（u=0 针口 → u=1 底端极点），零直管、零直角肩。
 */
function solveRealPinchPendant(
  bo: number,
  tearOff: number,
  targetTopOverEq = 0.56
): RealPendantProfile {
  const rk4 = (r: number, z: number, phi: number, ds: number): [number, number, number] => {
    const f = (rr: number, zz: number, pp: number): [number, number, number] => [
      Math.cos(pp),
      Math.sin(pp),
      2 - bo * zz - (rr > 1e-8 ? Math.sin(pp) / rr : 1),
    ];
    const k1 = f(r, z, phi);
    const k2 = f(r + 0.5 * ds * k1[0], z + 0.5 * ds * k1[1], phi + 0.5 * ds * k1[2]);
    const k3 = f(r + 0.5 * ds * k2[0], z + 0.5 * ds * k2[1], phi + 0.5 * ds * k2[2]);
    const k4 = f(r + ds * k3[0], z + ds * k3[1], phi + ds * k3[2]);
    return [
      r + (ds * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])) / 6,
      z + (ds * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])) / 6,
      phi + (ds * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])) / 6,
    ];
  };

  let r = 1e-4;
  let z = 0.5e-8;
  let phi = 1e-4;
  let s = 1e-4;
  const ds = 0.006;
  let eqR = r;
  let eqZ = z;
  let passed = false;
  let neckR = 99;
  let neckZ = z;
  const pts: { r: number; z: number }[] = [{ r: 0, z: 0 }];

  for (let i = 0; i < 1600 && s < 6.5; i++) {
    const [nr, nz, np] = rk4(r, z, phi, ds);
    if (!Number.isFinite(nr) || (nr <= 0.01 && i > 20)) break;
    if (nr > eqR && !passed) {
      eqR = nr;
      eqZ = nz;
    }
    if (phi > Math.PI * 0.52) passed = true;
    if (passed && nr < neckR) {
      neckR = nr;
      neckZ = nz;
    }
    const targetR = eqR * targetTopOverEq;
    if (passed && neckR < 90 && nr > neckR && nr >= targetR) {
      const t = (targetR - r) / Math.max(nr - r, 1e-9);
      pts.push({ r: targetR, z: z + t * (nz - z) });
      break;
    }
    if (nz > 4.0) break;
    r = nr;
    z = nz;
    phi = np;
    s += ds;
    pts.push({ r, z });
  }

  const maxZ = Math.max(pts[pts.length - 1].z, 0.1);
  const safeEqR = Math.max(eqR, 0.1);
  const neckU = Math.max(0.04, Math.min(0.45, (maxZ - Math.min(neckZ, maxZ)) / maxZ));
  const eqU = Math.max(0.45, Math.min(0.92, (maxZ - eqZ) / maxZ));
  const r2 = new Float32Array(N_PEND_PROF);

  for (let i = 0; i < N_PEND_PROF; i++) {
    const u = i / (N_PEND_PROF - 1);
    if (u >= 1) {
      r2[i] = 0;
      continue;
    }
    const tz = (1 - u) * maxZ;
    let valR2 = 0;
    for (let j = 1; j < pts.length; j++) {
      if (pts[j].z >= tz) {
        const p0 = pts[j - 1];
        const p1 = pts[j];
        const t = (tz - p0.z) / Math.max(p1.z - p0.z, 1e-9);
        const r0Sq = (p0.r / safeEqR) ** 2;
        const r1Sq = (p1.r / safeEqR) ** 2;
        valR2 = Math.max(0, r0Sq + t * (r1Sq - r0Sq));
        break;
      }
    }
    // 仅在临界拉断最后阶段，沿真实 ODE 鞍点 u = neckU 平滑缩颈分离
    if (tearOff > 0.001) {
      const pinchGauss = Math.exp(-(((u - neckU) / 0.078) ** 2));
      const factor = Math.max(0, 1 - tearOff * 1.18 * pinchGauss);
      valR2 *= factor * factor;
    }
    r2[i] = valR2;
  }

  const baseNeckOverEq = neckR < 90 ? neckR / safeEqR : targetTopOverEq;
  const curNeckOverEq =
    tearOff > 0.001 ? baseNeckOverEq * Math.max(0, 1 - tearOff * 1.18) : baseNeckOverEq;

  return {
    r2,
    hOverEq: maxZ / safeEqR,
    neckU,
    neckOverEq: curNeckOverEq,
    eqU,
  };
}

export function DropDescentJourney() {
  const { locale } = useLocale();
  const { theme } = useTheme();
  const sectionRef = useRef<HTMLElement | null>(null);
  const glCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const hudCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const scrubbingRef = useRef(false);

  const [phase, setPhase] = useState(0);
  const [readout, setReadout] = useState({ p: 0, zMm: 48.0, timecode: "00:00:00.000" });
  const themeRef = useRef(theme);
  const localeRef = useRef(locale);
  themeRef.current = theme;
  localeRef.current = locale;

  const scrollToProgress = (targetP: number) => {
    const el = sectionRef.current;
    if (!el) return;
    const clamped = Math.max(0, Math.min(1, targetP));
    const maxScroll = Math.max(el.offsetHeight - window.innerHeight, 1);
    const y = el.offsetTop + clamped * maxScroll;
    window.scrollTo({ top: y, behavior: "auto" });
  };

  const smoothToPhase = (idx: number) => {
    const targets = [0.09, 0.28, 0.49, 0.70, 0.94];
    const el = sectionRef.current;
    if (!el) return;
    const maxScroll = Math.max(el.offsetHeight - window.innerHeight, 1);
    window.scrollTo({ top: el.offsetTop + targets[idx] * maxScroll, behavior: "smooth" });
  };

  useEffect(() => {
    const section = sectionRef.current;
    const glCanvas = glCanvasRef.current;
    const hudCanvas = hudCanvasRef.current;
    if (!section || !glCanvas || !hudCanvas) return;

    const gl = glCanvas.getContext("webgl2", { antialias: true, alpha: false });
    let program: WebGLProgram | null = null;
    const locs: Record<string, WebGLUniformLocation | null> = {};
    if (gl) {
      const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
      const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
      if (vs && fs) {
        program = gl.createProgram();
        if (program) {
          gl.attachShader(program, vs);
          gl.attachShader(program, fs);
          gl.linkProgram(program);
          if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            console.warn("Descent program link failed:", gl.getProgramInfoLog(program));
            program = null;
          } else {
            gl.useProgram(program);
            [
              "uRes",
              "uTime",
              "uP",
              "uVel",
              "uLightMode",
              "uDropPos",
              "uDropRad",
              "uDropAlpha",
              "uNeckP",
              "uPinchMix",
              "uScanMix",
              "uGateMix",
              "uAlertMix",
              "uSpeedMix",
              "uFloorMix",
              "uFloorY",
              "uImpact",
              "uSessMix",
              "uSessR",
              "uSatAlpha",
              "uPendNeedleY",
              "uPendH",
              "uPendScaleX",
              "uPendNeedleW",
              "uPendR2",
            ].forEach((name) => {
              locs[name] = gl.getUniformLocation(program!, name);
            });
          }
        }
      }
    }

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = window.innerWidth;
      const h = window.innerHeight;
      glCanvas.width = Math.round(w * dpr);
      glCanvas.height = Math.round(h * dpr);
      hudCanvas.width = Math.round(w * dpr);
      hudCanvas.height = Math.round(h * dpr);
    };
    resize();
    window.addEventListener("resize", resize);

    let targetP = 0;
    let smoothP = 0;
    let prevTargetP = 0;
    let smoothVel = 0;
    let lightMode =
      typeof document !== "undefined" && !document.documentElement.classList.contains("dark")
        ? 1
        : 0;
    let lastPhase = 0;
    let lastUiSync = 0;
    let inView = true;
    let rafId = 0;

    const updateTargetP = () => {
      const rect = section.getBoundingClientRect();
      const maxScroll = Math.max(rect.height - window.innerHeight, 1);
      targetP = Math.max(0, Math.min(1, -rect.top / maxScroll));
    };
    updateTargetP();
    smoothP = targetP;
    prevTargetP = targetP;

    const renderFrame = (nowMs: number) => {
      if (!inView) {
        rafId = 0;
        return;
      }
      updateTargetP();
      const tSec = nowMs * 0.001;
      const rawVel = targetP - prevTargetP;
      prevTargetP = targetP;
      smoothP += (targetP - smoothP) * 0.16;
      smoothVel += (rawVel - smoothVel) * 0.22;

      const targetLight = themeRef.current === "light" ? 1 : 0;
      lightMode += (targetLight - lightMode) * 0.12;

      const p = smoothP;
      const curPhase = getPhaseIndex(p);
      if (curPhase !== lastPhase) {
        lastPhase = curPhase;
        setPhase(curPhase);
      }
      if (nowMs - lastUiSync > 75) {
        lastUiSync = nowMs;
        setReadout({
          p,
          zMm: Math.max(0, (1 - p / 0.87) * 48),
          timecode: formatTimecode(p),
        });
      }

      const w = window.innerWidth;
      const h = window.innerHeight;
      const aspect = w / Math.max(h, 1);
      const isNarrow = w < 1024;
      const xFactor = isNarrow ? 0 : computeDropXFactor(p);
      const dropX = xFactor * aspect;

      // ---- 五幕连续物理状态机（断颈后针头高速向上抽离出画，彻底告别原地静止） ----
      const pinchMix = 1 - smoothstep(0.140, 0.146, p);
      const needleLift = smoothstep(0.140, 0.22, p);
      const neckP = Math.max(0, Math.min(1, p / 0.142));
      const needleBot = 0.875 + needleLift * 0.36;
      const needleHalfW = 0.048;
      const topOverEq = 0.56;
      const pendScaleX = needleHalfW / topOverEq; // ≈ 0.0857
      const stretchOde = smoothstep(0.0, 0.68, neckP);
      const tearOffOde = smoothstep(0.56, 0.96, neckP);
      // 真实 Young–Laplace 悬滴随重力演化：Bo 从 0.36 递减至 0.11
      const boOde = 0.36 - stretchOde * 0.25;
      const realPend =
        pinchMix > 0.005
          ? solveRealPinchPendant(boOde, tearOffOde, topOverEq)
          : {
              r2: new Float32Array(N_PEND_PROF),
              hOverEq: 2.74,
              neckU: 0.145,
              neckOverEq: 0.088,
              eqU: 0.62,
            };
      const pendH = pendScaleX * realPend.hOverEq;
      const pendEqY = needleBot - realPend.eqU * pendH;

      const scanMix = smoothstep(0.17, 0.23, p) * (1 - smoothstep(0.35, 0.40, p));
      const gateMix = smoothstep(0.37, 0.42, p) * (1 - smoothstep(0.57, 0.62, p));
      const speedMix = smoothstep(0.58, 0.65, p) * (1 - smoothstep(0.77, 0.83, p));
      // 病态拒测红宝石瞬闪（穿越第 4 门 Runs/Bo 警戒区时）
      const alertMix = Math.exp(-Math.pow((p - 0.520) / 0.024, 2)) * gateMix * 0.88;

      const floorMix = smoothstep(0.79, 0.86, p);
      const floorY = 0.25 + (1 - floorMix) * -0.18;
      const impact = p >= 0.855 ? Math.max(0, Math.min(1, (p - 0.855) / 0.11)) : 0;
      const sessMix = smoothstep(0.895, 0.945, p);
      const sessR = Math.min(0.145, aspect * 0.14);

      // 液滴垂直坐标 + 不可压缩体积守恒 Rayleigh l=2 振荡（Rx²·Ry = R0³）
      const r0Base = pendScaleX;
      let dropY = 0.50;
      let dropRx = r0Base;
      let dropRy = r0Base;
      // 严格无重叠切换：p=0.140 瞬间悬滴退场、独立水滴以精确赤道高度 pendEqY 接棒加速下落！
      const dropAlpha = smoothstep(0.139, 0.146, p) * (1 - smoothstep(0.895, 0.935, p));
      const satAlpha = smoothstep(0.142, 0.160, p) * (1 - smoothstep(0.24, 0.31, p));

      if (p < 0.21) {
        const ft = Math.max(0, (p - 0.140) / 0.070);
        const startY = 0.67;
        dropY = startY + (0.48 - startY) * (ft * ft * 0.65 + ft * 0.35);
        const eps = Math.sin(ft * 12 + tSec * 2.2) * Math.exp(-ft * 1.1) * 0.12;
        const scaleY = Math.max(0.78, 1 + eps);
        dropRy = r0Base * scaleY;
        dropRx = r0Base / Math.sqrt(scaleY);
      } else if (p < 0.80) {
        // 中段：高速摄影机同步跟拍；体积守恒振荡 + 滚轮速度拉伸
        dropY = 0.50 + Math.sin(p * 18.0 + tSec * 1.4) * 0.016;
        const speedStretch = Math.min(0.26, Math.abs(smoothVel) * 9.0 + speedMix * 0.16);
        const osc = Math.sin(p * 42.0 + tSec * 2.2) * 0.068;
        const scaleY = Math.max(0.75, 1 - osc + speedStretch);
        dropRy = 0.084 * scaleY;
        dropRx = 0.084 / Math.sqrt(scaleY);
      } else {
        // 末段：俯冲触底 → 体积守恒压扁冲击 → 回弹成座滴
        const dive = smoothstep(0.79, 0.865, p);
        const squash = impact > 0 && impact < 0.45 ? Math.sin((impact / 0.45) * Math.PI) : 0;
        const scaleY = Math.max(0.55, 1 - squash * 0.40);
        dropRy = 0.084 * scaleY;
        dropRx = 0.084 / Math.sqrt(scaleY);
        dropY = 0.50 - dive * (0.50 - (floorY + dropRy * 0.94));
      }

      if (gl && program) {
        gl.viewport(0, 0, glCanvas.width, glCanvas.height);
        gl.useProgram(program);
        gl.uniform2f(locs.uRes, glCanvas.width, glCanvas.height);
        gl.uniform1f(locs.uTime, tSec);
        gl.uniform1f(locs.uP, p);
        gl.uniform1f(locs.uVel, smoothVel);
        gl.uniform1f(locs.uLightMode, lightMode);
        gl.uniform2f(locs.uDropPos, dropX, dropY);
        gl.uniform2f(locs.uDropRad, dropRx, dropRy);
        gl.uniform1f(locs.uDropAlpha, dropAlpha);
        gl.uniform1f(locs.uNeckP, neckP);
        gl.uniform1f(locs.uPinchMix, pinchMix);
        gl.uniform1f(locs.uScanMix, scanMix);
        gl.uniform1f(locs.uGateMix, gateMix);
        gl.uniform1f(locs.uAlertMix, alertMix);
        gl.uniform1f(locs.uSpeedMix, speedMix);
        gl.uniform1f(locs.uFloorMix, floorMix);
        gl.uniform1f(locs.uFloorY, floorY);
        gl.uniform1f(locs.uImpact, impact);
        gl.uniform1f(locs.uSessMix, sessMix);
        gl.uniform1f(locs.uSessR, sessR);
        gl.uniform1f(locs.uSatAlpha, satAlpha);
        gl.uniform1f(locs.uPendNeedleY, needleBot);
        gl.uniform1f(locs.uPendH, pendH);
        gl.uniform1f(locs.uPendScaleX, pendScaleX);
        gl.uniform1f(locs.uPendNeedleW, needleHalfW);
        gl.uniform1fv(locs.uPendR2, realPend.r2);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      // ---- Canvas2D 精密 Leica 光学标尺微层 ----
      const ctx = hudCanvas.getContext("2d");
      if (ctx) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);

        const cx = w * 0.5 + dropX * h;
        const cy = (1 - dropY) * h;
        const isLight = lightMode > 0.5;
        const inkSub = isLight ? "rgba(24, 24, 27, 0.34)" : "rgba(255, 255, 255, 0.28)";
        const inkTeal = isLight ? "rgba(13, 148, 136, 0.85)" : "rgba(45, 212, 191, 0.82)";

        // Act IV: 旋转 Leica 同心镜头刻度环
        if (speedMix > 0.04) {
          ctx.save();
          ctx.globalAlpha = speedMix * 0.72;
          const rRing = Math.min(w, h) * 0.175;
          ctx.translate(cx, cy);
          ctx.strokeStyle = inkSub;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(0, 0, rRing, 0, Math.PI * 2);
          ctx.stroke();

          ctx.rotate(p * 3.8 + tSec * 0.08);
          for (let i = 0; i < 48; i++) {
            const ang = (i / 48) * Math.PI * 2;
            const major = i % 6 === 0;
            const r0 = rRing + (major ? -7 : -3);
            const r1 = rRing + (major ? 7 : 3);
            ctx.beginPath();
            ctx.moveTo(Math.cos(ang) * r0, Math.sin(ang) * r0);
            ctx.lineTo(Math.cos(ang) * r1, Math.sin(ang) * r1);
            ctx.stroke();
          }
          ctx.restore();
        }

        // Act II: 倾斜激光光幕微标
        if (scanMix > 0.08 && w >= 640) {
          ctx.save();
          ctx.globalAlpha = scanMix * 0.85;
          ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillStyle = inkTeal;
          ctx.textAlign = "center";
          ctx.fillText("IBP ×8 · POLARITY LOCK", cx, cy - dropRy * h - 22);
          ctx.restore();
        }

        // Act V: 稳态 90° 座滴三相接触点切线激光针
        if (sessMix > 0.08) {
          const fy = (1 - floorY) * h;
          const rPx = sessR * h;
          const leg = rPx * 0.56;
          ctx.save();
          ctx.globalAlpha = sessMix;
          ctx.strokeStyle = inkTeal;
          ctx.lineWidth = 1.8;
          // 左侧 90° 竖直切线
          ctx.beginPath();
          ctx.moveTo(cx - rPx, fy);
          ctx.lineTo(cx - rPx, fy - leg);
          ctx.stroke();
          // 右侧 90° 竖直切线
          ctx.beginPath();
          ctx.moveTo(cx + rPx, fy);
          ctx.lineTo(cx + rPx, fy - leg);
          ctx.stroke();
          // 接触点光圈
          [cx - rPx, cx + rPx].forEach((tx) => {
            ctx.fillStyle = isLight ? "#0d9488" : "#2dd4bf";
            ctx.beginPath();
            ctx.arc(tx, fy, 3.2, 0, Math.PI * 2);
            ctx.fill();
          });
          ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillStyle = inkTeal;
          ctx.textAlign = "left";
          ctx.fillText("90.0° LOCK", cx + rPx + 14, fy - 10);
          ctx.restore();
        }

        // Act I: 精密追踪真实 ODE 最细鞍点颈部的光学卡尺标尺
        if (pinchMix > 0.12 && w >= 768) {
          const yNeck = needleBot - realPend.neckU * pendH;
          const rNeck = realPend.neckOverEq * pendScaleX;
          const ratioD = Math.max(0, rNeck / needleHalfW).toFixed(2);

          const neckYPx = (1 - yNeck) * h;
          const rMinPx = Math.max(2, rNeck * h);
          const lineSpan = 104;

          ctx.save();
          ctx.globalAlpha = pinchMix * 0.82;
          ctx.strokeStyle = inkSub;
          ctx.setLineDash([2, 4]);
          ctx.beginPath();
          ctx.moveTo(cx - lineSpan, neckYPx);
          ctx.lineTo(cx + lineSpan, neckYPx);
          ctx.stroke();
          ctx.setLineDash([]);

          // 两侧向内指向真实 Young–Laplace 鞍点边缘的光学卡尺箭头
          ctx.strokeStyle = inkTeal;
          ctx.fillStyle = isLight ? "#0d9488" : "#2dd4bf";
          ctx.lineWidth = 1.25;
          [-1, 1].forEach((dir) => {
            const tipX = cx + dir * (rMinPx + 4);
            const tailX = cx + dir * (rMinPx + 22);
            ctx.beginPath();
            ctx.moveTo(tailX, neckYPx);
            ctx.lineTo(tipX, neckYPx);
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(tipX, neckYPx);
            ctx.lineTo(tipX + dir * 5, neckYPx - 3);
            ctx.lineTo(tipX + dir * 5, neckYPx + 3);
            ctx.closePath();
            ctx.fill();
          });

          ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillStyle = isLight ? "rgba(24,24,27,0.74)" : "rgba(244,244,245,0.78)";
          ctx.textAlign = "left";
          ctx.fillText(
            rNeck < 0.002 ? "PINCH-OFF · d = 0" : `d_neck = ${ratioD} D₀`,
            cx + lineSpan + 10,
            neckYPx + 3.5
          );
          ctx.restore();
        }

        // 右侧安全边极简 Leica 垂直毫米高度标尺（随下落深度加速向上疾走，提供强烈下落参照系）
        if (w >= 960) {
          const rx = w - 26;
          const zPx = Math.pow(Math.max(0, Math.min(1, p)), 1.35) * 920;
          const topBound = 104;
          const botBound = h - 98;
          ctx.save();
          ctx.globalAlpha = 0.65;
          ctx.strokeStyle = inkSub;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(rx, topBound);
          ctx.lineTo(rx, botBound);
          ctx.stroke();

          ctx.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillStyle = isLight ? "rgba(24,24,27,0.52)" : "rgba(244,244,245,0.48)";
          ctx.textAlign = "right";
          for (let mm = -20; mm <= 80; mm += 2) {
            const ty = topBound + (botBound - topBound) * 0.42 + (mm * 16 - zPx);
            if (ty < topBound || ty > botBound) continue;
            const major = mm % 10 === 0;
            ctx.beginPath();
            ctx.moveTo(rx - (major ? 10 : 5), ty);
            ctx.lineTo(rx, ty);
            ctx.stroke();
            if (major && mm >= 0 && mm <= 50) {
              ctx.fillText(`${mm}`, rx - 14, ty + 3);
            }
          }
          // 中央固定高度游标指针
          const ptrY = topBound + (botBound - topBound) * 0.42;
          ctx.fillStyle = isLight ? "#0d9488" : "#2dd4bf";
          ctx.beginPath();
          ctx.moveTo(rx - 2, ptrY);
          ctx.lineTo(rx + 6, ptrY - 4);
          ctx.lineTo(rx + 6, ptrY + 4);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }

      rafId = requestAnimationFrame(renderFrame);
    };

    const io = new IntersectionObserver(
      (entries) => {
        const visible = entries[0]?.isIntersecting ?? false;
        inView = visible;
        if (visible && !rafId) {
          rafId = requestAnimationFrame(renderFrame);
        }
      },
      { threshold: 0.01 }
    );
    io.observe(section);
    rafId = requestAnimationFrame(renderFrame);

    return () => {
      io.disconnect();
      if (rafId) cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    };
  }, []);

  const handleTrackPointer = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = trackRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
    scrollToProgress(ratio);
  };

  const curMeta = PHASES[phase];

  return (
    <section
      id="drop-journey"
      ref={sectionRef}
      className="relative h-[520vh] min-h-[3900px] bg-white dark:bg-black transition-colors duration-300"
    >
      <div className="sticky top-0 h-[100svh] min-h-[680px] w-full overflow-hidden">
        {/* 全幅 WebGL2 + Canvas2D 电影画布 */}
        <canvas ref={glCanvasRef} className="absolute inset-0 w-full h-full block" />
        <canvas ref={hudCanvasRef} className="absolute inset-0 w-full h-full block pointer-events-none" />

        {/* 顶部极简高速摄影机元数据条 */}
        <div className="absolute top-[64px] inset-x-5 sm:inset-x-10 flex items-center justify-between text-[10.5px] sm:text-[11px] font-mono z-20 pointer-events-none">
          <div className="flex items-center gap-2.5 text-zinc-700 dark:text-zinc-300">
            <span className="w-1.5 h-1.5 rounded-full bg-teal-500 status-pulse" />
            <span className="font-semibold tracking-[0.14em]">
              {curMeta.code} / 05
            </span>
            <span className="text-zinc-400 dark:text-zinc-600">·</span>
            <span className="tracking-[0.12em] uppercase">
              {locale === "zh" ? curMeta.tagZh : curMeta.tagEn}
            </span>
          </div>
          <div className="flex items-center gap-3 text-zinc-500 dark:text-zinc-400 tabular-nums">
            <span className="hidden sm:inline">
              {locale === "zh" ? "滚轮上下拉片" : "Scroll to scrub"}
            </span>
            <span className="text-zinc-800 dark:text-zinc-200 font-semibold">
              z = {readout.zMm.toFixed(1)} mm
            </span>
          </div>
        </div>

        {/* 桌面端：去方框化电影雕塑排版层（宽屏限制在 1440px 居中画框内，杜绝贴边飞出） */}
        <div className="hidden lg:block pointer-events-none absolute inset-0 z-20">
          <div className="max-w-[1440px] mx-auto w-full h-full relative">
          <AnimatePresence mode="wait">
            {/* Act I — 居中水滴 · 左右对称双翼 */}
            {phase === 0 && (
              <motion.div
                key="film-phase-0"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -16 }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                className="w-full h-full relative"
              >
                <div className="film-left-zone absolute left-8 xl:left-16 top-1/2 -translate-y-1/2 w-[270px] xl:w-[330px] pl-5 border-l border-black/15 dark:border-white/20">
                  <div className="text-[10.5px] font-mono uppercase tracking-[0.22em] text-zinc-500 dark:text-zinc-400 mb-3">
                    10,000 FPS · PINCH-OFF
                  </div>
                  <h2 className="text-[32px] xl:text-[42px] font-bold tracking-[-0.036em] leading-[1.18] [text-wrap:balance] apple-headline-gradient">
                    {locale === "zh" ? "脱离针尖的那一毫秒。" : "The millisecond gravity wins."}
                  </h2>
                  <p className="mt-3.5 text-[14px] leading-[1.72] text-zinc-600 dark:text-zinc-400">
                    {locale === "zh"
                      ? "向上滚倒放液桥回缩，向下滚跟随水滴坠落，逐帧拆解光学与数学防线。"
                      : "Scroll up to rewind the neck, down to fall alongside the drop through every optical layer."}
                  </p>
                </div>

                <div className="film-right-zone absolute right-8 xl:right-16 top-1/2 -translate-y-1/2 w-[270px] xl:w-[330px] text-right">
                  <div className="text-[10.5px] font-mono uppercase tracking-[0.2em] text-zinc-500 dark:text-zinc-400 mb-1">
                    {locale === "zh" ? "球冠合成理论极限" : "Analytic cap ceiling"}
                  </div>
                  <div className="text-[64px] xl:text-[82px] font-bold font-mono tracking-[-0.055em] leading-[1.12] platinum-accent-gradient tabular-nums">
                    0.02°
                  </div>
                  <div className="mt-4 space-y-2.5 border-t border-black/10 dark:border-white/15 pt-4 text-[12px] font-mono">
                    <div className="flex justify-between gap-3 text-zinc-600 dark:text-zinc-400">
                      <span>{locale === "zh" ? "合成最大值" : "Cap max"}</span>
                      <span className="text-zinc-900 dark:text-white font-semibold">0.08°</span>
                    </div>
                    <div className="flex justify-between gap-3 text-zinc-600 dark:text-zinc-400">
                      <span>{locale === "zh" ? "hist_5 清晰回放" : "hist_5 replay"}</span>
                      <span className="text-zinc-900 dark:text-white font-semibold">0.66°</span>
                    </div>
                    <div className="text-[10.5px] leading-relaxed text-zinc-500 dark:text-zinc-500 pt-1">
                      {locale === "zh"
                        ? "口径：0.1° 为研发目标未经过标样验收；hist_5 为历史诊断回放。"
                        : "Note: 0.1° R&D target pending standards; hist_5 = diagnostic replay."}
                    </div>
                  </div>
                </div>
              </motion.div>
            )}

            {/* Act II — 水滴左偏 · 右侧开放画廊 */}
            {phase === 1 && (
              <motion.div
                key="film-phase-1"
                initial={{ opacity: 0, x: 24 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -18 }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                className="w-full h-full relative"
              >
                <div className="film-right-zone absolute left-[52%] right-8 xl:right-16 top-1/2 -translate-y-1/2 max-w-[520px]">
                  <div className="text-[10.5px] font-mono uppercase tracking-[0.22em] text-teal-600 dark:text-teal-400 mb-3">
                    02 · {locale === "zh" ? "超分重构与锁线" : "SR RESCUE & LINE LOCK"}
                  </div>
                  <div className="flex items-baseline gap-3.5 font-mono mb-3">
                    <span className="text-[36px] xl:text-[46px] font-bold text-zinc-400 dark:text-zinc-500 line-through leading-[1.12] tabular-nums">
                      174.0°
                    </span>
                    <span className="text-2xl text-zinc-400">→</span>
                    <span className="text-[48px] xl:text-[62px] font-bold platinum-accent-gradient leading-[1.12] tabular-nums">
                      89.1°
                    </span>
                  </div>
                  <h2 className="text-[28px] xl:text-[36px] font-bold tracking-[-0.032em] leading-[1.18] [text-wrap:balance] apple-headline-gradient">
                    {locale === "zh" ? "穿过光幕，剔除伪影。" : "Cross the veil. Drop the artifact."}
                  </h2>
                  <p className="mt-3 text-[14px] leading-[1.72] text-zinc-600 dark:text-zinc-400">
                    {locale === "zh"
                      ? "旧版 detailEnhance 破坏灰度极性导致掩码溢出；双三次 + 8 次 IBP 迭代反投影完整守住原始物理梯度。"
                      : "Legacy detailEnhance inverted local polarity; bicubic + 8-iter IBP restores the true optical gradient."}
                  </p>
                  <div className="mt-5 grid grid-cols-2 gap-6 border-t border-black/10 dark:border-white/15 pt-4 font-mono">
                    <div>
                      <div className="text-[22px] font-bold text-zinc-900 dark:text-white">&lt; 0.2 px</div>
                      <div className="text-[11px] text-zinc-500 dark:text-zinc-400 mt-0.5">
                        {locale === "zh" ? "17 帧固定机位锁线漂移" : "17-frame baseline drift"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[22px] font-bold text-zinc-900 dark:text-white">≤ 1 GB</div>
                      <div className="text-[11px] text-zinc-500 dark:text-zinc-400 mt-0.5">
                        {locale === "zh" ? "AVI 原片直读不转码" : "Direct AVI without transcode"}
                      </div>
                    </div>
                  </div>
                </div>
              </motion.div>
            )}

            {/* Act III — 水滴右偏 · 左侧五门参数标尺 */}
            {phase === 2 && (
              <motion.div
                key="film-phase-2"
                initial={{ opacity: 0, x: -24 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: 18 }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                className="w-full h-full relative"
              >
                <div className="film-left-zone absolute left-8 xl:left-16 right-[52%] top-1/2 -translate-y-1/2 max-w-[500px]">
                  <div className="text-[10.5px] font-mono uppercase tracking-[0.22em] text-zinc-500 dark:text-zinc-400 mb-2">
                    03 · {locale === "zh" ? "物理硬拒测契约" : "HARD REFUSAL CONTRACT"}
                  </div>
                  <h2 className="text-[36px] xl:text-[48px] font-bold tracking-[-0.04em] leading-[1.18] apple-headline-gradient">
                    {locale === "zh" ? "五道激光门。" : "Five laser gates."}
                  </h2>
                  <p className="mt-2 text-[13.5px] leading-[1.68] text-zinc-600 dark:text-zinc-400">
                    {locale === "zh"
                      ? "任一硬门失守，界面张力 γ 与不确定度强制锁死 None，绝不猜测。"
                      : "Any failed hard gate locks γ and uncertainty to None — zero fabricated estimates."}
                  </p>
                  <div className="mt-5 space-y-2.5 border-t border-black/10 dark:border-white/15 pt-4 font-mono">
                    {GATES_DATA.map((g) => {
                      const lit = readout.p >= g.pAt - 0.012;
                      return (
                        <div
                          key={g.key}
                          className={`flex items-center justify-between gap-3 py-1 transition-opacity duration-300 ${
                            lit ? "opacity-100" : "opacity-35"
                          }`}
                        >
                          <div className="flex items-center gap-2.5 min-w-0">
                            <span
                              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                                lit
                                  ? g.hard
                                    ? "bg-teal-500 shadow-[0_0_8px_rgba(20,184,166,0.9)]"
                                    : "bg-amber-400"
                                  : "bg-zinc-400 dark:bg-zinc-600"
                              }`}
                            />
                            <span className="text-[13px] font-bold text-zinc-900 dark:text-white shrink-0">
                              {g.key}
                            </span>
                            <span className="text-[11px] font-sans text-zinc-500 dark:text-zinc-400 truncate">
                              {locale === "zh" ? g.zh : g.en}
                            </span>
                          </div>
                          <span className="text-[11.5px] text-zinc-700 dark:text-zinc-300 shrink-0 tabular-nums">
                            {g.cond}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </motion.div>
            )}

            {/* Act IV — 居中极速水滴 + Leica 刻度环 + 双翼工程指标 */}
            {phase === 3 && (
              <motion.div
                key="film-phase-3"
                initial={{ opacity: 0, y: 18 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -16 }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                className="w-full h-full relative"
              >
                <div className="film-left-zone absolute left-8 xl:left-16 top-1/2 -translate-y-1/2 w-[265px] xl:w-[320px]">
                  <div className="text-[10.5px] font-mono uppercase tracking-[0.22em] text-zinc-500 dark:text-zinc-400 mb-1">
                    {locale === "zh" ? "WINDOWS 单文件全离线" : "PORTABLE SINGLE-FILE EXE"}
                  </div>
                  <div className="text-[52px] xl:text-[66px] font-bold font-mono tracking-[-0.048em] leading-[1.12] apple-headline-gradient tabular-nums">
                    77.8<span className="text-2xl ml-1 text-zinc-500">MB</span>
                  </div>
                  <div className="mt-4 pt-4 border-t border-black/10 dark:border-white/15 space-y-2 text-[12.5px] text-zinc-600 dark:text-zinc-400">
                    <div className="flex justify-between font-mono">
                      <span>PyTorch</span>
                      <span className="text-zinc-900 dark:text-white font-semibold">0 MB</span>
                    </div>
                    <div className="flex justify-between font-mono">
                      <span>{locale === "zh" ? "自动化测试" : "Test suite"}</span>
                      <span className="text-zinc-900 dark:text-white font-semibold">413 Tests</span>
                    </div>
                    <div className="text-[11.5px] leading-relaxed pt-1">
                      {locale === "zh"
                        ? "零联网遥测，仅监听 127.0.0.1 本机回环。"
                        : "Zero telemetry. Strictly 127.0.0.1 loopback."}
                    </div>
                  </div>
                </div>

                <div className="film-right-zone absolute right-8 xl:right-16 top-1/2 -translate-y-1/2 w-[265px] xl:w-[320px] text-right">
                  <div className="text-[10.5px] font-mono uppercase tracking-[0.22em] text-zinc-500 dark:text-zinc-400 mb-1">
                    FPN-1M (B580) · PROD NO-GO
                  </div>
                  <div className="text-[52px] xl:text-[66px] font-bold font-mono tracking-[-0.048em] leading-[1.12] platinum-accent-gradient tabular-nums">
                    1.25<span className="text-2xl ml-1 text-zinc-500">ms</span>
                  </div>
                  <div className="mt-4 pt-4 border-t border-black/10 dark:border-white/15 space-y-2 text-[12px] text-zinc-600 dark:text-zinc-400">
                    <div className="flex justify-between font-mono">
                      <span>24T fwd / e2e</span>
                      <span className="text-zinc-900 dark:text-white font-semibold">1.25 / 5.43 ms</span>
                    </div>
                    <div className="flex justify-between font-mono">
                      <span>1T fwd / e2e</span>
                      <span className="text-zinc-900 dark:text-white font-semibold">5.04 / 8.75 ms</span>
                    </div>
                    <div className="text-[11px] leading-relaxed pt-1 text-zinc-500 dark:text-zinc-500">
                      {locale === "zh"
                        ? "默认生产保持纯物理 P0；10 行 Python 扩展热重载免重打包。"
                        : "Default prod stays pure-physics P0. 10-line hot-reload plugins."}
                    </div>
                  </div>
                </div>
              </motion.div>
            )}

            {/* Act V — 触底落定 90.0° · 顶部安全带终幕 */}
            {phase === 4 && (
              <motion.div
                key="film-phase-4"
                initial={{ opacity: 0, y: 18 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -14 }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                className="absolute inset-x-0 top-[11vh] px-6 text-center pointer-events-auto"
              >
                <div className="text-[10.5px] font-mono uppercase tracking-[0.24em] text-teal-600 dark:text-teal-400 mb-2">
                  05 · TOUCHDOWN &amp; HONEST AUDIT
                </div>
                <div className="text-[52px] xl:text-[72px] font-bold font-mono tracking-[-0.05em] leading-[1.12] platinum-accent-gradient tabular-nums">
                  90.0°
                </div>
                <h2 className="mt-1 text-[28px] xl:text-[40px] font-bold tracking-[-0.036em] leading-[1.18] [text-wrap:balance] apple-headline-gradient">
                  {locale === "zh" ? "落定，只是实验室的开始。" : "Touchdown. Now take the wheel."}
                </h2>
                <p className="mt-2.5 text-[12px] font-mono text-zinc-500 dark:text-zinc-400 max-w-4xl mx-auto">
                  {locale === "zh"
                    ? "B3 OOD (n=3000)：神经误接受 0 / 3000 · 最终 Rescue FA 201 / 3000（继承自 P0）· blind_test_14 保持封存"
                    : "B3 OOD (n=3000): Neural FA 0 / 3000 · Final Rescue FA 201 / 3000 (from P0) · blind_test_14 sealed"}
                </p>
                <a
                  href="#bento"
                  className="mt-5 inline-flex items-center gap-2 h-10 px-6 rounded-full bg-zinc-900 text-white dark:bg-white dark:text-black text-[13px] font-semibold hover:opacity-90 transition-opacity shadow-lg"
                >
                  <span>{locale === "zh" ? "继续浏览参数亮点与 6 大实时引擎" : "Explore Highlights & 6 Live Labs"}</span>
                  <ArrowDown className="w-4 h-4" />
                </a>
              </motion.div>
            )}
          </AnimatePresence>
          </div>
        </div>

        {/* 移动端轻量底部摘要（< lg） */}
        <div className="lg:hidden absolute inset-x-4 bottom-[86px] z-20 pointer-events-none text-center">
          <div className="inline-block rounded-2xl px-4 py-2.5 bg-white/85 dark:bg-[#121216]/85 backdrop-blur-xl border border-black/[0.08] dark:border-white/[0.12]">
            <div className="text-[11px] font-mono font-bold text-zinc-900 dark:text-white">
              {phase === 0 && "0.02° · Pinch-off"}
              {phase === 1 && "174.0° → 89.1° · IBP ×8"}
              {phase === 2 && "5 Hard Gates · γ = None"}
              {phase === 3 && "77.8 MB · 413 Tests · 1.25 ms (24T)"}
              {phase === 4 && "90.0° · OOD FA 0 / 201 (Rescue)"}
            </div>
          </div>
        </div>

        {/* 底部 Phantom Flex4K 高速胶片拉片时间轴（可点击 + 可按住左右拖拽精确拉片） */}
        <div className="absolute bottom-4 inset-x-0 flex justify-center px-3 z-30">
          <div className="film-timeline-bar flex flex-col gap-1.5 w-full max-w-[740px] px-4 py-2.5 rounded-2xl bg-white/85 dark:bg-[#121216]/85 backdrop-blur-2xl border border-black/[0.10] dark:border-white/[0.14] shadow-[0_14px_40px_rgba(0,0,0,0.12)] dark:shadow-[0_16px_48px_rgba(0,0,0,0.72)]">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-0.5 overflow-x-auto">
                {PHASES.map((item) => {
                  const active = phase === item.index;
                  return (
                    <button
                      key={item.index}
                      type="button"
                      onClick={() => smoothToPhase(item.index)}
                      className={`px-2 py-0.5 rounded-full text-[10.5px] font-mono transition-colors whitespace-nowrap shrink-0 ${
                        active
                          ? "bg-zinc-900 text-white dark:bg-white dark:text-black font-semibold"
                          : "text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white"
                      }`}
                    >
                      {item.code} {locale === "zh" ? item.shortZh : item.shortEn}
                    </button>
                  );
                })}
              </div>
              <span className="hidden sm:inline text-[10.5px] font-mono text-zinc-500 dark:text-zinc-400 tabular-nums shrink-0">
                {readout.timecode}
              </span>
            </div>

            {/* 交互式胶片 Scrubbing 轨道 */}
            <div
              ref={trackRef}
              onPointerDown={(e) => {
                scrubbingRef.current = true;
                e.currentTarget.setPointerCapture(e.pointerId);
                handleTrackPointer(e);
              }}
              onPointerMove={(e) => {
                if (scrubbingRef.current) handleTrackPointer(e);
              }}
              onPointerUp={() => {
                scrubbingRef.current = false;
              }}
              onPointerCancel={() => {
                scrubbingRef.current = false;
              }}
              className="relative h-4 flex items-center cursor-ew-resize touch-none select-none"
              role="slider"
              aria-label={locale === "zh" ? "水滴下坠拉片进度" : "Drop descent filmstrip scrubber"}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(readout.p * 100)}
            >
              <div className="w-full h-[3px] rounded-full bg-black/[0.10] dark:bg-white/[0.14] overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-optical via-teal-400 to-optical"
                  style={{ width: `${Math.max(2, readout.p * 100)}%` }}
                />
              </div>
              {/* 章节刻度点 */}
              {[0.18, 0.38, 0.60, 0.80].map((mark) => (
                <span
                  key={mark}
                  className="absolute top-1/2 -translate-y-1/2 w-[1.5px] h-2.5 bg-black/25 dark:bg-white/30 pointer-events-none"
                  style={{ left: `${mark * 100}%` }}
                />
              ))}
              {/* 当前播放头游标 */}
              <span
                className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full bg-zinc-900 dark:bg-white ring-2 ring-white dark:ring-black shadow-md pointer-events-none"
                style={{ left: `${readout.p * 100}%` }}
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
