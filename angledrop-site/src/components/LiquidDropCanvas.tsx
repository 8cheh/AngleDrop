"use client";

import React, { useEffect, useRef } from "react";
import { solveSessileYoungLaplace, solvePendantYoungLaplace } from "@/lib/physics";

const N_PROF = 128;

export interface LiquidDropState {
  act: number;
  thetaDeg: number;
  bond: number;
  pendantMix: number;
  refusalMix: number;
  deltaYPx: number;
  /** Act 6 动态铺展进度 [0..1]：0=刚接触(128°)，1=铺展终态(68°)，由外层播一次后交权滑块 */
  spreadProgress: number;
  /** Act 7 手动触发悬滴滴落的递增 ID */
  dripTriggerId: number;
  dragThetaOffset: number;
  dragBondOffset: number;
  theme: "dark" | "light";
  locale: "zh" | "en";
}

interface Ripple {
  x: number;
  y: number;
  startSec: number;
}

const VERT_SRC = `#version 300 es
precision highp float;
in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

/**
 * 2026 Apple Liquid Glass 物理旋转体光学着色器：
 * - 128 点半径平方 r²(u) + Catmull-Rom 三次样条（彻底消除顶点尖角）
 * - 支持座滴与悬滴两个独立剖面同时按 uPendantMix 连续慢放交叉过渡（零硬跳变！）
 * - 原生 Dark Obsidian / Light Alabaster 双摄影棚 + RGB 色散 + 毛细表面波涟漪
 */
const FRAG_SRC = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform vec2 uRes;
uniform float uTime;
uniform vec2 uMouse;
uniform float uSessBaseY;
uniform float uSessH;
uniform float uSessScaleX;
uniform float uPendBaseY;
uniform float uPendH;
uniform float uPendScaleX;
uniform vec4 uFallingDrop;    // x=centerYNorm, y=radiusXNorm, z=radiusYNorm, w=alpha
uniform float uPendantMix;    // 0.0 = 座滴, 1.0 = 悬滴（连续丝滑过渡）
uniform float uRefusalMix;
uniform float uLightMode;
uniform float uPolaritySplit;
uniform float uLaserMix;
uniform float uLaserY;
uniform float uSessR2[128];
uniform float uPendR2[128];
uniform vec4 uRipples[4];

float readSessR2(int idx) { return uSessR2[clamp(idx, 0, 127)]; }
float readPendR2(int idx) { return uPendR2[clamp(idx, 0, 127)]; }

vec2 sampleCatmull(float p0, float p1, float p2, float p3, float t) {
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

vec2 sampleProfile(float u, int isPend) {
  float f = clamp(u, 0.0, 1.0) * 127.0;
  float idx = floor(f);
  float t = f - idx;
  int i = int(idx);
  if (isPend == 0) {
    return sampleCatmull(readSessR2(i - 1), readSessR2(i), readSessR2(i + 1), readSessR2(i + 2), t);
  }
  return sampleCatmull(readPendR2(i - 1), readPendR2(i), readPendR2(i + 1), readPendR2(i + 2), t);
}

vec3 studioEnvDark(vec3 dir, vec2 mouseShift, float refusal) {
  vec3 d = normalize(dir + vec3(mouseShift.x * 0.25, mouseShift.y * 0.16, 0.0));
  vec3 base = mix(vec3(0.012, 0.013, 0.017), vec3(0.068, 0.072, 0.084), smoothstep(-0.6, 0.85, d.y));
  float softboxTop = smoothstep(0.32, 0.88, d.y) * smoothstep(0.85, -0.1, abs(d.x - 0.18));
  base += vec3(1.18, 1.19, 1.24) * pow(softboxTop, 1.45) * 0.94;
  float stripL = exp(-pow((d.x + 0.62) * 5.2, 2.0)) * smoothstep(-0.35, 0.55, d.y) * smoothstep(0.95, 0.35, d.y);
  base += vec3(0.80, 0.88, 1.0) * stripL * 0.95;
  float stripR = exp(-pow((d.x - 0.68) * 6.0, 2.0)) * smoothstep(-0.25, 0.35, d.y) * smoothstep(0.85, 0.25, d.y);
  base += vec3(0.98, 0.89, 0.80) * stripR * 0.55;
  float horizon = exp(-pow((d.y + 0.04) * 14.0, 2.0));
  base += vec3(0.28, 0.30, 0.34) * horizon * 0.55;
  vec3 rubyTint = vec3(1.0, 0.16, 0.14) * (0.28 + 0.6 * softboxTop + 0.5 * stripL);
  return mix(base, rubyTint + base * 0.35, refusal * 0.72);
}

vec3 studioEnvLight(vec3 dir, vec2 mouseShift, float refusal) {
  vec3 d = normalize(dir + vec3(mouseShift.x * 0.22, mouseShift.y * 0.15, 0.0));
  vec3 base = mix(vec3(0.55, 0.60, 0.68), vec3(0.98, 0.99, 1.0), smoothstep(-0.55, 0.72, d.y));
  float flagL = exp(-pow((d.x + 0.74) * 4.5, 2.0));
  float flagR = exp(-pow((d.x - 0.78) * 4.8, 2.0));
  base *= 1.0 - (flagL * 0.52 + flagR * 0.42);
  float topBox = smoothstep(0.35, 0.85, d.y);
  base += vec3(0.28, 0.30, 0.32) * topBox;
  base = mix(base, vec3(0.84, 0.91, 0.99), 0.18 * (1.0 - abs(d.y)));
  vec3 rubyTint = vec3(0.92, 0.18, 0.18) * (0.45 + 0.55 * topBox);
  return mix(base, rubyTint, refusal * 0.65);
}

vec3 studioEnv(vec3 dir, vec2 mouseShift, float refusal, float lightMix) {
  return mix(
    studioEnvDark(dir, mouseShift, refusal),
    studioEnvLight(dir, mouseShift, refusal),
    lightMix
  );
}

bool evalDrop(vec2 p, float baseY, float dropH, float scaleX, int isPend, out vec3 N, out float depth, out float euclidDist) {
  float dy = isPend == 0 ? (p.y - baseY) : (baseY - p.y);
  if (dy < 0.0 || dy > dropH) return false;
  float u = dy / max(dropH, 1e-4);
  vec2 prof = sampleProfile(u, isPend);
  float r2Surf = prof.x * scaleX * scaleX;
  float dr2dy = prof.y * scaleX * scaleX / max(dropH, 1e-4);
  float val = r2Surf - p.x * p.x;
  if (val < 0.0) return false;
  depth = sqrt(max(val, 0.0));

  float gradLen = max(length(vec2(-2.0 * p.x, (isPend == 0 ? 1.0 : -1.0) * dr2dy)), 1e-4);
  euclidDist = val / gradLen;

  float dirSign = isPend == 0 ? 1.0 : -1.0;
  vec3 nLocal = vec3(p.x, dirSign * (-0.5 * dr2dy), depth);

  float rSurfApprox = sqrt(max(r2Surf, 1e-5));
  for (int i = 0; i < 4; i++) {
    vec4 rp = uRipples[i];
    if (rp.w > 0.5 && rp.z >= 0.0 && rp.z < 3.6) {
      vec2 rel = (p - vec2(rp.x, rp.y)) / max(dropH, 0.1);
      float dist = length(rel);
      float waveFront = rp.z * 0.85;
      float ring = exp(-pow((dist - waveFront) * 9.5, 2.0));
      float decay = exp(-rp.z * 1.45);
      float slope = cos((dist - waveFront) * 38.0) * ring * decay * 0.28;
      vec2 dir2 = dist > 1e-4 ? rel / dist : vec2(0.0);
      nLocal.xy += dir2 * slope * rSurfApprox;
    }
  }

  N = normalize(nLocal);
  return true;
}

vec3 shadeDrop(vec3 N, float depth, float scaleX, float localLight, float refusal) {
  vec3 V = vec3(0.0, 0.0, 1.0);
  float NoV = max(dot(N, V), 0.0);
  float fresnel = 0.03 + 0.97 * pow(1.0 - NoV, 4.0);

  vec3 refrR = refract(-V, N, 1.0 / 1.320);
  vec3 refrG = refract(-V, N, 1.0 / 1.333);
  vec3 refrB = refract(-V, N, 1.0 / 1.352);
  vec3 colRefr = vec3(
    studioEnv(refrR, uMouse * 1.25, refusal, localLight).r,
    studioEnv(refrG, uMouse * 1.25, refusal, localLight).g,
    studioEnv(refrB, uMouse * 1.25, refusal, localLight).b
  );
  vec3 colRefl = studioEnv(reflect(-V, N), uMouse, refusal, localLight);

  vec3 absorbDark = mix(vec3(0.84, 0.92, 1.0), vec3(1.0, 0.30, 0.28), refusal);
  vec3 absorbLight = mix(vec3(0.58, 0.72, 0.88), vec3(0.95, 0.24, 0.24), refusal);
  float thickness = clamp(depth / max(scaleX, 0.05), 0.0, 1.2);
  colRefr *= mix(vec3(1.0), mix(absorbDark, absorbLight, localLight), thickness * mix(0.48, 0.36, localLight));

  float specMain = pow(max(0.0, dot(N, normalize(vec3(-0.34 + uMouse.x * 0.28, 0.64, 0.72)))), 42.0);
  float specRim = pow(max(0.0, dot(N, normalize(vec3(0.58 - uMouse.x * 0.18, 0.42, 0.56)))), 30.0);
  vec3 spec = vec3(1.0, 0.99, 0.98) * specMain * mix(2.2, 1.45, localLight) + vec3(0.88, 0.94, 1.0) * specRim * 0.7;

  float rim = pow(1.0 - NoV, 5.2);
  vec3 iridDark = mix(
    0.5 + 0.5 * cos(6.28318 * (vec3(0.0, 0.33, 0.67) + N.x * 0.42 + N.y * 0.25 + uTime * 0.06)),
    vec3(1.0, 0.22, 0.20),
    refusal
  );
  vec3 rimDarkAdd = iridDark * rim * (0.48 + 0.28 * refusal);
  vec3 iridLight = mix(
    0.5 + 0.5 * cos(6.28318 * (vec3(0.0, 0.33, 0.67) + NoV * 1.45 + N.x * 0.42 - N.y * 0.28 + uTime * 0.06)),
    vec3(0.82, 0.14, 0.16),
    refusal
  );
  vec3 rimLightTint = mix(vec3(0.08, 0.12, 0.21), vec3(0.75, 0.12, 0.12), refusal);

  vec3 dropDark = mix(colRefr * 0.72, colRefl * 1.15, clamp(fresnel * 0.92 + 0.05, 0.0, 1.0)) + spec + rimDarkAdd;
  vec3 dropLight = mix(colRefr * 0.94, colRefl, clamp(fresnel * 0.58, 0.0, 0.78));
  dropLight = mix(dropLight, iridLight * vec3(0.78, 0.84, 0.96), smoothstep(0.18, 0.82, 1.0 - NoV) * 0.34);
  dropLight = mix(dropLight, rimLightTint, pow(1.0 - NoV, 2.5) * 0.86);
  dropLight += spec * 0.58;

  return mix(dropDark, dropLight, localLight);
}

void main() {
  float aspect = uRes.x / max(uRes.y, 1.0);
  vec2 p = vec2((vUv.x - 0.5) * aspect, vUv.y);

  float localLight = uLightMode;
  float splitLineMask = 0.0;
  if (uPolaritySplit > 0.001) {
    float side = smoothstep(uPolaritySplit - 0.003, uPolaritySplit + 0.003, vUv.x);
    localLight = side;
    splitLineMask = exp(-pow((vUv.x - uPolaritySplit) * 320.0, 2.0));
  }

  float vig = length(vec2((vUv.x - 0.5) * 1.15, (vUv.y - 0.5) * 1.25));
  vec3 bgDark = vec3(0.0025, 0.0028, 0.0036) * (1.0 - smoothstep(0.0, 1.0, vig));
  vec3 haloTintDark = mix(vec3(0.045, 0.052, 0.068), vec3(0.18, 0.02, 0.025), uRefusalMix);
  float haloCenterY = mix(uSessBaseY + uSessH * 0.48, uPendBaseY - uPendH * 0.52, uPendantMix);
  float halo = exp(-pow(length((p - vec2(uMouse.x * 0.08, haloCenterY)) * 2.45), 2.0));
  bgDark += haloTintDark * halo * 0.48;

  vec3 bgLight = mix(vec3(0.985, 0.988, 0.994), vec3(0.935, 0.942, 0.955), smoothstep(0.08, 1.05, vig));
  vec3 color = mix(bgDark, bgLight, localLight);

  // 台面平滑淡出（在座滴→悬滴过渡期间自然溶解）
  float sessAlpha = smoothstep(1.0, 0.15, uPendantMix);
  float pendAlpha = smoothstep(0.0, 0.85, uPendantMix);

  float floorMask = sessAlpha * (1.0 - smoothstep(uSessBaseY - 0.0018, uSessBaseY + 0.0018, p.y));
  if (floorMask > 0.001) {
    float dyFloor = uSessBaseY - p.y;
    vec3 floorDark = mix(vec3(0.011, 0.012, 0.015), vec3(0.001, 0.001, 0.0015), clamp(dyFloor * 3.4, 0.0, 1.0));
    vec3 floorLight = mix(vec3(0.92, 0.93, 0.945), vec3(0.985, 0.988, 0.994), clamp(dyFloor * 2.8, 0.0, 1.0));
    vec3 floorCol = mix(floorDark, floorLight, localLight);

    vec2 pMirror = vec2(p.x, uSessBaseY + dyFloor);
    vec3 mN; float mDepth; float mEdge;
    if (evalDrop(pMirror, uSessBaseY, uSessH, uSessScaleX, 0, mN, mDepth, mEdge)) {
      vec3 refl = studioEnv(reflect(vec3(0.0, 0.0, -1.0), mN), uMouse, uRefusalMix, localLight);
      float fade = exp(-dyFloor * 6.2) * mix(0.36, 0.24, localLight);
      floorCol = mix(floorCol, refl * mix(0.9, 0.78, localLight), fade * smoothstep(0.0, 0.010, mEdge));
    }

    float shX = exp(-pow(p.x / max(uSessScaleX * 0.92, 0.05), 2.0));
    float shY = exp(-pow(dyFloor * 36.0, 2.0));
    floorCol -= vec3(0.14, 0.15, 0.17) * shX * shY * localLight;

    float causticX = exp(-pow((p.x - uMouse.x * 0.05) / max(uSessScaleX * 0.38, 0.045), 2.0));
    float causticY = exp(-pow((dyFloor - 0.022) * 18.0, 2.0));
    vec3 causticCol = mix(vec3(0.92, 0.96, 1.0), vec3(1.0, 0.22, 0.20), uRefusalMix);
    floorCol += causticCol * causticX * causticY * mix(0.24, 0.30, localLight);

    float lineGlow = exp(-pow(dyFloor * 260.0, 2.0));
    floorCol = mix(
      floorCol + vec3(0.45, 0.48, 0.56) * lineGlow * 0.14,
      floorCol - vec3(0.08, 0.09, 0.11) * lineGlow,
      localLight
    );
    color = mix(color, floorCol, floorMask);
  }

  // 座滴主体（过渡期间随 sessAlpha 平滑上升淡出）
  if (sessAlpha > 0.005) {
    float liftY = uSessBaseY + uPendantMix * 0.14;
    vec3 sN; float sDepth; float sDist;
    if (evalDrop(p, liftY, uSessH * mix(1.0, 0.92, uPendantMix), uSessScaleX * mix(1.0, 0.85, uPendantMix), 0, sN, sDepth, sDist)) {
      vec3 sCol = shadeDrop(sN, sDepth, uSessScaleX, localLight, uRefusalMix);
      float aaWidth = max(fwidth(sDist) * 1.35, 0.0018);
      float aa = smoothstep(0.0, aaWidth, sDist);
      color = mix(color, sCol, aa * sessAlpha);
    }
  }

  // 悬滴主体（过渡期间随 pendAlpha 从轻微高处平滑显现）
  if (pendAlpha > 0.005) {
    float pDropH = uPendH * mix(0.84, 1.0, uPendantMix);
    float pBase = uPendBaseY + (1.0 - uPendantMix) * 0.05;
    vec3 pN; float pDepth; float pDist;
    if (evalDrop(p, pBase, pDropH, uPendScaleX, 1, pN, pDepth, pDist)) {
      vec3 pCol = shadeDrop(pN, pDepth, uPendScaleX, localLight, uRefusalMix);
      float aaWidth = max(fwidth(pDist) * 1.35, 0.0018);
      float aa = smoothstep(0.0, aaWidth, pDist);
      color = mix(color, pCol, aa * pendAlpha);
    }
  }

  // 独立下坠三维液态玻璃水珠（精确旋转椭球 + Rayleigh Q 弹振荡，复用完全一致的光学折射）
  if (uFallingDrop.w > 0.005 && uFallingDrop.y > 0.002 && uFallingDrop.z > 0.002) {
    float fy = p.y - uFallingDrop.x;
    float nx = p.x / uFallingDrop.y;
    float ny = fy / uFallingDrop.z;
    float q = nx * nx + ny * ny;
    if (q < 1.0) {
      float nz = sqrt(max(1.0 - q, 0.0));
      vec3 fN = normalize(vec3(nx / uFallingDrop.y, ny / uFallingDrop.z, nz / max(uFallingDrop.y, uFallingDrop.z)));
      float fDepth = nz * uFallingDrop.y;
      float fVal = 1.0 - q;
      float fGrad = max(length(vec2(2.0 * nx / uFallingDrop.y, 2.0 * ny / uFallingDrop.z)), 1e-4);
      float fDist = fVal / fGrad;
      vec3 fCol = shadeDrop(fN, fDepth, uFallingDrop.y, localLight, uRefusalMix);
      float fAa = smoothstep(0.0, max(fwidth(fDist) * 1.4, 0.0018), fDist);
      color = mix(color, fCol, fAa * uFallingDrop.w * pendAlpha);
    }
  }

  // 水平光学激光刃
  if (uLaserMix > 0.01) {
    float ld = abs(p.y - uLaserY);
    float core = exp(-pow(ld * 460.0, 2.0));
    float bloom = exp(-pow(ld * 48.0, 2.0));
    vec3 lColLight = mix(vec3(0.0, 0.44, 0.89), vec3(1.0, 0.24, 0.22), uRefusalMix);
    vec3 lColDark = mix(vec3(0.92, 0.98, 1.0), vec3(1.0, 0.28, 0.24), uRefusalMix);
    color += mix(lColDark, lColLight * 0.85, localLight) * (core * 1.1 + bloom * 0.22) * uLaserMix * sessAlpha;
  }

  if (splitLineMask > 0.01) {
    color = mix(color, vec3(0.08, 0.72, 0.65), splitLineMask * 0.9);
  }

  vec3 toneDark = color / (color + vec3(0.82));
  toneDark = pow(clamp(toneDark, 0.0, 1.0), vec3(1.0 / 2.05));
  toneDark = smoothstep(0.0, 1.0, toneDark * 1.06 - 0.018);
  vec3 toneLight = clamp(color, 0.0, 1.0);
  fragColor = vec4(mix(toneDark, toneLight, localLight), 1.0);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string) {
  const s = gl.createShader(type);
  if (!s) return null;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    console.warn("Shader compile failed:", gl.getShaderInfoLog(s));
    gl.deleteShader(s);
    return null;
  }
  return s;
}

export function LiquidDropCanvas({
  stateRef,
}: {
  stateRef: React.MutableRefObject<LiquidDropState>;
}) {
  const glCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const hudCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const ripplesRef = useRef<Ripple[]>([]);
  const mouseRef = useRef({ x: 0, y: 0, tx: 0, ty: 0 });
  const dragRef = useRef<{ active: boolean; sx: number; sy: number }>({
    active: false,
    sx: 0,
    sy: 0,
  });

  const animRef = useRef({
    theta: 108,
    bond: 0.14,
    pendant: 0,
    refusal: 0,
    laser: 0,
    deltaY: 0,
    zoom: 1,
    lightMode: -1,
    initializedAct: false,
    dripStartSec: -1,
    lastDripTriggerId: 0,
  });

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const aspect = rect.width / Math.max(rect.height, 1);
    const nx = ((e.clientX - rect.left) / rect.width - 0.5) * aspect;
    const ny = 1.0 - (e.clientY - rect.top) / rect.height;
    const nowSec = performance.now() * 0.001;
    ripplesRef.current = [{ x: nx, y: ny, startSec: nowSec }, ...ripplesRef.current.slice(0, 3)];
    dragRef.current = { active: true, sx: e.clientX, sy: e.clientY };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    mouseRef.current.tx = (e.clientX / Math.max(window.innerWidth, 1) - 0.5) * 2;
    mouseRef.current.ty = (e.clientY / Math.max(window.innerHeight, 1) - 0.5) * 2;
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.sx;
      const dy = e.clientY - dragRef.current.sy;
      stateRef.current.dragThetaOffset = Math.max(-45, Math.min(45, dx * 0.25));
      stateRef.current.dragBondOffset = Math.max(-0.4, Math.min(1.1, dy * 0.005));
    }
  };

  const handlePointerUp = () => {
    dragRef.current.active = false;
    stateRef.current.dragThetaOffset = 0;
    stateRef.current.dragBondOffset = 0;
  };

  useEffect(() => {
    const glCanvas = glCanvasRef.current;
    const hudCanvas = hudCanvasRef.current;
    if (!glCanvas || !hudCanvas) return;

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
          if (gl.getProgramParameter(program, gl.LINK_STATUS)) {
            const buf = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, buf);
            gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
            const aPos = gl.getAttribLocation(program, "aPos");
            gl.enableVertexAttribArray(aPos);
            gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
            [
              "uRes", "uTime", "uMouse",
              "uSessBaseY", "uSessH", "uSessScaleX",
              "uPendBaseY", "uPendH", "uPendScaleX", "uFallingDrop",
              "uPendantMix", "uRefusalMix", "uLightMode", "uPolaritySplit",
              "uLaserMix", "uLaserY", "uSessR2", "uPendR2", "uRipples",
            ].forEach((n) => { locs[n] = gl.getUniformLocation(program!, n); });
          } else {
            console.warn("Program link failed:", gl.getProgramInfoLog(program));
            program = null;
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

    const sessProf = new Float32Array(N_PROF);
    const pendProf = new Float32Array(N_PROF);
    const rippleArr = new Float32Array(16);

    let rafId = 0;
    let inView = true;
    const loop = (nowMs: number) => {
      if (!inView) {
        rafId = 0;
        return;
      }
      const tSec = nowMs * 0.001;
      const st = stateRef.current;
      const a = animRef.current;

      // 首帧直接锁定主题与 ?act= 直达形态
      const targetLight = st.theme === "light" ? 1 : 0;
      if (a.lightMode < 0) {
        const domIsLight =
          typeof document !== "undefined" && !document.documentElement.classList.contains("dark");
        a.lightMode = domIsLight ? 1 : targetLight;
      }

      let targetTheta = st.thetaDeg;
      let targetBond = st.bond;
      if (st.act === 2) {
        targetTheta = 102 + Math.sin(tSec * 0.95) * 44;
      } else if (st.act === 5) {
        // Act 6 动态铺展：严格由 spreadProgress [0..1] 驱动（只自动播一次，之后交权滑块）
        const sp = Math.max(0, Math.min(1, st.spreadProgress));
        targetTheta = 128 - sp * 60;
        targetBond = 0.18 + sp * 0.16;
      }
      targetTheta += st.dragThetaOffset;
      targetBond = Math.max(0.02, targetBond + st.dragBondOffset);

      if (!a.initializedAct && st.act === 6) {
        a.pendant = st.pendantMix;
        a.initializedAct = true;
      }

      const targetLaser = st.act === 2 || st.act === 4 ? 1 : 0;
      const targetZoom = st.act === 4 ? 1.12 : st.act === 2 ? 1.04 : 1.0;
      const polaritySplit = st.act === 1 ? 0.5 + Math.sin(tSec * 0.85) * 0.28 : 0.0;

      a.theta += (targetTheta - a.theta) * 0.095;
      a.bond += (targetBond - a.bond) * 0.095;
      // 慢放电影级座滴↔悬滴过渡（阻尼 0.028，约 1.6 秒完整看清形变过程！）
      a.pendant += (st.pendantMix - a.pendant) * 0.028;
      a.refusal += (st.refusalMix - a.refusal) * 0.09;
      a.laser += (targetLaser - a.laser) * 0.12;
      a.deltaY += (st.deltaYPx - a.deltaY) * 0.14;
      a.zoom += (targetZoom - a.zoom) * 0.07;
      a.lightMode += (targetLight - a.lightMode) * 0.1;

      mouseRef.current.x += (mouseRef.current.tx - mouseRef.current.x) * 0.08;
      mouseRef.current.y += (mouseRef.current.ty - mouseRef.current.y) * 0.08;

      const w = window.innerWidth;
      const h = window.innerHeight;
      const aspect = w / Math.max(h, 1);
      const isLightDom = a.lightMode > 0.5;

      // ---- Act 7 悬滴优雅呼吸待滴态（真正的断颈下坠交由紧邻的 DropDescentJourney 随滚轮拉片演出） ----
      let pendHScale = 1.0;
      let pendBondCycle = 0.34;
      let pinchStrength = 0.0;
      let fallY = -2.0;
      let fallRx = 0.0;
      let fallRy = 0.0;
      let fallAlpha = 0.0;

      if (st.act === 6) {
        const breathe = 0.5 + 0.5 * Math.sin(tSec * 1.15);
        pendHScale = 0.96 + breathe * 0.06;
        pendBondCycle = 0.34 + breathe * 0.08;
        pinchStrength = breathe * 0.14;
      }

      // 高密度 240 点 RK4 物理轮廓
      const sessSol = solveSessileYoungLaplace(a.theta, a.bond, 240);
      const pendSol = solvePendantYoungLaplace(
        Math.min(0.62, pendBondCycle + (a.refusal > 0.5 ? 0.22 : 0.0)),
        240
      );

      const maxSessR = Math.max(...sessSol.points.map((p) => p.r), 0.1);
      const maxSessZ = Math.max(sessSol.height, 0.1);
      const maxPendR = Math.max(pendSol.equatorR, 0.1);
      const maxPendZ = Math.max(...pendSol.points.map((p) => p.z), 0.1);

      const sampleSessR2 = (u: number) => {
        if (u >= 1) return 0;
        const tz = (1 - u) * maxSessZ;
        const pts = sessSol.points;
        for (let i = 1; i < pts.length; i++) {
          if (pts[i].z >= tz) {
            const p0 = pts[i - 1], p1 = pts[i];
            const t = (tz - p0.z) / Math.max(p1.z - p0.z, 1e-9);
            const r0Sq = (p0.r / maxSessR) ** 2, r1Sq = (p1.r / maxSessR) ** 2;
            return Math.max(0, r0Sq + t * (r1Sq - r0Sq));
          }
        }
        return (sessSol.rContact / maxSessR) ** 2;
      };

      const samplePendR2 = (u: number) => {
        if (u >= 1) return 0;
        const tz = (1 - u) * maxPendZ;
        const pts = pendSol.points;
        for (let i = 1; i < pts.length; i++) {
          if (pts[i].z >= tz) {
            const p0 = pts[i - 1], p1 = pts[i];
            const t = (tz - p0.z) / Math.max(p1.z - p0.z, 1e-9);
            const r0Sq = (p0.r / maxPendR) ** 2, r1Sq = (p1.r / maxPendR) ** 2;
            return Math.max(0, r0Sq + t * (r1Sq - r0Sq));
          }
        }
        return (pts[pts.length - 1].r / maxPendR) ** 2;
      };

      for (let i = 0; i < N_PROF; i++) {
        const u = i / (N_PROF - 1);
        sessProf[i] = sampleSessR2(u);
        let pr2 = samplePendR2(u);
        // 临界缩颈阶段在颈部 u ≈ 0.24 施加高斯收束（水颈优雅拉细）
        if (pinchStrength > 0.001) {
          const neck = Math.exp(-Math.pow((u - 0.24) / 0.11, 2));
          const factor = Math.max(0.08, 1 - pinchStrength * neck);
          pr2 *= factor * factor;
        }
        pendProf[i] = pr2;
      }

      // ---- 严格安全区几何约束（杜绝低角度撑满屏幕、挤掉角度气泡或侵入标题！） ----
      const sessBaseYNorm = w < 640 ? 0.34 : 0.285;
      const desiredSessH = 0.265 * a.zoom * (h < 720 ? 0.86 : 1.0);
      const sessAspect = maxSessR / maxSessZ;
      // 水平半宽硬上限：<= min(aspect * 0.28, 0.42) 留足左右空间给切线与气泡！
      const maxAllowedHalfW = Math.min(aspect * 0.27, 0.42);
      const sessHNorm = Math.min(desiredSessH, maxAllowedHalfW / Math.max(sessAspect, 0.1));
      const sessScaleXNorm = sessHNorm * sessAspect;

      // 悬滴严格安全区：针口在 39% 高（WebGL y=0.61），随滴落周期弹性伸长与回缩！
      const pendBaseYNorm = 0.61;
      const pendBaseH = h < 740 ? 0.25 : 0.295;
      const pendHNorm = pendBaseH * pendHScale;
      const pendScaleXNorm = pendBaseH * Math.pow(pendHScale, 0.55) * (maxPendR / maxPendZ);

      rippleArr.fill(0);
      ripplesRef.current.slice(0, 4).forEach((rp, idx) => {
        rippleArr[idx * 4 + 0] = rp.x;
        rippleArr[idx * 4 + 1] = rp.y;
        rippleArr[idx * 4 + 2] = tSec - rp.startSec;
        rippleArr[idx * 4 + 3] = 1.0;
      });

      if (gl && program) {
        gl.viewport(0, 0, glCanvas.width, glCanvas.height);
        gl.useProgram(program);
        gl.uniform2f(locs.uRes, glCanvas.width, glCanvas.height);
        gl.uniform1f(locs.uTime, tSec);
        gl.uniform2f(locs.uMouse, mouseRef.current.x, mouseRef.current.y);
        gl.uniform1f(locs.uSessBaseY, sessBaseYNorm);
        gl.uniform1f(locs.uSessH, sessHNorm);
        gl.uniform1f(locs.uSessScaleX, sessScaleXNorm);
        gl.uniform1f(locs.uPendBaseY, pendBaseYNorm);
        gl.uniform1f(locs.uPendH, pendHNorm);
        gl.uniform1f(locs.uPendScaleX, pendScaleXNorm);
        gl.uniform4f(locs.uFallingDrop, fallY, fallRx, fallRy, fallAlpha);
        gl.uniform1f(locs.uPendantMix, a.pendant);
        gl.uniform1f(locs.uRefusalMix, a.refusal);
        gl.uniform1f(locs.uLightMode, a.lightMode);
        gl.uniform1f(locs.uPolaritySplit, polaritySplit);
        gl.uniform1f(locs.uLaserMix, a.laser);
        gl.uniform1f(locs.uLaserY, sessBaseYNorm + (st.act === 4 ? -a.deltaY / Math.max(h, 1) : 0));
        gl.uniform1fv(locs.uSessR2, sessProf);
        gl.uniform1fv(locs.uPendR2, pendProf);
        gl.uniform4fv(locs.uRipples, rippleArr);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      // ------------------ 零锯齿 2D 精密矢量 HUD（全安全区定位） ------------------
      const ctx = hudCanvas.getContext("2d");
      if (ctx) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);

        const cx = w * 0.5;
        const sessBaseYpx = (1 - sessBaseYNorm) * h;
        const sessHpx = sessHNorm * h;
        const rxPx = (sessSol.rContact / maxSessR) * sessScaleXNorm * h;
        const pendBaseYpx = (1 - pendBaseYNorm) * h;
        const pendAlpha = Math.max(0, Math.min(1, (a.pendant - 0.15) / 0.7));
        const sessAlpha = Math.max(0, Math.min(1, (0.75 - a.pendant) / 0.6));
        const chipBg = isLightDom ? "rgba(255,255,255,0.9)" : "rgba(9,9,11,0.88)";
        const chipText = isLightDom ? "#18181b" : "#f4f4f5";

        // Act 2 极性扫描左右标签（置于基线下方安全区）
        if (st.act === 1) {
          const sx = polaritySplit * w;
          ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.textAlign = "right";
          ctx.fillStyle = "rgba(244,244,245,0.80)";
          ctx.fillText(st.locale === "zh" ? "暗背景 · 亮液滴" : "DARK BG · BRIGHT DROP", Math.max(130, sx - 16), sessBaseYpx + 22);
          ctx.textAlign = "left";
          ctx.fillStyle = "rgba(24,24,27,0.78)";
          ctx.fillText(st.locale === "zh" ? "亮背景 · 暗液滴" : "LIGHT BG · DARK DROP", Math.min(w - 135, sx + 16), sessBaseYpx + 22);
        }

        // Act 7 钛金毛细针头：顶部柔和渐变淡入，绝对不刺穿标题区！
        if (pendAlpha > 0.02) {
          const needleH = Math.max(46, Math.min(68, h * 0.075));
          const nw = Math.max(28, (pendSol.points[pendSol.points.length - 1].r / maxPendR) * pendScaleXNorm * h * 2);
          const needleTop = pendBaseYpx - needleH;
          ctx.save();
          ctx.globalAlpha = pendAlpha;
          const ng = ctx.createLinearGradient(cx - nw / 2, 0, cx + nw / 2, 0);
          if (isLightDom) {
            ng.addColorStop(0, "#71717a");
            ng.addColorStop(0.35, "#e4e4e7");
            ng.addColorStop(0.68, "#a1a1aa");
            ng.addColorStop(1, "#52525b");
          } else {
            ng.addColorStop(0, "#18181b");
            ng.addColorStop(0.35, "#52525b");
            ng.addColorStop(0.65, "#27272a");
            ng.addColorStop(1, "#09090b");
          }
          ctx.fillStyle = ng;
          ctx.fillRect(cx - nw / 2, needleTop, nw, needleH + 2);
          // 顶部柔和羽化遮罩使其自然从暗室/白棚浮现
          const fadeTop = ctx.createLinearGradient(0, needleTop, 0, needleTop + needleH * 0.55);
          const bgHex = isLightDom ? "rgba(248,249,251," : "rgba(4,4,6,";
          fadeTop.addColorStop(0, bgHex + "1)");
          fadeTop.addColorStop(1, bgHex + "0)");
          ctx.fillStyle = fadeTop;
          ctx.fillRect(cx - nw / 2 - 2, needleTop - 2, nw + 4, needleH * 0.6);
          ctx.strokeStyle = isLightDom ? "rgba(0,0,0,0.2)" : "rgba(255,255,255,0.2)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(cx - nw / 2, pendBaseYpx + 1);
          ctx.lineTo(cx + nw / 2, pendBaseYpx + 1);
          ctx.stroke();
          ctx.restore();
        }

        // Act 3 / 4 / 5 / 6 座滴切线与角度气泡（随 sessAlpha 平滑退场）
        if (sessAlpha > 0.05 && (st.act === 2 || st.act === 3 || st.act === 4 || st.act === 5)) {
          ctx.save();
          ctx.globalAlpha = sessAlpha;
          const lx = cx - rxPx;
          const rx = cx + rxPx;
          const phi = (sessSol.thetaDeg * Math.PI) / 180;
          const shiftY = st.act === 4 ? a.deltaY : 0;
          const tanLen = Math.min(96, w * 0.12);

          ctx.strokeStyle =
            st.act === 4 ? "rgba(245, 158, 11, 0.78)" : isLightDom ? "rgba(0, 113, 227, 0.52)" : "rgba(255, 255, 255, 0.35)";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(Math.max(24, cx - Math.min(w * 0.42, 420)), sessBaseYpx + shiftY);
          ctx.lineTo(Math.min(w - 24, cx + Math.min(w * 0.42, 420)), sessBaseYpx + shiftY);
          ctx.stroke();

          ctx.strokeStyle = st.act === 4 ? "#f59e0b" : "#14b8a6";
          ctx.lineWidth = 2.3;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(lx, sessBaseYpx + shiftY);
          ctx.lineTo(lx + Math.cos(phi) * tanLen, sessBaseYpx + shiftY - Math.sin(phi) * tanLen);
          ctx.moveTo(rx, sessBaseYpx + shiftY);
          ctx.lineTo(rx - Math.cos(phi) * tanLen, sessBaseYpx + shiftY - Math.sin(phi) * tanLen);
          ctx.stroke();

          [lx, rx].forEach((px) => {
            ctx.beginPath();
            ctx.arc(px, sessBaseYpx + shiftY, 9 + Math.sin(tSec * 4) * 1.2, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(20, 184, 166, 0.48)";
            ctx.lineWidth = 1.3;
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(px, sessBaseYpx + shiftY, 3.6, 0, Math.PI * 2);
            ctx.fillStyle = "#14b8a6";
            ctx.fill();
          });

          // Act 4 虚线等效球冠（文字严格钳制在标题安全带之下！）
          if (st.act === 3 && Math.abs(sessSol.circleBiasDeg) > 0.3) {
            const capTheta = (sessSol.circleFitAngleDeg * Math.PI) / 180;
            const Rcap = (rxPx * rxPx + sessHpx * sessHpx) / (2 * sessHpx);
            const cyCap = sessBaseYpx - (sessHpx - Rcap);
            ctx.save();
            ctx.setLineDash([6, 6]);
            ctx.strokeStyle = isLightDom ? "#d97706" : "rgba(245, 158, 11, 0.88)";
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.arc(cx, cyCap, Rcap, Math.PI * 0.5 - capTheta, Math.PI * 0.5 + capTheta, true);
            ctx.stroke();
            ctx.restore();

            ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
            ctx.fillStyle = isLightDom ? "#b45309" : "#fbbf24";
            ctx.textAlign = "center";
            ctx.fillText(
              st.locale === "zh"
                ? `虚线球冠偏差 ${sessSol.circleBiasDeg.toFixed(1)}°  (Bo=${a.bond.toFixed(2)})`
                : `Cap fit bias ${sessSol.circleBiasDeg.toFixed(1)}°  (Bo=${a.bond.toFixed(2)})`,
              cx,
              Math.max(h * 0.36, sessBaseYpx - sessHpx - 20)
            );
          }

          // 角度胶囊标签（严格钳制在视口内，绝不被右边缘裁切！）
          const shiftDeltaDeg = st.act === 4 ? a.deltaY * (phi > 2.1 ? 0.19 : 0.11) : 0;
          const displayTheta = sessSol.thetaDeg + shiftDeltaDeg;
          ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
          const txt = `${displayTheta.toFixed(2)}°`;
          const tw = ctx.measureText(txt).width + 16;
          const bx = Math.min(w - tw - 20, Math.max(20, rx + 16));
          const by = Math.max(h * 0.35, Math.min(sessBaseYpx - 32, sessBaseYpx + shiftY - 38));
          ctx.fillStyle = chipBg;
          ctx.strokeStyle =
            st.act === 4 && Math.abs(shiftDeltaDeg) > 0.1 ? "rgba(245,158,11,0.7)" : "rgba(20,184,166,0.55)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(bx, by, tw, 24, 999);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle =
            st.act === 4 && Math.abs(shiftDeltaDeg) > 0.1 ? (isLightDom ? "#b45309" : "#fbbf24") : chipText;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(txt, bx + tw / 2, by + 12.5);
          ctx.restore();
        }

        // Act 6：铺展曲线微型示波器（独立放置在右侧中上安全槽，绝不压液滴与底部拨片）
        if (st.act === 5 && w >= 760) {
          const gw = 196;
          const gh = 78;
          const gx = w - gw - 36;
          const gy = Math.max(h * 0.38, sessBaseYpx - sessHpx - 20);
          ctx.fillStyle = chipBg;
          ctx.strokeStyle = isLightDom ? "rgba(0,0,0,0.12)" : "rgba(255,255,255,0.14)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(gx, gy, gw, gh, 14);
          ctx.fill();
          ctx.stroke();

          ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillStyle = isLightDom ? "#52525b" : "#a1a1aa";
          ctx.textAlign = "left";
          ctx.fillText("θ(t) · 128° → 68°", gx + 12, gy + 16);

          // 参考完整曲线虚线
          ctx.save();
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = isLightDom ? "rgba(0,0,0,0.18)" : "rgba(255,255,255,0.2)";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          for (let i = 0; i <= 32; i++) {
            const sp = i / 32;
            const ang = 128 - sp * 60;
            const x = gx + 12 + sp * (gw - 24);
            const y = gy + gh - 12 - ((ang - 60) / 76) * (gh - 34);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.restore();

          // 当前已到达进度实线 + 发光游标点
          const curSp = Math.max(0, Math.min(1, st.spreadProgress));
          ctx.strokeStyle = "#0071e3";
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          for (let i = 0; i <= 32; i++) {
            const sp = (i / 32) * curSp;
            const ang = 128 - sp * 60;
            const x = gx + 12 + sp * (gw - 24);
            const y = gy + gh - 12 - ((ang - 60) / 76) * (gh - 34);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();

          const dotAng = 128 - curSp * 60;
          const dotX = gx + 12 + curSp * (gw - 24);
          const dotY = gy + gh - 12 - ((dotAng - 60) / 76) * (gh - 34);
          ctx.beginPath();
          ctx.arc(dotX, dotY, 4.2, 0, Math.PI * 2);
          ctx.fillStyle = "#14b8a6";
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }

        // Act 7：精炼近侧 5 环门控短标尺（收紧至悬滴两侧，给左右双侧特色展栏留足 >160px 安全留白！）
        if (pendAlpha > 0.25 && st.act === 6) {
          const gates = [
            "Bo 0.02–0.60",
            "Wo ≥ 0.10",
            "P_s ≥ 0.15",
            "RMS / Runs",
            "Asym ≤ 1%",
          ];
          const isRefused = a.refusal > 0.45;
          const span = Math.min(w * 0.36, 390);
          ctx.save();
          ctx.globalAlpha = pendAlpha;
          gates.forEach((g, idx) => {
            const gy = h * (0.43 + idx * 0.068);
            const badGate = isRefused && idx === 0;
            ctx.save();
            ctx.setLineDash([3, 5]);
            ctx.strokeStyle = badGate
              ? "rgba(255, 59, 48, 0.85)"
              : isRefused
                ? isLightDom ? "rgba(0,0,0,0.14)" : "rgba(255,255,255,0.18)"
                : isLightDom ? "rgba(13, 148, 136, 0.42)" : "rgba(45, 212, 191, 0.35)";
            ctx.lineWidth = badGate ? 1.8 : 1;
            ctx.beginPath();
            ctx.moveTo(cx - span / 2, gy);
            ctx.lineTo(cx + span / 2, gy);
            ctx.stroke();
            ctx.restore();

            if (w >= 640) {
              ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
              ctx.fillStyle = badGate
                ? "#e11d48"
                : isRefused
                  ? isLightDom ? "#71717a" : "#a1a1aa"
                  : isLightDom ? "#0f766e" : "#5eead4";
              ctx.textAlign = idx % 2 === 0 ? "left" : "right";
              ctx.fillText(
                badGate ? `× ${g}` : `● ${g}`,
                idx % 2 === 0 ? cx - span / 2 : cx + span / 2,
                gy - 5
              );
            }
          });
          ctx.restore();
        }
      }

      rafId = requestAnimationFrame(loop);
    };

    const io = new IntersectionObserver(
      (entries) => {
        const visible = entries[0]?.isIntersecting ?? false;
        inView = visible;
        if (visible && !rafId) {
          rafId = requestAnimationFrame(loop);
        }
      },
      { threshold: 0.01 }
    );
    if (glCanvas.parentElement) io.observe(glCanvas.parentElement);
    rafId = requestAnimationFrame(loop);
    return () => {
      io.disconnect();
      if (rafId) cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    };
  }, [stateRef]);

  return (
    <div
      className="absolute inset-0 cursor-grab active:cursor-grabbing touch-none"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
    >
      <canvas ref={glCanvasRef} className="absolute inset-0 w-full h-full block" />
      <canvas ref={hudCanvasRef} className="absolute inset-0 w-full h-full block pointer-events-none" />
    </div>
  );
}
