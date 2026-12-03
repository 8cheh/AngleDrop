"""示例扩展：演示 AngleDrop 的四类扩展点（可直接删掉，不影响主程序）。

包含四个可直接使用的新方法：

  ② 基线   theil_sen        —— Theil–Sen 稳健回归（中位数斜率，抗离群点）
  ③ 接触线  diag_gradient    —— 45°/135° 对角梯度接触线
  ④ 拟合   poly4            —— 四次多项式切线
  导出     markdown_report  —— 生成 Markdown 测量报告

把这个文件（或你自己写的 .py）放进程序旁边的 `extensions/` 目录，
重启程序即可在界面的下拉框里看到新方法。
"""
from __future__ import annotations

import math
import os
import time

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# 工具：基线坐标系（z>0 表示液滴一侧）——与主程序完全一致
# --------------------------------------------------------------------------- #
def _zmap(k, b, w, h, invert):
    xx = np.arange(w, dtype=np.float64)[None, :]
    yy = np.arange(h, dtype=np.float64)[:, None]
    dx = w - 1.0
    dy = k * (w - 1.0)
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    px, py = uy, -ux
    if invert:
        px, py = -px, -py
    return (px * xx + py * (yy - b)).astype(np.float32)


def _theil_sen(x, y):
    """Theil–Sen 斜率估计 + 截距中位数。返回 (k, b)。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    if n < 2:
        return None
    if n > 160:                      # 采样上限，保证 O(n²) 可接受
        idx = np.linspace(0, n - 1, 160).astype(int)
        x, y = x[idx], y[idx]
        n = x.size
    slopes = []
    for i in range(n - 1):
        dx = x[i + 1:] - x[i]
        good = np.abs(dx) > 1e-9
        if good.any():
            slopes.append((y[i + 1:][good] - y[i]) / dx[good])
    if not slopes:
        return None
    k = float(np.median(np.concatenate(slopes)))
    b = float(np.median(y - k * x))
    return k, b


def _fit_robust_line(x, y, tol=2.5, rounds=3):
    """Theil–Sen + 残差截断迭代。返回 (k, b, rmse, n_in, n_all)。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    keep = np.ones(x.size, bool)
    k = b = None
    for _ in range(rounds):
        fit = _theil_sen(x[keep], y[keep])
        if fit is None:
            return None
        k, b = fit
        resid = np.abs(y - (k * x + b))
        new = resid < max(tol, float(np.percentile(resid[keep], 80)) * 1.5)
        if new.sum() < 10 or np.array_equal(new, keep):
            keep = new if new.sum() >= 10 else keep
            break
        keep = new
    fit = _theil_sen(x[keep], y[keep]) or (k, b)
    k, b = fit
    resid = np.abs(y[keep] - (k * x[keep] + b))
    return k, b, float(np.sqrt(np.mean(resid ** 2))), int(keep.sum()), int(x.size)


# --------------------------------------------------------------------------- #
# ② 基线：Theil–Sen 稳健回归
# --------------------------------------------------------------------------- #
def theil_sen_baseline(image, loc, params):
    """逐列取竖直梯度峰值 → Theil–Sen 中位数斜率稳健拟合。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    k0, b0 = float(loc['k']), float(loc['b'])
    invert = bool(loc.get('invert', False))
    band = int(params.get('band', 60))
    max_slope = float(params.get('max_slope', 0.2))

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    sob = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=5)
    sob = sob * (1.0 if not invert else -1.0)     # 统一成「液滴侧为正」

    step = max(1, w // 420)
    xs = np.arange(0, w, step)
    pred = k0 * xs + b0
    tops = np.clip(pred - band, 0, h - 1).astype(int)
    bots = np.clip(pred + band, 1, h).astype(int)

    px, py = [], []
    for x, t, bo in zip(xs, tops, bots):
        seg = sob[t:bo, x]
        if seg.size < 3:
            continue
        j = int(np.argmax(seg))
        if seg[j] > 6.0:
            px.append(float(x))
            py.append(float(t + j))
    if len(px) < 12:
        return {'k': k0, 'b': b0, 'invert': invert, 'rmse': None,
                'n_inliers': 0, 'n_points': len(px)}

    fit = _fit_robust_line(np.array(px), np.array(py))
    if fit is None:
        return {'k': k0, 'b': b0, 'invert': invert}
    k, b, rmse, n_in, n_all = fit
    if abs(k) > max_slope:                        # 超出台面允许倾角 → 保守回退
        k, b = k0, b0

    # 证据图：候选点 + 拟合线
    vis = image.copy()
    for x, y in zip(px, py):
        cv2.circle(vis, (int(x), int(y)), 2, (60, 230, 120), -1, cv2.LINE_AA)
    cv2.line(vis, (0, int(round(b))), (w - 1, int(round(k * (w - 1) + b))),
             (80, 80, 255), 2, cv2.LINE_AA)
    return {'k': float(k), 'b': float(b), 'invert': invert,
            'rmse': rmse, 'n_inliers': n_in, 'n_points': n_all,
            'slope_deg': math.degrees(math.atan(k)),
            'evidence_vis': vis}


# --------------------------------------------------------------------------- #
# ③ 接触线：对角梯度
# --------------------------------------------------------------------------- #
def diag_gradient_edge(image, loc, params):
    """45°/135° 对角梯度幅值最大者作为边缘响应，再在基线附近取左右接触点。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    r2 = math.sqrt(2.0)
    d45 = (gx + gy) / r2
    d135 = (gx - gy) / r2
    mag = np.maximum(np.abs(d45), np.abs(d135))

    mode = str(params.get('threshold', 'otsu'))
    if mode == 'otsu':
        u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        thr, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        level = thr / 255.0 * float(mag.max())
    elif mode == 'p88':
        level = float(np.percentile(mag, 88))
    else:
        level = float(np.percentile(mag, 95))
    edge = (mag >= level).astype(np.uint8) * 255

    k, b = float(loc['k']), float(loc['b'])
    invert = bool(loc.get('invert', False))
    h, w = gray.shape
    mask = loc.get('mask')
    if mask is None or mask.shape[:2] != (h, w):
        mask = np.ones((h, w), np.uint8) * 255
    zm = _zmap(k, b, w, h, invert)
    band = float(params.get('contact_band', 10.0))

    # 掩码轮廓 ±5px 的带
    inner = cv2.erode(mask, np.ones((7, 7), np.uint8))
    outer = cv2.dilate(mask, np.ones((11, 11), np.uint8))
    ribbon = (outer > 0) & (inner == 0)
    near = (zm >= -6.0) & (zm <= 3.0 + band)
    zone = (edge > 0) & ribbon & near
    ys, xs = np.where(zone)
    if xs.size == 0:                              # 放宽：不要求落在轮廓带内
        ys, xs = np.where((edge > 0) & near)
    if xs.size == 0:
        ys, xs = np.where(edge > 0)
    if xs.size == 0:
        return {'left': {'x': 0.0, 'y': float(b)}, 'right': {'x': float(w - 1), 'y': float(b)}}

    li, ri = int(np.argmin(xs)), int(np.argmax(xs))
    left = {'x': float(xs[li]), 'y': float(ys[li])}
    right = {'x': float(xs[ri]), 'y': float(ys[ri])}
    return {'left': left, 'right': right, 'edge_map': edge,
            'span': float(right['x'] - left['x'])}


# --------------------------------------------------------------------------- #
# ④ 接触角：四次多项式切线
# --------------------------------------------------------------------------- #
def poly4_angle(r, z, side, ctx):
    """r = f(z) 的四次多项式拟合，取 z=0 处切线求接触角。"""
    import contact_angle as ca

    r = np.asarray(r, float)
    z = np.asarray(z, float)
    if r.size < 6:
        return {'angle_deg': None}
    # 把接触点 (r=contact_r, z=0) 也纳入，锚定外推位置
    rc = float(ctx['contact_r'])
    zz = np.concatenate([z, [0.0]])
    rr = np.concatenate([r, [rc]])
    co = np.polyfit(zz, rr, 4)
    if not np.all(np.isfinite(co)):
        return {'angle_deg': None}
    rms = float(np.sqrt(np.mean((np.polyval(co, z) - r) ** 2)))
    d = np.polyder(co)
    slope = float(np.polyval(d, 0.0))
    ang = ca.angle_from_tangent(slope, 1.0, side)
    return {'angle_deg': ang, 'rms_px': rms, 'r0': float(np.polyval(co, 0.0)),
            'curve': (lambda zs: np.polyval(co, zs)),
            'model': {'coeffs': [float(c) for c in co]}}


# --------------------------------------------------------------------------- #
# 导出：Markdown 报告
# --------------------------------------------------------------------------- #
def markdown_report(rec):
    """把一次测量结果整理成 Markdown 报告。"""
    d = rec.get('trimmed', {})
    s = d.get('steps', {})
    pre, base, con, ang = (s.get('preprocess', {}), s.get('baseline', {}),
                           s.get('contact', {}), s.get('angle', {}))
    name = rec.get('name', 'image')
    f = lambda v, n=2: '—' if v is None else f'{float(v):.{n}f}'
    lines = [
        f'# 接触角测量报告 · {name}',
        '',
        f'- 生成时间：{time.strftime("%Y-%m-%d %H:%M:%S")}',
        f'- 程序：AngleDrop（Step to step 流水线）',
        f'- 结果：**{"成功" if d.get("ok") else "失败"}**',
        '',
        '## 结论',
        '',
        '| 项目 | 数值 |',
        '| --- | --- |',
        f'| 左接触角 | {f(ang.get("left"))} ° |',
        f'| 右接触角 | {f(ang.get("right"))} ° |',
        f'| **平均接触角** | **{f(ang.get("avg_angle"))} °** |',
        f'| 不对称度 | {f(ang.get("asymmetry"))} ° |',
        f'| 置信度 | {f((ang.get("confidence") or 0) * 100, 1)} % |',
        f'| 拟合模型 | {ang.get("method_label") or "—"} |',
        '',
        '## 中间步骤',
        '',
        '| 步骤 | 方法 | 关键量 |',
        '| --- | --- | --- |',
        f'| ① 预处理 | {"FSRCNN" if pre.get("sr_active") else ("IBP 超分" if (d.get("config") or {}).get("use_sr") else "未超分")} | bbox {pre.get("bbox")}，面积 {pre.get("area")} px² |',
        f'| ② 基线 | {base.get("mode_label") or "—"} | y = {f(base.get("k"), 5)} x + {f(base.get("b"))}，RMSE {f(base.get("rmse"))} px |',
        f'| ③ 接触线 | {con.get("mode_label") or "—"} / {con.get("threshold_label") or ""} | L({f((con.get("left") or {}).get("x"), 1)}, {f((con.get("left") or {}).get("y"), 1)}) R({f((con.get("right") or {}).get("x"), 1)}, {f((con.get("right") or {}).get("y"), 1)}) |',
        f'| ④ 拟合 | {ang.get("method_label") or "—"} | 左RMS {f(ang.get("left_rms"))} px，右RMS {f(ang.get("right_rms"))} px |',
        '',
    ]
    cmp_rows = ang.get('comparison') or []
    if cmp_rows:
        lines += ['## 各模型对比', '',
                  '| 模型 | 左 (°) | 右 (°) | 平均 (°) | RMS (px) |',
                  '| --- | --- | --- | --- | --- |']
        for row in cmp_rows:
            lines.append('| {} | {} | {} | {} | {} |'.format(
                row.get('label') or row.get('method'), f(row.get('left')),
                f(row.get('right')), f(row.get('avg')), f(row.get('rms_px'))))
        lines.append('')
    if d.get('error'):
        lines += ['## 错误信息', '', f'```\n{d["error"]}\n```', '']
    text = '\n'.join(lines)
    base_name = os.path.splitext(name)[0] or 'report'
    return text.encode('utf-8'), f'{base_name}_report.md', 'text/markdown'


# --------------------------------------------------------------------------- #
# 注册
# --------------------------------------------------------------------------- #
def register(api):
    api.register_baseline('theil_sen', 'Theil–Sen 稳健回归（扩展）', theil_sen_baseline)
    api.register_edge('diag_gradient', '对角梯度 45°/135°（扩展）', diag_gradient_edge)
    api.register_angle('poly4', '四次多项式切线（扩展）', poly4_angle)
    api.register_export('markdown', 'Markdown 测量报告（扩展）', markdown_report)
