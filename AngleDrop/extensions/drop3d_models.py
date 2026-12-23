"""Drop-3D 内置扩展：几何圆 / 真几何距离椭圆接触角 + QC JSON 导出。

把本文件放在 `<程序目录>/extensions/` 下，重启 AngleDrop 即可在「拟合」与
「导出」下拉框里看到三个新条目：

  * `drop3d_circle`   — drop3d 几何圆拟合 + 接触点外推（无 abs 折叠）
  * `drop3d_ellipse`  — drop3d 真几何距离多起点 Gauss-Newton 椭圆拟合
  * `drop3d_qc_json`  — 导出 drop3d QC 摘要 JSON

坐标约定（关键）：Classic 的 `contact_angle.py` 传进来的 `r` 是**以 (0, b) 为
原点的幅值**，左右两支都是正的；而 `drop3d.contact_angle.measure_side` 要求
左支 `r <= 0`、右支 `r >= 0`，否则会返回补角。这里用 `ctx['r_apex']` 做平移
`r_centered = r - r_apex`，算完再平移回去。
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- #
# 让 `import drop3d` 无论在源码目录还是在冻结的 exe 里都能找到仓库根
# --------------------------------------------------------------------------- #
def _ensure_drop3d():
    try:
        import drop3d  # type: ignore[import-not-found]  # noqa: F401
        return drop3d
    except ImportError:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        here,
        os.path.dirname(here),                       # DesktopApp/
        os.path.dirname(os.path.dirname(here)),      # 仓库根（含 drop3d/）
        os.getcwd(),
    ]
    for base in list(candidates):
        candidates.append(os.path.join(base, '..'))
    for base in candidates:
        if base and os.path.isdir(os.path.join(base, 'drop3d')) and base not in sys.path:
            sys.path.insert(0, base)
    return __import__('drop3d')


def _drop3d():
    return _ensure_drop3d()


def _f(value: Any, default: float = 0.0) -> float:
    """Coerce a possibly-missing numeric field, falling back to ``default``."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _opt(value: Any) -> float | None:
    """Coerce a possibly-missing numeric field, keeping ``None`` as ``None``."""
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# 拟合：几何圆
# --------------------------------------------------------------------------- #
def drop3d_circle(r, z, side, ctx):
    """drop3d 几何圆拟合，返回 R 与接触点外推角（保留 0-180°）。"""
    import drop3d  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]

    r = np.asarray(r, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    r_apex = _f(ctx.get('r_apex', 0.0))
    r_centered = r - r_apex

    fit = drop3d.measure_side(
        np.column_stack([r_centered, z]), side, method='circle')

    if not fit.ok:
        return {
            'angle_deg': None,
            'rms_px': getattr(fit, 'rms_px', None),
            'model': {
                'rejected': True,
                'error_code': getattr(fit, 'error_code', None),
                'warnings': list(getattr(fit, 'warnings', ()) or ()),
            },
        }

    contact_rz = fit.contact_rz or (0.0, 0.0)
    center_rz = fit.circle_center_rz or (0.0, 0.0)
    r0 = _f(contact_rz[0]) + r_apex
    rc = _f(center_rz[0]) + r_apex
    zc = _f(center_rz[1])
    R = _f(fit.circle_radius_px)
    sign = -1.0 if r0 < rc else 1.0

    def curve(zs):
        zs = np.asarray(zs, dtype=float)
        rad = R * R - (zs - zc) ** 2
        out = np.full(zs.shape, np.nan, dtype=float)
        good = rad >= 0.0
        out[good] = rc + sign * np.sqrt(rad[good])
        return out

    return {
        'angle_deg': _opt(fit.angle_deg),
        'rms_px': _opt(fit.rms_px),
        'r0': r0,
        'curve': curve,
        'model': {
            'rc': rc, 'zc': zc, 'R': R,
            'warnings': list(getattr(fit, 'warnings', ()) or ()),
        },
    }


# --------------------------------------------------------------------------- #
# 拟合：真几何距离椭圆
# --------------------------------------------------------------------------- #
def drop3d_ellipse(r, z, side, ctx):
    """drop3d 真几何距离多起点 Gauss-Newton 椭圆拟合 + z=0 解析求交。"""
    import drop3d  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]

    r = np.asarray(r, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    good = np.isfinite(r) & np.isfinite(z)
    if int(good.sum()) < 6:
        return {
            'angle_deg': None,
            'model': {'rejected': True, 'error_code': 'TOO_FEW_POINTS'},
        }

    ef = drop3d.fit_ellipse(r, z)
    if (not getattr(ef, 'ok', False)) or (getattr(ef, 'aspect_spread', 0.0) or 0.0) > 1.0:
        return {
            'angle_deg': None,
            'rms_px': getattr(ef, 'rms', None),
            'model': {
                'rejected': True,
                'error_code': getattr(ef, 'error', None) or 'AMBIGUOUS_ELLIPSE',
            },
        }

    cx, cy = _f(ef.cx), _f(ef.cy)
    a, b = _f(ef.a), _f(ef.b)
    if a <= 0.0 or b <= 0.0:
        return {
            'angle_deg': None,
            'rms_px': _opt(ef.rms),
            'model': {'rejected': True, 'error_code': 'DEGENERATE_ELLIPSE'},
        }
    th = math.radians(_f(ef.theta_deg))
    c, s = math.cos(th), math.sin(th)
    ia2, ib2 = 1.0 / (a * a), 1.0 / (b * b)

    def _roots(zq):
        """Ellipse ∩ z=zq 的两条根（相对 cx 与绝对 r），无交时为 None。"""
        dy = zq - cy
        A = c * c * ia2 + s * s * ib2
        B = 2.0 * dy * c * s * (ia2 - ib2)
        C = dy * dy * (s * s * ia2 + c * c * ib2) - 1.0
        if A <= 0.0:
            return None
        disc = B * B - 4.0 * A * C
        if disc < 0.0:
            return None
        sq = math.sqrt(disc)
        d1 = (-B - sq) / (2.0 * A)
        d2 = (-B + sq) / (2.0 * A)
        return d1, d2

    roots0 = _roots(0.0)
    contact_r = _f(ctx.get('contact_r', 0.0))
    if roots0 is None:
        r1, r2 = cx, cx
        r0 = contact_r
    else:
        d1, d2 = roots0
        r1, r2 = cx + d1, cx + d2
        r0 = r1 if abs(r1 - contact_r) <= abs(r2 - contact_r) else r2

    # 接触点 (r0, 0) 处的解析梯度
    dr0 = r0 - cx
    dy0 = -cy
    ux = dr0 * c + dy0 * s
    uy = -dr0 * s + dy0 * c
    dF_dr = 2.0 * (ux * c * ia2 - uy * s * ib2)
    dF_dz = 2.0 * (ux * s * ia2 + uy * c * ib2)
    tr, tz = -dF_dz, dF_dr
    ang = drop3d.angle_from_tangent(tr, tz, side)

    def curve(zs):
        zs = np.asarray(zs, dtype=float)
        flat = zs.ravel()
        out = np.full(flat.shape, np.nan, dtype=float)
        prev = float(r0)
        for i, zq in enumerate(flat):
            rr = _roots(float(zq))
            if rr is None:
                continue
            d1, d2 = rr
            c1, c2 = cx + d1, cx + d2
            pick = c1 if abs(c1 - prev) <= abs(c2 - prev) else c2
            out[i] = pick
            prev = float(pick)
        return out.reshape(zs.shape)

    return {
        'angle_deg': None if ang is None else float(ang),
        'rms_px': _opt(ef.rms),
        'r0': float(r0),
        'curve': curve,
        'model': {
            'cx': cx, 'cy': cy, 'a': a, 'b': b,
            'theta_deg': _f(ef.theta_deg),
            'aspect_spread': ef.aspect_spread,
        },
    }


# --------------------------------------------------------------------------- #
# 导出：QC JSON
# --------------------------------------------------------------------------- #
def drop3d_qc_json(rec):
    """把一次测量的 drop3d QC 摘要导出为 JSON。"""
    dd = _drop3d()
    trimmed = rec.get('trimmed', {}) or {}
    steps = trimmed.get('steps', {}) or {}
    ang = steps.get('angle', {}) or {}
    name = rec.get('name', 'image') or 'image'

    def _num(v):
        try:
            return None if v is None else float(v)
        except (TypeError, ValueError):
            return None

    payload = {
        'drop3d_version': getattr(dd, '__version__', None),
        'name': name,
        'trimmed': {
            'ok': trimmed.get('ok'),
            'error': trimmed.get('error'),
        },
        'qc_summary': {
            'ok': trimmed.get('ok'),
            'angle': {
                'left': _num(ang.get('left')),
                'right': _num(ang.get('right')),
                'avg_angle': _num(ang.get('avg_angle')),
                'left_rms': _num(ang.get('left_rms')),
                'right_rms': _num(ang.get('right_rms')),
                'method_label': ang.get('method_label'),
            },
            'asymmetry': _num(ang.get('asymmetry')),
            'confidence': _num(ang.get('confidence')),
            'error': trimmed.get('error'),
        },
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    base_name = os.path.splitext(name)[0] or 'drop3d'
    return text.encode('utf-8'), f'{base_name}_drop3d_qc.json', 'application/json'


# --------------------------------------------------------------------------- #
# 注册
# --------------------------------------------------------------------------- #
def register(api):
    api.register_angle('drop3d_circle', 'Drop-3D 几何圆+QC', drop3d_circle)
    api.register_angle('drop3d_ellipse', 'Drop-3D 真几何距离椭圆', drop3d_ellipse)
    api.register_export('drop3d_qc_json', 'Drop-3D QC JSON', drop3d_qc_json)
