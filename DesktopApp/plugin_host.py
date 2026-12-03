"""AngleDrop · 软件扩展（插件）机制。

设计目标
--------
1. **不改主程序就能加算法**：把 `*.py` 放进程序旁边的 `extensions/` 目录，
   启动时自动加载，新方法直接出现在界面下拉框里。
2. **单文件 exe 也能扩展**：扩展目录在 exe **外部**（不是打包进去的），
   所以一个 exe 就能被反复扩展，无需重新打包。
3. **坏插件不拖垮主程序**：加载/调用失败只记录错误，界面照常可用。

一个扩展文件长这样（`extensions/我的方法.py`）::

    def register(api):
        api.register_baseline('my_line', '我的基线算法', my_baseline)
        api.register_edge('my_edge', '我的边缘算法', my_edge)
        api.register_angle('my_angle', '我的接触角模型', my_angle)
        api.register_export('my_report', 'Markdown 报告', my_report)

四类扩展点
----------
* `register_baseline(key, label, func)`
      func(image_bgr, loc, params) -> dict，至少返回 {'k','b'}，
      可选 'invert'(默认 False)、'vis'、'evidence_vis'、'rmse'、'quality'、
      'n_inliers'、'n_points'、'slope_deg'。
* `register_edge(key, label, func)`
      func(image_bgr, loc, params) -> dict，至少返回
      {'left': {'x','y'}, 'right': {'x','y'}}，
      可选 'edge_map'(uint8 0/255)、'vis'。
* `register_angle(key, label, func)`
      func(r, z, side, ctx) -> dict，至少返回 {'angle_deg': float}，
      可选 'rms_px'、'curve'(callable: zs -> rs，用于画拟合曲线)。
      r/z 为「基线坐标系」下的轮廓点：z 是到基线的垂距，r 是沿基线坐标；
      side 为 'left' / 'right'（已按左右翻转，见 ctx['contact_r']）。
* `register_export(key, label, func)`
      func(record) -> (bytes, filename, mime)，
      record 含 name / trimmed(结果 dict) / stages / annotated。

加载目录（按顺序，同名后加载的覆盖先加载的）
--------------------------------------------
1. `<程序目录>/extensions`                    ← 单文件 exe 旁边 / 源码目录
2. `%LOCALAPPDATA%/AngleDrop/extensions`      ← 用户级扩展
3. 环境变量 `ANGLEDROP_EXTENSIONS` 指定的目录（多个用 `;` 分隔）
"""
from __future__ import annotations

import importlib.util
import os
import sys
import traceback
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

__all__ = ['REG', 'Registry', 'load_extensions', 'extension_dirs', 'open_extensions_dir']


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #
class Registry:
    """保存所有扩展方法，并生成给插件用的 `api` 对象。"""

    def __init__(self) -> None:
        self.baseline: Dict[str, Tuple[str, Callable]] = {}
        self.edge: Dict[str, Tuple[str, Callable]] = {}
        self.angle: Dict[str, Tuple[str, Callable]] = {}
        self.export: Dict[str, Tuple[str, Callable]] = {}
        self.loaded: List[dict] = []          # 成功加载的扩展文件
        self.errors: List[dict] = []          # 加载/调用失败记录
        self.sources: Dict[str, str] = {}     # key -> 来源文件

    # ---- 插件作者用的 API ---- #
    def register_baseline(self, key: str, label: str, func: Callable) -> None:
        core = _norm(key)
        self.baseline[core] = (str(label), func)
        self.sources[core] = _caller_file()

    def register_edge(self, key: str, label: str, func: Callable) -> None:
        core = _norm(key)
        self.edge[core] = (str(label), func)
        self.sources[core] = _caller_file()

    def register_angle(self, key: str, label: str, func: Callable) -> None:
        core = _norm(key)
        self.angle[core] = (str(label), func)
        self.sources[core] = _caller_file()

    def register_export(self, key: str, label: str, func: Callable) -> None:
        core = _norm(key)
        self.export[core] = (str(label), func)
        self.sources[core] = _caller_file()

    # ---- 给 UI 用的概览 ---- #
    def summary(self) -> dict:
        def rows(d):
            return [{'key': k, 'label': v[0], 'source': os.path.basename(self.sources.get(k, ''))}
                    for k, v in d.items()]
        return {
            'loaded': self.loaded,
            'errors': self.errors,
            'baseline': rows(self.baseline),
            'edge': rows(self.edge),
            'angle': rows(self.angle),
            'export': rows(self.export),
            'dirs': extension_dirs(),
        }


REG = Registry()


def _norm(key: str) -> str:
    return str(key).strip().lower().replace(' ', '_')


def _caller_file() -> str:
    """找出调用 register_* 的插件文件路径（用于界面显示来源）。"""
    f = sys._getframe(2).f_globals.get('__file__', '')
    return f or ''


# --------------------------------------------------------------------------- #
# 扩展目录
# --------------------------------------------------------------------------- #
def _app_dir() -> str:
    if getattr(sys, 'frozen', False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def extension_dirs(create: bool = True) -> List[str]:
    """返回所有扩展目录（按优先级从低到高）。"""
    user = os.path.join(os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'),
                        'AngleDrop', 'extensions')
    dirs = [os.path.join(_app_dir(), 'extensions'), user]
    extra = os.environ.get('ANGLEDROP_EXTENSIONS', '')
    dirs += [p for p in extra.split(os.pathsep) if p.strip()]
    out = []
    for d in dirs:
        if create:
            try:
                os.makedirs(d, exist_ok=True)
            except OSError:
                continue
        if os.path.isdir(d) and d not in out:
            out.append(d)
    return out


def open_extensions_dir() -> str:
    """用资源管理器打开第一个扩展目录，返回路径。"""
    dirs = extension_dirs()
    if not dirs:
        return ''
    try:
        if sys.platform.startswith('win'):
            os.startfile(dirs[0])          # noqa: S606 - 本地打开文件夹
        elif sys.platform == 'darwin':
            os.system(f'open "{dirs[0]}"')
        else:
            os.system(f'xdg-open "{dirs[0]}"')
    except OSError:
        pass
    return dirs[0]


# --------------------------------------------------------------------------- #
# 加载
# --------------------------------------------------------------------------- #
def _load_file(path: str) -> Optional[str]:
    name = 'angledrop_ext_' + os.path.splitext(os.path.basename(path))[0]
    name = ''.join(ch if ch.isalnum() or ch == '_' else '_' for ch in name)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError('无法解析扩展文件')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    entry = getattr(mod, 'register', None)
    if not callable(entry):
        raise AttributeError('扩展文件缺少 register(api) 函数')
    entry(REG)
    return getattr(mod, '__doc__', '') or ''


def load_extensions(verbose: bool = True) -> dict:
    """扫描并加载所有扩展，返回 summary()。调用失败不会抛出异常。"""
    for d in extension_dirs():
        try:
            files = sorted(f for f in os.listdir(d)
                           if f.endswith('.py') and not f.startswith('_'))
        except OSError:
            continue
        for f in files:
            path = os.path.join(d, f)
            try:
                doc = _load_file(path)
                REG.loaded.append({'file': f, 'dir': d, 'doc': doc.strip().splitlines()[0]
                                   if doc.strip() else ''})
                if verbose:
                    print(f'[ext] loaded {f} from {d}')
            except Exception as exc:                      # noqa: BLE001
                REG.errors.append({'file': f, 'dir': d,
                                   'error': f'{type(exc).__name__}: {exc}',
                                   'traceback': traceback.format_exc()[-1200:]})
                print(f'[ext] FAILED {f}: {exc}')
    _install_hooks()
    _publish_catalog()
    return REG.summary()


def _publish_catalog() -> None:
    """把扩展方法挂到各步骤的模式字典与流水线目录上。"""
    try:
        import baseline_lemma as bl
        import sobel_lemma as sl
        import contact_angle as ca
    except Exception:                                     # noqa: BLE001
        return
    for k, (label, _f) in REG.baseline.items():
        bl.BASELINE_MODES[k] = f'[扩展] {label}'
    for k, (label, _f) in REG.edge.items():
        sl.EDGE_MODES[k] = f'[扩展] {label}'
    for k, (label, _f) in REG.angle.items():
        ca.ANGLE_METHODS[k] = f'[扩展] {label}'
    try:
        import pipeline as P
        P.METHOD_CATALOG['baseline'] = dict(bl.BASELINE_MODES)
        P.METHOD_CATALOG['edge'] = dict(sl.EDGE_MODES)
        P.METHOD_CATALOG['angle'] = dict(ca.ANGLE_METHODS)
    except Exception:                                     # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# 适配层：把插件返回值补齐成主程序要求的形状
# --------------------------------------------------------------------------- #
_HOOKED = False


def _install_hooks() -> None:
    """用包装函数截获主程序的三个调度点（只装一次）。"""
    global _HOOKED
    if _HOOKED:
        return
    import baseline_lemma as bl
    import sobel_lemma as sl
    import contact_angle as ca

    # ---------- ② 基线 ---------- #
    _orig_baseline = bl.detect_baseline

    def detect_baseline(image, loc, *, mode='sobel_ransac', max_slope=0.2,
                        band=60, seed=0):
        if mode in REG.baseline:
            label, func = REG.baseline[mode]
            try:
                return _fill_baseline(func(image, loc, {
                    'mode': mode, 'max_slope': max_slope, 'band': band, 'seed': seed,
                }), label, loc, image)
            except Exception as exc:                      # noqa: BLE001
                _note_error(mode, exc)
                return {'ok': False, 'error': f'扩展方法 {label} 出错：{exc}'}
        return _orig_baseline(image, loc, mode=mode, max_slope=max_slope,
                              band=band, seed=seed)

    bl.detect_baseline = detect_baseline

    # ---------- ③ 接触线 ---------- #
    _orig_edge = sl.detect_contact_line

    def detect_contact_line(image, loc, *, mode='sobel', threshold='otsu',
                            contact_band=10.0):
        if mode in REG.edge:
            label, func = REG.edge[mode]
            try:
                return _fill_edge(func(image, loc, {
                    'mode': mode, 'threshold': threshold,
                    'contact_band': contact_band,
                }), label, image, loc)
            except Exception as exc:                      # noqa: BLE001
                _note_error(mode, exc)
                return {'ok': False, 'error': f'扩展方法 {label} 出错：{exc}'}
        return _orig_edge(image, loc, mode=mode, threshold=threshold,
                          contact_band=contact_band)

    sl.detect_contact_line = detect_contact_line

    # ---------- ④ 接触角 ---------- #
    _orig_fit_side = ca._fit_side

    def _fit_side(r, z, contact_r, side, method, *, base_w, height, r_apex):
        if method in REG.angle:
            label, func = REG.angle[method]
            try:
                return _fill_angle(func, r, z, contact_r, side, method,
                                   base_w=base_w, height=height, r_apex=r_apex)
            except Exception as exc:                      # noqa: BLE001
                _note_error(method, exc)
                return {'ok': False, 'method': method, 'angle_deg': None,
                        'rms_px': None, 'n_points': int(np.asarray(r).size),
                        'r0': None, 'model': None, 'z_hi': float(np.max(z)) if len(z) else 0.0}
        return _orig_fit_side(r, z, contact_r, side, method,
                              base_w=base_w, height=height, r_apex=r_apex)

    ca._fit_side = _fit_side

    _orig_sample = ca._sample_curve

    def _sample_curve(model, side, z_hi, n=80):
        if isinstance(model, dict) and model.get('kind') == 'ext':
            fn = model.get('curve')
            if fn is None:
                return None
            zs = np.linspace(0.0, max(z_hi, 1e-6), n)
            try:
                rs = np.asarray(fn(zs), dtype=float)
            except Exception:                             # noqa: BLE001
                return None
            return np.stack([rs, zs], axis=1)
        return _orig_sample(model, side, z_hi, n)

    ca._sample_curve = _sample_curve
    _HOOKED = True


def _note_error(method: str, exc: Exception) -> None:
    REG.errors.append({'file': REG.sources.get(method, method), 'dir': '(调用时)',
                       'error': f'{method}: {type(exc).__name__}: {exc}',
                       'traceback': traceback.format_exc()[-1200:]})
    print(f'[ext] call failed {method}: {exc}')


def _as_point(p):
    if isinstance(p, dict):
        return {'x': float(p['x']), 'y': float(p['y'])}
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        return {'x': float(p[0]), 'y': float(p[1])}
    raise ValueError('接触点需要 {x, y} 或 (x, y)')


def _fill_baseline(res: dict, label: str, loc: dict, image=None) -> dict:
    """补齐基线算法返回结构（pipeline 需要的字段）。"""
    if not isinstance(res, dict):
        raise TypeError('基线扩展必须返回 dict')
    k, b = float(res['k']), float(res['b'])
    invert = bool(res.get('invert', loc.get('invert', False)))
    vis = res.get('vis')
    if vis is None:
        vis = _vis_line(image, k, b, invert, label)
    if vis is None:
        vis = np.zeros((10, 10, 3), np.uint8)
    evi = res.get('evidence_vis')
    if evi is None:
        evi = vis
    out = {
        'ok': True, 'mode': label, 'mode_label': label,
        'k': k, 'b': b, 'invert': invert,
        'vis': vis, 'evidence_vis': evi,
        'profile_vis': res.get('profile_vis'),
        'rmse': res.get('rmse'), 'quality': res.get('quality'),
        'score': res.get('score', 1.0), 'reference': res.get('reference'),
        'slope_deg': res.get('slope_deg', float(np.degrees(np.arctan(k)))),
        'n_inliers': res.get('n_inliers'), 'n_points': res.get('n_points'),
    }
    return out


def _vis_line(image, k, b, invert, label) -> Optional[np.ndarray]:
    if image is None:
        return None
    vis = np.asarray(image).copy()
    h, w = vis.shape[:2]
    cv2.line(vis, (0, int(round(b))), (w - 1, int(round(k * (w - 1) + b))),
             (80, 80, 255), 3, cv2.LINE_AA)
    cv2.putText(vis, f'{label}', (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (245, 245, 245), 2, cv2.LINE_AA)
    return vis


def _fill_edge(res: dict, label: str, image, loc: dict) -> dict:
    """补齐接触线算法返回结构。"""
    if not isinstance(res, dict):
        raise TypeError('接触线扩展必须返回 dict')
    left, right = _as_point(res['left']), _as_point(res['right'])
    edge_map = res.get('edge_map')
    if edge_map is None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(gray, (5, 5), 0)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        thr = float(np.percentile(mag, 92))
        edge_map = ((mag >= thr) * 255).astype(np.uint8)
    vis = res.get('vis')
    if vis is None:
        vis = image.copy()
        cv2.circle(vis, (int(left['x']), int(left['y'])), 9, (0, 220, 255), 3, cv2.LINE_AA)
        cv2.circle(vis, (int(right['x']), int(right['y'])), 9, (0, 220, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, f'{label}', (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (245, 245, 245), 2, cv2.LINE_AA)
    span = float(res.get('span', right['x'] - left['x']))
    return {
        'ok': True, 'mode': label, 'mode_label': label,
        'left': left, 'right': right, 'span': span,
        'arc_length': float(res.get('arc_length', 0.0)),
        'edge': np.asarray(edge_map, np.uint8),
        'vis': vis,
        'baseline': {'k': float(loc['k']), 'b': float(loc['b']),
                     'invert': bool(loc.get('invert', False))},
    }


def _fill_angle(func, r, z, contact_r, side, method, *, base_w, height, r_apex) -> dict:
    """调用插件的接触角模型，并把结果转成主程序内部格式。"""
    import contact_angle as ca
    r = np.asarray(r, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    ctx = {
        'side': side, 'contact_r': float(contact_r), 'base_w': float(base_w),
        'height': float(height), 'r_apex': float(r_apex),
        # 排好序的点（z 升序），方便直接拟合
        'r_sorted': r[np.argsort(z)], 'z_sorted': np.sort(z),
    }
    res = func(r.copy(), z.copy(), side, ctx)
    if not isinstance(res, dict):
        raise TypeError('接触角扩展必须返回 dict')
    ang = res.get('angle_deg')
    if ang is None and res.get('tangent') is not None:
        tr, tz = res['tangent']
        ang = ca.angle_from_tangent(float(tr), float(tz), side)
    out = {'ok': ang is not None, 'method': method,
           'angle_deg': None if ang is None else float(ang),
           'rms_px': res.get('rms_px'), 'n_points': int(r.size),
           'r0': res.get('r0'), 'z_hi': float(z.max()) if z.size else 0.0,
           'model': {'kind': 'ext', 'curve': res.get('curve'),
                     'raw': res.get('model')}}
    return out
