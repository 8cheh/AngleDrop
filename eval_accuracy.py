"""接触角精度评测（对照开源项目的方法学）。

两类真值：
  A. 解析球冠（圆）——  θ 已知，点恰好落在圆上，只检验拟合器本身；
  B. Young–Laplace 轮廓（用 contact_angle.young_laplace_profile 生成）——
     更接近真实液滴，检验 Y-L 反演。

两种输入：
  exact  ：解析轮廓点直接喂给拟合函数（分离「拟合误差」）；
  image  ：把轮廓栅格化成掩码 → profile_points 提取 → 拟合（含「提取误差」）。
            球冠用解析符号距离做抗锯齿渲染，避免多边形填充的栅格化伪差。

输出每个方法在每个用例上的误差表与汇总（平均 / 最大 |误差|）。
运行：python eval_accuracy.py

开源对照（文献报告的精度，均为各自论文/文档的口径）：
  - ADSA-P（Young–Laplace 拟合）: 合成 Laplace 轮廓最大误差 0.23°
    https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/mnl.2013.0478
  - DropSnake: 合成测试液滴标准差约 0.2°
    https://dropletlab.com/resources/buying-guides/contact-angle-goniometers/diy-imagej-vs-dropometer
  - 多项式拟合: θ<60° 时精度 <0.4°
    https://doi.org/10.1021/la4002972
  - Conan-ML（机器学习）: 估计误差约 1°
    https://pubs.acs.org/doi/pdf/10.1021/acs.langmuir.4c01050
"""
import math
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, 'Y-L and other methods'))
sys.path.insert(0, os.path.join(_HERE, 'Pre-process'))
import contact_angle as ca  # noqa: E402


# --------------------------------------------------------------------------- #
#  真值生成
# --------------------------------------------------------------------------- #
def cap_points(theta_deg, R=200.0, cx=400.0, base_y=500.0, n=240):
    """解析球冠轮廓点（基线坐标 r,z）：按圆心角参数化，θ>90° 也正确。"""
    th = math.radians(theta_deg)
    zc = -R * math.cos(th)                    # 圆心在基线坐标中的高度
    phi0 = math.pi / 2 - th                   # 左接触点的圆心角
    phi = np.linspace(phi0, math.pi - phi0, n)  # 经过顶点的弧
    xs = cx + R * np.cos(phi)
    zs = zc + R * np.sin(phi)
    return np.stack([xs, zs], axis=1), (cx, zc, R, base_y)


def yl_points(b, lam, d_max=1.0, Hpx=300.0, r_apex=450.0, z_apex=120.0, n=400):
    """YL 轮廓点（基线坐标 r,z），真角在 D=d_max 处。"""
    prof = ca.young_laplace_profile(b, lam, d_max=d_max, n=800)
    if prof is None:
        return None
    X, D, phi = prof
    i = int(np.argmin(np.abs(D - d_max)))
    true_ang = math.degrees(float(phi[i]))
    z = Hpx * (d_max - D)
    r = r_apex + Hpx * X
    pts = np.stack([np.concatenate([r, 2 * r_apex - r]),
                    np.concatenate([z, z])], axis=1)
    return pts, true_ang, z_apex


def rasterize(pts, size=(700, 900), blur=1.0, noise=2.0, seed=0, cap_circle=None):
    """基线坐标点 → 图像（液滴暗、背景亮）+ 掩码 + loc。

    cap_circle=(cx, zc, R) 时用解析圆的符号距离做抗锯齿渲染（避免多边形
    填充把掩码放大 ~1px 的栅格化伪差）；否则用多边形距离近似。
    """
    H, W = size
    base_y = 600.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    if cap_circle is not None:
        cx, zc, R = cap_circle
        z = base_y - yy                       # z 向上
        sd = np.hypot(xx - cx, z - zc) - R     # <0 在圆内
        sd = np.where(z < 0, np.maximum(sd, -z), sd)   # 基线以下不算液滴
    else:
        poly = np.stack([pts[:, 0], base_y - pts[:, 1]], axis=1).astype(np.float32)
        sd_out = np.full((H, W), np.inf)
        # 到多边形的距离（近似：到折线各段距离的最小值），内部为负
        for i in range(len(poly) - 1):
            p0, p1 = poly[i], poly[i + 1]
            seg = p1 - p0
            L2 = (seg ** 2).sum() + 1e-12
            t = np.clip(((xx - p0[0]) * seg[0] + (yy - p0[1]) * seg[1]) / L2, 0, 1)
            d = np.hypot(xx - (p0[0] + t * seg[0]), yy - (p0[1] + t * seg[1]))
            sd_out = np.minimum(sd_out, d)
        inside = np.zeros((H, W), bool)
        cv2.fillPoly(inside.view(np.uint8), [poly.astype(np.int32)], 1)
        sd = np.where(inside, -sd_out, sd_out)
    # 抗锯齿强度图：边缘 1~2 px 过渡
    alpha = np.clip(0.5 - sd / 1.5, 0.0, 1.0)
    img = (220.0 * (1 - alpha) + 40.0 * alpha)
    img = np.repeat(img[:, :, None], 3, axis=2)
    mask = (sd < 0).astype(np.uint8) * 255
    rng = np.random.default_rng(seed)
    img = img + rng.normal(0, noise, (H, W, 3))
    img = np.clip(img, 0, 255).astype(np.uint8)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    loc = {'ok': True, 'mask': mask, 'k': 0.0, 'b': base_y, 'invert': False,
           'bbox': [int(pts[:, 0].min()), int(base_y - pts[:, 1].max()),
                    int(pts[:, 0].max()), int(base_y)],
           'area': int((mask > 0).sum()), 'score': 1.0}
    return img, loc


# --------------------------------------------------------------------------- #
#  评测
# --------------------------------------------------------------------------- #
def _fit_exact(pts, window_frac=0.25):
    """解析点直接跑各拟合器（与 detect_contact_angle 相同的近接触窗口）。"""
    r, z = pts[:, 0], pts[:, 1]
    r_apex = 0.5 * (r.min() + r.max())
    base_w = float(r.max() - r.min())
    left_r, right_r = float(r.min()), float(r.max())
    res = {}
    for m in ['circle', 'ellipse', 'poly2', 'poly3', 'spline', 'line',
              'young_laplace_cap', 'young_laplace']:
        angs = []
        for side, sel, cr in (('left', r < r_apex, left_r), ('right', r > r_apex, right_r)):
            rr, zz = r[sel], z[sel]
            d = np.hypot(rr - cr, zz)
            wsel = d < window_frac * base_w
            if wsel.sum() < 8:
                wsel = d <= np.percentile(d, 35)
            rr, zz = rr[wsel], zz[wsel]
            f = ca._fit_side(rr, zz, cr, side, m,
                             base_w=base_w, height=float(z.max()), r_apex=r_apex)
            if f['ok']:
                angs.append(f['angle_deg'])
        if angs:
            res[m] = float(np.mean(angs))
    return res


def _fit_image(img, loc, method):
    res = ca.detect_contact_angle(img, loc, None, method=method)
    return res['avg_angle'] if res.get('ok') else None


def main(noise=2.0, blur=1.0):
    cases = []
    for theta in (20, 30, 40, 45, 50, 60, 70, 75, 80, 90, 100, 105, 110, 120, 130, 135, 140, 150, 160):
        pts, _ = cap_points(theta)
        cases.append((f'cap θ={theta}', pts, float(theta), 'cap'))
    for b, lam in [(1.5, 0.3), (1.8, 0.15), (1.2, 0.0), (2.2, 0.5)]:
        g = yl_points(b, lam)
        if g is not None:
            pts, ang, _ = g
            cases.append((f'YL b={b} λ={lam}', pts, ang, 'yl'))

    methods = ['circle', 'ellipse', 'poly2', 'poly3', 'spline', 'line',
               'young_laplace_cap', 'young_laplace']

    # ---- A: 解析点（仅拟合器） ----
    print('=' * 78)
    print('A. 解析真值点 → 拟合器（分离拟合误差）')
    print('=' * 78)
    hdr = 'case'.ljust(18) + ''.join(m[:9].rjust(10) for m in methods)
    print(hdr)
    errs = {m: [] for m in methods}
    for name, pts, true_ang, kind in cases:
        row = _fit_exact(pts)
        line = name.ljust(18)
        for m in methods:
            v = row.get(m)
            if v is None:
                line += '     --  '
            else:
                e = v - true_ang
                errs[m].append(abs(e))
                line += f'{e:+9.2f} '
        print(line)
    print('-' * 78)
    print('mean |err|'.ljust(18) + ''.join(
        f'{np.mean(errs[m]):9.2f} ' if errs[m] else '     --   ' for m in methods))
    print('max  |err|'.ljust(18) + ''.join(
        f'{np.max(errs[m]):9.2f} ' if errs[m] else '     --   ' for m in methods))

    # ---- B: 图像 → 完整提取 + 拟合 ----
    print()
    print('=' * 78)
    print('B. 栅格化图像 → 提取 → 拟合（含提取误差）')
    print('=' * 78)
    methods_b = ['circle', 'ellipse', 'poly2', 'poly3', 'young_laplace']
    print('case'.ljust(18) + ''.join(m[:9].rjust(10) for m in methods_b))
    errs_b = {m: [] for m in methods_b}
    for name, pts, true_ang, kind in cases:
        circle = None
        if kind == 'cap':
            _, (cx, zc, R, _by) = cap_points(true_ang)
            circle = (cx, zc, R)
        img, loc = rasterize(pts, cap_circle=circle, noise=noise, blur=blur)
        line = name.ljust(18)
        for m in methods_b:
            v = _fit_image(img, loc, m)
            if v is None:
                line += '     --  '
            else:
                e = v - true_ang
                errs_b[m].append(abs(e))
                line += f'{e:+9.2f} '
        print(line)
    print('-' * 78)
    print('mean |err|'.ljust(18) + ''.join(
        f'{np.mean(errs_b[m]):9.2f} ' if errs_b[m] else '     --   ' for m in methods_b))
    print('max  |err|'.ljust(18) + ''.join(
        f'{np.max(errs_b[m]):9.2f} ' if errs_b[m] else '     --   ' for m in methods_b))


if __name__ == '__main__':
    # 可选：--noise N --blur M（默认为 2.0 / 1.0，与历史结果一致）
    args = sys.argv[1:]
    noise = float(args[args.index('--noise') + 1]) if '--noise' in args else 2.0
    blur = float(args[args.index('--blur') + 1]) if '--blur' in args else 1.0
    main(noise=noise, blur=blur)
