"""真实数据对照评测：商业接触角仪视频 + 逐帧真值（20261116/*.avi + *.xls）。

用法：python eval_real.py [--all]
  默认只取每个视频的第 0/60/120 帧（快速）；
  --all 在视频内均匀采样 10 帧。

输出：每种方法相对商业软件的误差统计（中位数/平均值/分位数）。
商业软件的角度是该商用仪器的拟合结果，不是绝对真值：用于横向对比，
不能当作 0.5° 精度的判据。
"""
import collections
import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, 'Y-L and other methods'))
sys.path.insert(0, os.path.join(_HERE, 'Pre-process'))
import contact_angle as ca  # noqa: E402

DATA = os.path.join(os.path.dirname(_HERE), '20261116')
METHODS = ('circle', 'young_laplace', 'auto')


def pair_videos_xls(data_dir=DATA):
    """按修改时间配对视频与 xls（文件名不对应）。"""
    xls = sorted(glob.glob(os.path.join(data_dir, '*.xls')))
    pairs, used = [], set()
    for vid in sorted(glob.glob(os.path.join(data_dir, '*.avi'))):
        t = os.path.getmtime(vid)
        cands = [(abs(os.path.getmtime(x) - t), x) for x in xls if x not in used]
        if not cands:
            continue
        dt, x = min(cands)
        if dt < 600:
            used.add(x)
            pairs.append((vid, x))
    return pairs


def pairing_is_consistent(vid, xls, tol=0.08):
    """配对一致性：球冠近似下 H/W 只由角度决定，与焦距/体积无关。

    H/W_pred = tan(θ/2)/2。实测包围盒的 H/W 与预测相差 > tol 时，
    说明视频与 xls 很可能不是同一次记录，该配对不可信。
    """
    import math
    import cv2
    import preprocess as pp
    try:
        df = pd.read_excel(xls)
        gt = df['CA mean [°]'].to_numpy(dtype=float)
        t = df['Time [s]'].to_numpy(dtype=float)
        good = np.isfinite(gt) & np.isfinite(t)
        if not good.any():
            return False
        th = float(np.median(gt[good]))
        cap = cv2.VideoCapture(vid)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(60, n - 1))
        ok, fr = cap.read()
        cap.release()
        if not ok:
            return False
        loc = pp.locate_drop(fr)
        if not loc.get('ok'):
            return False
        ys, xs = np.where(loc['mask'] > 0)
        meas = (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)
        pred = math.tan(math.radians(th) / 2) / 2
        return abs(meas - pred) <= tol
    except Exception:
        return False


def frame_indices(n, all_frames=False, t_max=None, fps=10.0):
    """在视频帧号里采样；t_max（秒）限制在 xls 真值有效的时间窗内。"""
    if t_max is not None:
        n = min(n, int(t_max * fps) + 1)
    if all_frames:
        return [int(v) for v in np.linspace(0, n - 1, min(10, n))]
    return [i for i in (0, 30, 60, 90) if i < n]


def main(all_frames=False, stable=False):
    pairs = pair_videos_xls()
    rows = []
    for vid, xls in pairs:
        # 文件名不对应，配对只按修改时间推断；用几何一致性过滤掉可疑配对，
        # 否则「误差」里混着配对错误，无法用来评估算法。
        if not pairing_is_consistent(vid, xls):
            print(f'{os.path.basename(vid):16s} 配对不一致，跳过')
            continue
        try:
            df = pd.read_excel(xls)
            gt_all = df['CA mean [°]'].to_numpy(dtype=float)
            t_gt_all = df['Time [s]'].to_numpy(dtype=float)
            good = np.isfinite(gt_all) & np.isfinite(t_gt_all)
            gt, t_gt = gt_all[good], t_gt_all[good]
            if gt.size == 0:
                print(os.path.basename(vid), 'no valid truth rows')
                continue
        except Exception as e:
            print(os.path.basename(vid), 'xls error', e)
            continue
        cap = cv2.VideoCapture(vid)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        # 台面线不随时间变化，而帧间估计最多波动 ±60px：先在最前一帧上
        # 估计一次（std <0.2px），所有帧复用。
        sub_line = None
        if stable:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok0, fr0 = cap.read()
            if ok0:
                import preprocess as pp
                sub_line = pp._substrate_from_bright_end(cv2.cvtColor(fr0, cv2.COLOR_BGR2GRAY))
        # xls 只覆盖视频的一部分时间（如 401 行 × 0.025 s = 前 10 秒），
        # 帧号必须限制在该时间窗内，否则帧与真值行对不上。
        for idx in frame_indices(n, all_frames, t_max=float(t_gt[-1]), fps=fps):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if not ok:
                continue
            gi = int(np.argmin(np.abs(t_gt - idx / fps)))
            loc = None
            if stable and sub_line is not None:
                import preprocess as pp
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                mask, score = pp._segment(g, sub_line[0], sub_line[1], False)
                if mask is not None:
                    ys, xs = np.where(mask > 0)
                    loc = {'ok': True, 'mask': mask, 'k': sub_line[0], 'b': sub_line[1],
                           'invert': False,
                           'bbox': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                           'area': int(mask.sum() // 255), 'score': float(score)}
            for m in METHODS:
                res = ca.detect_contact_angle(fr, loc, None, method=m)
                v = res['avg_angle'] if res.get('ok') else None
                rows.append((os.path.basename(vid), idx, m, float(gt[gi]), v))
        cap.release()

    for label, skip0 in (('全部帧', False), ('排除第 0 帧', True)):
        print(f'== {label} ==')
        by = collections.defaultdict(list)
        by_vid = collections.defaultdict(list)
        for _name, idx, m, g, v in rows:
            if v is not None and not (skip0 and idx == 0):
                by[m].append(abs(v - g))
                if m == 'young_laplace':
                    by_vid[_name].append(abs(v - g))
        for m in METHODS:
            es = np.array(by.get(m, []))
            if es.size == 0:
                continue
            print(f'  {m:16s} n={es.size:3d}  中位 {np.median(es):6.2f}°  '
                  f'平均 {np.mean(es):6.2f}°  p90 {np.percentile(es, 90):6.2f}°  '
                  f'最大 {np.max(es):6.2f}°')
        if label == '排除第 0 帧':
            print('  -- 按视频（young_laplace 中位误差，降序）--')
            for name, es in sorted(by_vid.items(), key=lambda kv: -np.median(kv[1])):
                print(f'     {name:14s} 中位 {np.median(es):6.2f}°  最大 {np.max(es):6.2f}°')
    return rows


if __name__ == '__main__':
    main('--all' in sys.argv, '--stable' in sys.argv)
