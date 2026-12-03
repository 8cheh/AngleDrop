"""对比不同超分回退策略对下游精度的影响（不参与打包）。"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'UI and output'))
for n in ('Pre-process', 'Sobel-lemma', 'baseline-lemma', 'Y-L and other methods'):
    sys.path.insert(0, os.path.join(HERE, '..', '..', n))

import cv2
import numpy as np
import preprocess as pp
import pipeline as P

bgr = cv2.imread(os.path.join(HERE, 'sample_drop.png'))


def v_cubic(b, s):
    return cv2.resize(b, (b.shape[1] * s, b.shape[0] * s), interpolation=cv2.INTER_CUBIC)


def v_lanczos(b, s):
    return cv2.resize(b, (b.shape[1] * s, b.shape[0] * s), interpolation=cv2.INTER_LANCZOS4)


def v_detail(b, s):
    return pp._classic_upscale(b, s)


def v_detail_nounsharp(b, s):
    up = cv2.resize(b, (b.shape[1] * s, b.shape[0] * s), interpolation=cv2.INTER_CUBIC)
    return cv2.detailEnhance(up, sigma_s=8, sigma_r=0.08)


def v_unsharp_only(b, s):
    up = cv2.resize(b, (b.shape[1] * s, b.shape[0] * s), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), 3)
    return np.clip(cv2.addWeighted(up, 1.5, blur, -0.5, 0), 0, 255).astype(np.uint8)


orig = pp._classic_upscale
for name, fn in (('cubic', v_cubic), ('lanczos', v_lanczos), ('detail', v_detail),
                 ('detail_nounsharp', v_detail_nounsharp), ('unsharp', v_unsharp_only)):
    pp._classic_upscale = fn
    for scale in (2, 3):
        t0 = time.time()
        for meth in ('circle', 'young_laplace'):
            r = P.run_pipeline(bgr, use_sr=True, sr_scale=scale, angle_method=meth)
            a = r['steps']['angle']
            print(f'{name:16s} x{scale} {meth:15s} ok={r["ok"]} '
                  f'L={a.get("left")} R={a.get("right")} '
                  f'bbox={r["steps"]["preprocess"]["bbox"]} '
                  f't={time.time()-t0:.1f}s err={a.get("error")}')
pp._classic_upscale = orig
