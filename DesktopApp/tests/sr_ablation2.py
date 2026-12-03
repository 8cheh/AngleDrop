"""对比不同超分回退策略（修正版，不递归）。"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'UI and output'))
for n in ('Pre-process', 'Sobel-lemma', 'baseline-lemma', 'Y-L and other methods'):
    sys.path.insert(0, os.path.join(HERE, '..', '..', n))

import cv2
import numpy as np
import pipeline as P

bgr = cv2.imread(os.path.join(HERE, 'sample_drop.png'))
ORIG = None
import preprocess as pp
ORIG = pp._classic_upscale


def v_detail_nounsharp(b, s):
    up = cv2.resize(b, (b.shape[1] * s, b.shape[0] * s), interpolation=cv2.INTER_CUBIC)
    return cv2.detailEnhance(up, sigma_s=8, sigma_r=0.08)


def v_unsharp(b, s):
    up = cv2.resize(b, (b.shape[1] * s, b.shape[0] * s), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), 3)
    return np.clip(cv2.addWeighted(up, 1.5, blur, -0.5, 0), 0, 255).astype(np.uint8)


def v_orig(b, s):
    up = cv2.resize(b, (b.shape[1] * s, b.shape[0] * s), interpolation=cv2.INTER_CUBIC)
    up = cv2.detailEnhance(up, sigma_s=8, sigma_r=0.08)
    blur = cv2.GaussianBlur(up, (0, 0), 3)
    return np.clip(cv2.addWeighted(up, 1.5, blur, -0.5, 0), 0, 255).astype(np.uint8)


for name, fn in (('detail_nounsharp', v_detail_nounsharp), ('unsharp', v_unsharp),
                 ('orig', v_orig)):
    pp._classic_upscale = fn
    for scale in (2, 3):
        for meth in ('circle', 'young_laplace'):
            t0 = time.time()
            r = P.run_pipeline(bgr, use_sr=True, sr_scale=scale, angle_method=meth)
            a = r['steps']['angle']
            print(f'{name:16s} x{scale} {meth:15s} ok={r["ok"]} '
                  f'L={a.get("left")} R={a.get("right")} '
                  f'bbox={r["steps"]["preprocess"]["bbox"]} t={time.time()-t0:.1f}s')
pp._classic_upscale = ORIG
