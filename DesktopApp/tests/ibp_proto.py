"""原型：迭代反投影（IBP）超分 vs 纯三次插值。"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'UI and output'))
for n in ('Pre-process', 'Sobel-lemma', 'baseline-lemma', 'Y-L and other methods'):
    sys.path.insert(0, os.path.join(HERE, '..', '..', n))
import cv2, numpy as np
import preprocess as pp
import pipeline as P

bgr = cv2.imread(os.path.join(HERE, 'sample_drop.png'))


def ibp(low, scale, iters=8, alpha=0.75):
    h, w = low.shape[:2]
    up = cv2.resize(low, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    # 近似点扩散函数：轻微高斯
    big = up.astype(np.float32)
    for _ in range(iters):
        blur = cv2.GaussianBlur(big, (0, 0), 0.6)
        down = cv2.resize(blur, (w, h), interpolation=cv2.INTER_AREA)
        err = low.astype(np.float32) - down
        err_up = cv2.resize(err, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        big = big + alpha * err_up
    return np.clip(big, 0, 255).astype(np.uint8)


for name, fn in (('cubic', lambda b, s: cv2.resize(b, (b.shape[1]*s, b.shape[0]*s),
                                                   interpolation=cv2.INTER_CUBIC)),
                 ('ibp8', ibp)):
    pp._classic_upscale = fn
    for scale in (2, 3):
        t0 = time.time()
        r = P.run_pipeline(bgr, use_sr=True, sr_scale=scale, angle_method='circle')
        a = r['steps']['angle']
        print(f'{name:6s} x{scale} ok={r["ok"]} L={a.get("left"):.2f} R={a.get("right"):.2f} '
              f'bbox={r["steps"]["preprocess"]["bbox"]} t={time.time()-t0:.2f}s')
