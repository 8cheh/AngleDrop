"""初始插值方式对 IBP 超分结果的影响。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'UI and output'))
for n in ('Pre-process', 'Sobel-lemma', 'baseline-lemma', 'Y-L and other methods'):
    sys.path.insert(0, os.path.join(HERE, '..', '..', n))
import cv2
import numpy as np
import preprocess as pp
import pipeline as P

bgr = cv2.imread(os.path.join(HERE, 'sample_drop.png'))


def make(interp, iters, alpha):
    def f(b, s):
        h, w = b.shape[:2]
        up = cv2.resize(b, (w * s, h * s), interpolation=interp)
        return pp._ibp_refine(b, up, s, iters=iters, alpha=alpha)
    return f


for label, interp in (('cubic', cv2.INTER_CUBIC), ('lanczos', cv2.INTER_LANCZOS4),
                      ('linear', cv2.INTER_LINEAR)):
    for iters in (4, 8, 12):
        pp._classic_upscale = make(interp, iters, 0.75)
        r = P.run_pipeline(bgr, use_sr=True, sr_scale=3, angle_method='circle')
        a = r['steps']['angle']
        print(f'{label:8s} iters={iters:2d} L={a["left"]:.2f} R={a["right"]:.2f} '
              f'bbox={r["steps"]["preprocess"]["bbox"]}')
