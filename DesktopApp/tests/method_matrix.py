"""方法矩阵自测（不参与打包）。"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'UI and output'))
for n in ('Pre-process', 'Sobel-lemma', 'baseline-lemma', 'Y-L and other methods'):
    sys.path.insert(0, os.path.join(HERE, '..', '..', n))
import cv2
import contact_angle as ca
import pipeline as P

bgr = cv2.imread(os.path.join(HERE, 'sample_drop.png'))
for sr in (False, True):
    for m in ca.ANGLE_METHODS:
        t0 = time.time()
        r = P.run_pipeline(bgr, use_sr=sr, sr_scale=3, angle_method=m)
        a = r['steps']['angle']
        L = a.get('left'); R = a.get('right')
        print(f'sr={int(sr)} {m:18s} ok={r["ok"]} '
              f'L={L if L is None else round(L,2)} R={R if R is None else round(R,2)} '
              f'{a.get("method_label") or a.get("error")} t={time.time()-t0:.1f}s')
