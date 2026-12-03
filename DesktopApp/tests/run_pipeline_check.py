"""在源码环境下直接跑一遍完整流水线，验证依赖与结果（不参与打包）。"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               '..', '..', 'UI and output')))
for n in ('Pre-process', 'Sobel-lemma', 'baseline-lemma', 'Y-L and other methods'):
    sys.path.insert(0, os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', '..', n)))

import cv2
import pipeline as P
import preprocess as pp

bgr = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sample_drop.png'))
print('sr_available:', pp.sr_available())
for cfg in (
    dict(use_sr=False, baseline_mode='preprocess', angle_method='circle'),
    dict(use_sr=True, sr_scale=2, baseline_mode='preprocess', angle_method='circle'),
    dict(use_sr=False, baseline_mode='sobel_ransac', angle_method='young_laplace'),
):
    t0 = time.time()
    r = P.run_pipeline(bgr, **cfg)
    dt = time.time() - t0
    steps = r['steps']
    print(cfg, '->ok', r['ok'], 'dt=%.2fs' % dt, 'stages=', len(r['stages']))
    print('   baseline:', steps['baseline'].get('mode'), steps['baseline'].get('k'))
    print('   contact :', steps['contact'].get('ok'), steps['contact'].get('error'))
    print('   angle   :', steps['angle'].get('left'), steps['angle'].get('right'),
          steps['angle'].get('error'))
    print('   csv     :', P.result_to_csv(r, 'sample').splitlines()[1][:150])
