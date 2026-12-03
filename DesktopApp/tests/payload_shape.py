"""检查 exe 返回的 JSON 结构是否覆盖前端所需字段（不参与打包）。"""
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from paths import ONEDIR_EXE   # noqa: E402
EXE = ONEDIR_EXE
B = 'http://127.0.0.1:5093'

p = subprocess.Popen([EXE, '--test', '--port', '5093'])
try:
    for _ in range(240):
        try:
            urllib.request.urlopen(B + '/api/ping', timeout=1).read()
            break
        except Exception:
            time.sleep(0.5)

    img = open(os.path.join(HERE, 'sample_drop.png'), 'rb').read()
    bd = '----shape'
    body = (f'--{bd}\r\nContent-Disposition: form-data; name="files"; '
            f'filename="d.png"\r\nContent-Type: image/png\r\n\r\n').encode() + img \
        + f'\r\n--{bd}--\r\n'.encode()
    req = urllib.request.Request(B + '/api/upload', data=body, method='POST',
                                 headers={'Content-Type':
                                          f'multipart/form-data; boundary={bd}'})
    uid = json.loads(urllib.request.urlopen(req).read())['added'][0]['id']

    pl = {'id': uid, 'use_sr': True, 'sr_scale': 3, 'baseline_mode': 'sobel_ransac',
          'edge_mode': 'canny', 'threshold': 'p88', 'angle_method': 'auto', 'compare': True}
    req = urllib.request.Request(B + '/api/run', data=json.dumps(pl).encode(),
                                 method='POST',
                                 headers={'Content-Type': 'application/json'})
    raw = urllib.request.urlopen(req, timeout=900).read().decode('utf-8')
    res = json.loads(raw)

    print('top keys      :', sorted(res.keys()))
    print('preprocess    :', json.dumps(res['preprocess'], ensure_ascii=False))
    print('baseline keys :', sorted(res['baseline'].keys()))
    print('contact keys  :', sorted(res['contact'].keys()))
    print('angle keys    :', sorted(res['angle'].keys()))
    print('stage steps   :', sorted({s['step'] for s in res['stages']}),
          '| 共', len(res['stages']), '张')
    print('comparison[0] :', json.dumps(res['angle']['comparison'][0], ensure_ascii=False)
          if res['angle'].get('comparison') else None)
    print('angle avg     :', res['angle']['avg_angle'], res['angle']['method_label'])
    print('JSON 里中文未被转义 :', '圆拟合' in raw)

    # 前端 renderSummary / renderDetails 依赖的字段
    need_pre = ['ok', 'sr_active', 'sr_engine', 'bbox', 'area', 'baseline']
    need_base = ['ok', 'mode', 'mode_label', 'k', 'b', 'invert', 'rmse', 'quality',
                 'score', 'slope_deg', 'n_inliers', 'n_points']
    need_con = ['ok', 'mode', 'mode_label', 'threshold', 'threshold_label',
                'left', 'right', 'span', 'arc_length']
    need_ang = ['ok', 'method', 'method_label', 'left', 'right', 'avg_angle',
                'asymmetry', 'confidence', 'left_rms', 'right_rms', 'left_points',
                'right_points', 'base_width', 'height', 'comparison']
    for label, obj, need in (('preprocess', res['preprocess'], need_pre),
                             ('baseline', res['baseline'], need_base),
                             ('contact', res['contact'], need_con),
                             ('angle', res['angle'], need_ang)):
        miss = [k for k in need if k not in obj]
        print(f'{label:11s} 缺失字段:', miss or '无 ✓')
    print('SHAPE OK')
finally:
    p.terminate()
