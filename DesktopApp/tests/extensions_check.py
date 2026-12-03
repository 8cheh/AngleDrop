"""扩展机制自测：加载 + 四类扩展点各跑一遍（不参与打包）。"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, APP)

import cv2                                    # noqa: E402
import server as S                            # noqa: E402  触发 sys.path + 扩展加载
import plugin_host as EXT                     # noqa: E402

print('扩展目录:', EXT.extension_dirs())
summary = EXT.REG.summary()
print('已加载:', [x['file'] for x in summary['loaded']])
print('错误  :', [x['error'] for x in summary['errors']] or '无')
for kind in ('baseline', 'edge', 'angle', 'export'):
    print(f'  {kind:9s}:', [r['key'] for r in summary[kind]])

import pipeline as P                          # noqa: E402
print('catalog 里能看到扩展:',
      'theil_sen' in P.METHOD_CATALOG['baseline'],
      'diag_gradient' in P.METHOD_CATALOG['edge'],
      'poly4' in P.METHOD_CATALOG['angle'])

bgr = cv2.imread(os.path.join(HERE, 'sample_drop.png'))

cases = [
    ('扩展基线 theil_sen', dict(baseline_mode='theil_sen', angle_method='auto')),
    ('扩展接触线 diag_gradient', dict(baseline_mode='preprocess', edge_mode='diag_gradient',
                                  angle_method='auto')),
    ('扩展角度 poly4', dict(baseline_mode='preprocess', angle_method='poly4')),
    ('扩展 + 超分', dict(use_sr=True, sr_scale=2, baseline_mode='theil_sen',
                     edge_mode='diag_gradient', angle_method='poly4')),
]
for label, cfg in cases:
    r = P.run_pipeline(bgr, **cfg)
    a = r['steps']['angle']
    b = r['steps']['baseline']
    c = r['steps']['contact']
    print(f'{label:24s} ok={r["ok"]} 基线={b.get("mode_label")} '
          f'L={a.get("left")} R={a.get("right")} 方法={a.get("method_label")} '
          f'stages={len(r["stages"])} err={a.get("error")}')
    assert r['ok'], f'{label} 失败：{a.get("error")}'

# ---- 扩展导出 ----
client = S.app.test_client()
img = open(os.path.join(HERE, 'sample_drop.png'), 'rb').read()
res = client.post('/api/upload', data={'files': (__import__('io').BytesIO(img), 'sample.png')},
                  content_type='multipart/form-data')
uid = res.get_json()['added'][0]['id']
res = client.post('/api/run', json={'id': uid, 'angle_method': 'auto'})
print('run ->', res.get_json()['ok'], res.get_json()['angle']['avg_angle'])
for key in ('markdown',):
    res = client.get(f'/api/export/ext/{key}?id={uid}')
    body = res.data.decode('utf-8')
    print(f'export/ext/{key} -> {res.status_code} {len(body)} bytes')
    print('   ---- 报告预览 ----')
    for line in body.splitlines()[:14]:
        print('   ', line)
print('meta.extensions.loaded:', len(client.get('/api/meta').get_json()['extensions']['loaded']))
print('EXTENSIONS OK')
