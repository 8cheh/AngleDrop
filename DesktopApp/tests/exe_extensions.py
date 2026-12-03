"""验证打包后的 exe 能加载外部扩展（不参与打包）。"""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from paths import ONEFILE_EXE   # noqa: E402
EXE = os.environ.get('ANGLEDROP_EXE') or ONEFILE_EXE
PORT = 5089
B = f'http://127.0.0.1:{PORT}'


def post(path, payload):
    req = urllib.request.Request(B + path, data=json.dumps(payload).encode(),
                                 method='POST',
                                 headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


p = subprocess.Popen([EXE, '--test', '--port', str(PORT)])
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(B + '/api/ping', timeout=1).read()
            break
        except Exception:
            time.sleep(0.5)

    meta = json.loads(urllib.request.urlopen(B + '/api/meta').read())
    ext = meta['extensions']
    print('扩展目录  :', ext['dirs'])
    print('已加载    :', [x['file'] for x in ext['loaded']])
    print('错误      :', [x['error'] for x in ext['errors']] or '无')
    for k in ('baseline', 'edge', 'angle', 'export'):
        print(f'  {k:9s}:', [r['key'] for r in ext[k]])
    print('下拉框里可见:',
          'theil_sen' in meta['catalog']['baseline'],
          'diag_gradient' in meta['catalog']['edge'],
          'poly4' in meta['catalog']['angle'])
    assert ext['loaded'], '单文件 exe 没能加载外部扩展！'

    img = open(os.path.join(HERE, 'sample_drop.png'), 'rb').read()
    bd = '----ext'
    body = (f'--{bd}\r\nContent-Disposition: form-data; name="files"; '
            f'filename="s.png"\r\nContent-Type: image/png\r\n\r\n').encode() + img \
        + f'\r\n--{bd}--\r\n'.encode()
    req = urllib.request.Request(B + '/api/upload', data=body, method='POST',
                                 headers={'Content-Type':
                                          f'multipart/form-data; boundary={bd}'})
    uid = json.loads(urllib.request.urlopen(req).read())['added'][0]['id']

    for label, pl in (
        ('扩展基线 theil_sen', {'baseline_mode': 'theil_sen', 'angle_method': 'auto'}),
        ('扩展接触线 diag_gradient', {'edge_mode': 'diag_gradient', 'angle_method': 'auto'}),
        ('扩展拟合 poly4', {'angle_method': 'poly4'}),
    ):
        res = post('/api/run', dict({'id': uid}, **pl))
        a = res['angle']
        print(f'{label:24s} ok={res["ok"]} L={a.get("left")} R={a.get("right")} '
              f'{a.get("method_label")} stages={len(res["stages"])}')
        assert res['ok'], label + ' 失败'

    with urllib.request.urlopen(f'{B}/api/export/ext/markdown?id={uid}') as r:
        rep = r.read().decode('utf-8')
    print('扩展导出 markdown ->', len(rep), 'bytes; 头行:', rep.splitlines()[0])
    print('EXE EXTENSIONS OK')
finally:
    p.terminate()
