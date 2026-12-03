"""针对打包后的 exe 做端到端自测（不参与打包）。

用法： python _test/exe_e2e.py
"""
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
EXE = os.environ.get('ANGLEDROP_EXE') or ONEDIR_EXE
PORT = 5098
BASE = f'http://127.0.0.1:{PORT}'

if not os.path.isfile(EXE):
    raise SystemExit('exe not found: ' + EXE)

proc = subprocess.Popen([EXE, '--test', '--port', str(PORT)])
try:
    for _ in range(240):
        try:
            with urllib.request.urlopen(BASE + '/api/ping', timeout=1) as r:
                print('ping ->', json.loads(r.read()))
                break
        except Exception:
            if proc.poll() is not None:
                raise SystemExit('exe exited early, code=%s' % proc.returncode)
            time.sleep(0.5)
    else:
        raise SystemExit('exe server not ready')

    with urllib.request.urlopen(BASE + '/') as r:
        html = r.read().decode('utf-8')
    print('index.html ->', len(html), 'bytes; has upload box:', 'dropzone' in html)

    for path in ('/webui/style.css', '/webui/app.js'):
        with urllib.request.urlopen(BASE + path) as r:
            print(path, '->', len(r.read()), 'bytes')

    with urllib.request.urlopen(BASE + '/api/meta') as r:
        meta = json.loads(r.read())
    print('meta:', {k: v for k, v in meta.items() if k != 'catalog'})

    with open(os.path.join(HERE, 'sample_drop.png'), 'rb') as f:
        img = f.read()
    b = '----exeboundary'
    body = (f'--{b}\r\nContent-Disposition: form-data; name="files"; filename="sample.png"\r\n'
            'Content-Type: image/png\r\n\r\n').encode() + img + f'\r\n--{b}--\r\n'.encode()
    req = urllib.request.Request(BASE + '/api/upload', data=body, method='POST',
                                 headers={'Content-Type': f'multipart/form-data; boundary={b}'})
    with urllib.request.urlopen(req) as r:
        up = json.loads(r.read())
    uid = up['added'][0]['id']
    print('upload ok, id =', uid)

    for method in ('auto', 'young_laplace', 'circle', 'spline'):
        payload = {'id': uid, 'use_sr': True, 'sr_scale': 2, 'baseline_mode': 'sobel_ransac',
                   'edge_mode': 'scharr', 'threshold': 'p95', 'angle_method': method,
                   'compare': True}
        req = urllib.request.Request(BASE + '/api/run', data=json.dumps(payload).encode(),
                                     method='POST', headers={'Content-Type': 'application/json'})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=900) as r:
            res = json.loads(r.read())
        a = res['angle']
        print(f'  run {method:15s} ok={res["ok"]} L={a.get("left")} R={a.get("right")} '
              f'method={a.get("method_label")} stages={len(res["stages"])} '
              f't={time.time()-t0:.1f}s err={res.get("error")}')

    for ep in ('json', 'csv', 'png', 'stages.zip'):
        with urllib.request.urlopen(f'{BASE}/api/export/{ep}?id={uid}') as r:
            data = r.read()
        print(f'export {ep:11s} -> {len(data)/1024:.1f} KB')

    print('EXE E2E OK')
finally:
    proc.terminate()
    time.sleep(1)
    log = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'AngleDrop', 'app.log')
    if os.path.isfile(log):
        print('--- app.log tail ---')
        with open(log, encoding='utf-8', errors='replace') as f:
            print(''.join(f.readlines()[-25:]))
