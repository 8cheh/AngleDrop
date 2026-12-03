"""启动与分析耗时基准（不参与打包）。

    python _test/bench.py
"""
import json
import os
import subprocess
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)                      # DesktopApp
sys.path.insert(0, HERE)
from paths import ANGLE, DEV, ONEFILE_EXE, ONEDIR_EXE, VENV_PY   # noqa: E402

VENV_PY = VENV_PY


def multipart(img_bytes, name='s.png'):
    bd = '----bench'
    body = (f'--{bd}\r\nContent-Disposition: form-data; name="files"; '
            f'filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + img_bytes \
        + f'\r\n--{bd}--\r\n'.encode()
    return body, f'multipart/form-data; boundary={bd}'


def bench(label, exe, port, n=3):
    if not os.path.isfile(exe):
        print(f'{label}: 找不到 {exe}')
        return
    p = subprocess.Popen([exe, '--test', '--port', str(port)])
    B = f'http://127.0.0.1:{port}'
    t0 = time.time()
    ok = False
    for _ in range(900):
        try:
            urllib.request.urlopen(B + '/api/ping', timeout=1).read()
            ok = True
            break
        except Exception:
            time.sleep(0.2)
    startup = time.time() - t0
    if not ok:
        p.terminate()
        print(f'{label}: 启动失败')
        return

    img = open(os.path.join(HERE, 'sample_drop.png'), 'rb').read()
    body, ctype = multipart(img)
    req = urllib.request.Request(B + '/api/upload', data=body, method='POST',
                                 headers={'Content-Type': ctype})
    uid = json.loads(urllib.request.urlopen(req).read())['added'][0]['id']

    ts, reported = [], []
    for _ in range(n):
        payload = {'id': uid, 'angle_method': 'auto', 'use_sr': False}
        req = urllib.request.Request(B + '/api/run', data=json.dumps(payload).encode(),
                                     method='POST',
                                     headers={'Content-Type': 'application/json'})
        a = time.time()
        res = json.loads(urllib.request.urlopen(req, timeout=600).read())
        ts.append(time.time() - a)
        reported.append(res['elapsed'])
    p.terminate()
    time.sleep(1.2)
    print(f'{label:22s} 启动 {startup:5.2f}s | 分析 {[round(t, 2) for t in ts]}  '
          f'(服务端 {reported})')


src = VENV_PY
if not os.path.isfile(src):
    src = sys.executable
if os.path.isfile(src):
    p = subprocess.Popen([src, '-X', 'utf8', os.path.join(APP, 'app.py'),
                          '--test', '--port', '5085'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    B = 'http://127.0.0.1:5085'
    t0 = time.time()
    for _ in range(600):
        try:
            urllib.request.urlopen(B + '/api/ping', timeout=1).read()
            break
        except Exception:
            time.sleep(0.2)
    startup = time.time() - t0
    img = open(os.path.join(HERE, 'sample_drop.png'), 'rb').read()
    body, ctype = multipart(img)
    req = urllib.request.Request(B + '/api/upload', data=body, method='POST',
                                 headers={'Content-Type': ctype})
    uid = json.loads(urllib.request.urlopen(req).read())['added'][0]['id']
    ts, rep = [], []
    for _ in range(3):
        payload = {'id': uid, 'angle_method': 'auto', 'use_sr': False}
        req = urllib.request.Request(B + '/api/run', data=json.dumps(payload).encode(),
                                     method='POST',
                                     headers={'Content-Type': 'application/json'})
        a = time.time()
        res = json.loads(urllib.request.urlopen(req, timeout=600).read())
        ts.append(time.time() - a)
        rep.append(res['elapsed'])
    p.terminate()
    print(f'{"源码 (venv)":22s} 启动 {startup:5.2f}s | 分析 {[round(t, 2) for t in ts]}  '
          f'(服务端 {rep})')

bench('单文件 exe', ONEFILE_EXE, 5087)
bench('文件夹版 exe', ONEDIR_EXE, 5086)
