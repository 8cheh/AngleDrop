"""对比源码与打包 exe 的算法结果是否一致（验证冻结环境里的 scipy 正常）。"""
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
PORT = 5097
BASE = f'http://127.0.0.1:{PORT}'

METHODS = ['young_laplace', 'young_laplace_cap', 'circle', 'ellipse', 'poly2', 'poly3',
           'spline', 'line', 'auto']


def run_against(base):
    with open(os.path.join(HERE, 'sample_drop.png'), 'rb') as f:
        img = f.read()
    b = '----cmpboundary'
    body = (f'--{b}\r\nContent-Disposition: form-data; name="files"; filename="s.png"\r\n'
            'Content-Type: image/png\r\n\r\n').encode() + img + f'\r\n--{b}--\r\n'.encode()
    req = urllib.request.Request(base + '/api/upload', data=body, method='POST',
                                 headers={'Content-Type': f'multipart/form-data; boundary={b}'})
    uid = json.loads(urllib.request.urlopen(req).read())['added'][0]['id']
    out = {}
    for m in METHODS:
        payload = {'id': uid, 'use_sr': False, 'baseline_mode': 'preprocess',
                   'edge_mode': 'sobel', 'threshold': 'otsu', 'angle_method': m,
                   'compare': False}
        req = urllib.request.Request(base + '/api/run', data=json.dumps(payload).encode(),
                                     method='POST', headers={'Content-Type': 'application/json'})
        a = json.loads(urllib.request.urlopen(req, timeout=900).read())['angle']
        out[m] = (a.get('left'), a.get('right'))
    return out


# ---- 源码版 ----
SRC_PY = os.environ.get('ANGLEDROP_SRC_PY') or sys.executable

src = subprocess.Popen([SRC_PY, '-X', 'utf8', os.path.join(APP, 'app.py'),
                        '--test', '--port', '5096'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(120):
    try:
        urllib.request.urlopen('http://127.0.0.1:5096/api/ping', timeout=1).read()
        break
    except Exception:
        time.sleep(0.25)
res_src = run_against('http://127.0.0.1:5096')
src.terminate()

# ---- exe 版 ----
exe = subprocess.Popen([EXE, '--test', '--port', str(PORT)])
for _ in range(240):
    try:
        urllib.request.urlopen(BASE + '/api/ping', timeout=1).read()
        break
    except Exception:
        if exe.poll() is not None:
            raise SystemExit('exe exited early')
        time.sleep(0.5)
res_exe = run_against(BASE)
exe.terminate()

print(f'{"method":18s} {"源码 L/R":>26s}   {"exe L/R":>26s}   一致')
allsame = True
for m in METHODS:
    a, b = res_src[m], res_exe[m]
    same = all((x is None and y is None) or (x is not None and y is not None
               and abs(x - y) < 1e-6) for x, y in zip(a, b))
    allsame &= same
    f = lambda t: '(%s, %s)' % tuple('None' if v is None else '%.3f' % v for v in t)
    print(f'{m:18s} {f(a):>26s}   {f(b):>26s}   {"OK" if same else "差异!"}')
print('结论：', '源码与 exe 结果完全一致 ✓' if allsame else '存在差异 ✗')
