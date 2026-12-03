"""端到端 API 自测：起服务 → 上传 → 运行 → 导出（不参与打包）。"""
import io, json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PORT = 5099
BASE = f'http://127.0.0.1:{PORT}'

proc = subprocess.Popen([sys.executable, '-X', 'utf8', os.path.join(ROOT, 'app.py'),
                         '--test', '--port', str(PORT)],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        encoding='utf-8', errors='replace')
try:
    for _ in range(120):
        try:
            with urllib.request.urlopen(BASE + '/api/ping', timeout=1) as r:
                print('ping ->', json.loads(r.read()))
                break
        except Exception:
            time.sleep(0.25)
    else:
        raise SystemExit('server not ready')

    with urllib.request.urlopen(BASE + '/api/meta') as r:
        meta = json.loads(r.read())
    print('meta:', {k: v for k, v in meta.items() if k != 'catalog'})
    print('catalog keys:', {k: len(v) for k, v in meta['catalog'].items()})

    # --- 上传（multipart 手工拼装） ---
    with open(os.path.join(HERE, 'sample_drop.png'), 'rb') as f:
        img = f.read()
    boundary = '----testboundary1234'
    body = (f'--{boundary}\r\n'
            'Content-Disposition: form-data; name="files"; filename="液滴样本.png"\r\n'
            'Content-Type: image/png\r\n\r\n').encode() + img + f'\r\n--{boundary}--\r\n'.encode()
    req = urllib.request.Request(BASE + '/api/upload', data=body, method='POST',
                                 headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
    with urllib.request.urlopen(req) as r:
        up = json.loads(r.read())
    uid = up['added'][0]['id']
    print('upload ->', {k: v for k, v in up.items() if k != 'added'}, '| id', uid,
          '| thumb len', len(up['added'][0]['thumb']))

    # --- 运行 ---
    payload = {'id': uid, 'use_sr': True, 'sr_scale': 2, 'baseline_mode': 'preprocess',
               'edge_mode': 'sobel', 'threshold': 'otsu', 'angle_method': 'auto',
               'compare': True}
    req = urllib.request.Request(BASE + '/api/run', data=json.dumps(payload).encode(),
                                 method='POST', headers={'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.loads(r.read())
    print(f'run -> ok={res["ok"]} elapsed={res["elapsed"]}s wall={time.time()-t0:.1f}s '
          f'stages={len(res["stages"])}')
    for s in res['stages']:
        print('    step%d %-28s %-40s %dx%d url=%dKB'
              % (s['step'], s['name'], s['desc'][:40], s['w'], s['h'], len(s['url']) // 1024))
    print('    angle:', res['angle']['left'], res['angle']['right'], res['angle']['avg_angle'],
          res['angle']['method_label'], 'confidence', res['angle']['confidence'])
    print('    baseline:', res['baseline']['mode_label'], res['baseline']['k'])
    print('    contact :', res['contact']['left'], res['contact']['right'],
          res['contact']['span'])
    print('    comparison rows:', len(res['angle'].get('comparison') or []))
    print('    total json KB:', len(json.dumps(res)) // 1024)

    # --- 导出 ---
    for ep, tag in (('json', 'json'), ('csv', 'csv'), ('png', 'png'), ('stages.zip', 'zip')):
        with urllib.request.urlopen(f'{BASE}/api/export/{ep}?id={uid}') as r:
            data = r.read()
        print(f'export {tag:10s} -> {len(data)/1024:.1f} KB  {r.headers.get("Content-Disposition")[:90]}')

    # --- 批量 ---
    req = urllib.request.Request(BASE + '/api/batch', data=json.dumps({'angle_method': 'circle'}).encode(),
                                 method='POST', headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        b = json.loads(r.read())
    print('batch -> count', b['count'], 'summary', b['summary'])
    print('batch csv first line:', b['csv'].splitlines()[0][:120])
    print('ALL OK')
finally:
    proc.terminate()
    try:
        out = proc.communicate(timeout=10)[0]
    except Exception:
        out = ''
    print('--- server log ---')
    print((out or '')[-2000:])
