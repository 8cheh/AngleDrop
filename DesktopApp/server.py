"""AngleDrop 桌面版 · 本地服务层（Flask）。

把 "Step to step" 的四步流水线包成一个只监听 127.0.0.1 的本地 Web 服务，
由 `app.py` 用原生窗口（pywebview）或系统浏览器打开。

接口一览
--------
GET  /                     单页 UI
GET  /api/meta             方法目录 / 超分能力 / 版本
POST /api/upload           上传图片（multipart，字段名 files）
GET  /api/thumb/<uid>      缩略图
GET  /api/full/<uid>       原图
POST /api/run              {id, ...参数} → 跑完整流水线
GET  /api/export/json      导出 JSON
GET  /api/export/csv       导出单张 CSV
GET  /api/export/png       导出标注 PNG
GET  /api/export/stages.zip 导出全部过程图（ZIP）
POST /api/batch            用同一套参数跑完所有图片 → CSV
GET  /api/ping             健康检查
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from urllib.parse import quote

import cv2
import numpy as np
from flask import (Flask, Response, jsonify, request, send_from_directory)

# --------------------------------------------------------------------------- #
# 路径与模块导入：源码运行 / PyInstaller 冻结运行都能工作
# --------------------------------------------------------------------------- #
FROZEN = bool(getattr(sys, 'frozen', False))
if FROZEN:
    BASE_DIR = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
else:
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# 源码布局：<Step to step>/DesktopApp/server.py，各步骤目录与 DesktopApp 同级
for _name in ('Pre-process', 'Sobel-lemma', 'baseline-lemma',
              'Y-L and other methods', 'UI and output'):
    _p = os.path.join(BASE_DIR, _name)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# BASE_DIR itself carries the drop3d package and the DesktopApp modules.
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import pipeline as P          # noqa: E402  Step to step/UI and output/pipeline.py
import preprocess as pp       # noqa: E402  Step to step/Pre-process/preprocess.py
import plugin_host as EXT     # noqa: E402  软件扩展（插件）机制

# 资源目录（html/css/js 与图标）
if FROZEN:
    WEB_DIR = os.path.join(BASE_DIR, 'webui')
else:
    WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'webui')

APP_NAME = 'AngleDrop'
APP_VERSION = '1.3.1'

# 启动时加载软件扩展（<程序目录>/extensions、用户目录、环境变量）
EXT_SUMMARY = EXT.load_extensions()

# --------------------------------------------------------------------------- #
# 全局状态
# --------------------------------------------------------------------------- #
MAX_RESULTS = 4          # 最多缓存几张图的完整结果
DISPLAY_MAX = 1500       # 展示图长边上限（像素）
THUMB_MAX = 240


class Store:
    """内存中的图片 / 结果仓库（线程安全）。"""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.images: "OrderedDict[str, dict]" = OrderedDict()
        self.results: "OrderedDict[str, dict]" = OrderedDict()

    # ---- 图片 ---- #
    def add_image(self, name: str, bgr: np.ndarray) -> str:
        uid = uuid.uuid4().hex[:12]
        h, w = bgr.shape[:2]
        with self.lock:
            self.images[uid] = {
                'name': name, 'bgr': bgr, 'size': (int(w), int(h)),
                'thumb': _limit(bgr, THUMB_MAX),
                'full': _limit(bgr, DISPLAY_MAX),
                'added': time.time(),
            }
        return uid

    def get_image(self, uid: str):
        with self.lock:
            return self.images.get(uid)

    def remove_image(self, uid: str) -> None:
        with self.lock:
            self.images.pop(uid, None)
            self.results.pop(uid, None)

    def clear(self) -> None:
        with self.lock:
            self.images.clear()
            self.results.clear()

    # ---- 结果 ---- #
    def put_result(self, uid: str, rec: dict) -> None:
        with self.lock:
            self.results[uid] = rec
            self.results.move_to_end(uid)
            while len(self.results) > MAX_RESULTS:
                self.results.popitem(last=False)

    def get_result(self, uid: str):
        with self.lock:
            return self.results.get(uid)


STORE = Store()

# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _limit(bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if max(h, w) <= max_side:
        return bgr
    s = max_side / float(max(h, w))
    return cv2.resize(bgr, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                      interpolation=cv2.INTER_AREA)


def _jpeg_data_url(bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return ''
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')


def _png_bytes(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode('.png', bgr)
    return buf.tobytes() if ok else b''


def _safe_name(name: str) -> str:
    base = os.path.splitext(os.path.basename(name or 'image'))[0]
    keep = [c for c in base if c.isalnum() or c in '-_ ()（）']
    return (''.join(keep).strip() or 'image')[:80]


def _attachment(kind: str, name: str) -> dict:
    """带 UTF-8 文件名支持的 Content-Disposition。"""
    ascii_fallback = name.encode('ascii', 'ignore').decode('ascii') or 'result'
    disp = (f"attachment; filename=\"{ascii_fallback}.{kind}\"; "
            f"filename*=UTF-8''{quote(name + '.' + kind)}")
    return {'Content-Disposition': disp}


def _attachment_any(filename: str) -> str:
    """给定完整文件名（含扩展名），生成 Content-Disposition。"""
    base, ext = os.path.splitext(filename)
    ascii_fallback = (base.encode('ascii', 'ignore').decode('ascii') or 'export') + ext
    return (f"attachment; filename=\"{ascii_fallback}\"; "
            f"filename*=UTF-8''{quote(filename)}")


def _decode_image(data: bytes):
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _config_from(data: dict) -> dict:
    """把前端 JSON 归一化成 run_pipeline 的关键字参数。"""
    def num(key, default, low, high):
        try:
            v = float(data.get(key, default))
        except (TypeError, ValueError):
            v = default
        return float(min(max(v, low), high))

    return {
        'use_sr': bool(data.get('use_sr', False)),
        'sr_scale': num('sr_scale', 3, 1, 4),
        'baseline_mode': str(data.get('baseline_mode', 'preprocess')),
        'max_slope': num('max_slope', 0.2, 0.01, 1.0),
        'band': int(num('band', 60, 10, 300)),
        'edge_mode': str(data.get('edge_mode', 'sobel')),
        'threshold': str(data.get('threshold', 'otsu')),
        'contact_band': num('contact_band', 10.0, 1.0, 80.0),
        'angle_method': str(data.get('angle_method', 'auto')),
        'window_frac': num('window_frac', 0.25, 0.05, 0.6),
        'v_frac': num('v_frac', 1.0, 0.2, 1.0),
        'compare': bool(data.get('compare', True)),
    }


def _run(uid: str, cfg: dict):
    item = STORE.get_image(uid)
    if item is None:
        return None, None
    t0 = time.time()
    result = P.run_pipeline(item['bgr'], **cfg)
    dt = time.time() - t0
    rec = {
        'name': item['name'],
        'trimmed': {
            'ok': result.get('ok'),
            'steps': result.get('steps', {}),
            'config': result.get('config', {}),
            'image_size': result.get('image_size'),
            'error': result.get('error'),
        },
        'annotated': _limit(_final_image(result), DISPLAY_MAX),
        'stages': [(int(s), str(n), _limit(img, DISPLAY_MAX), str(d))
                   for s, n, img, d in result.get('stages', [])],
        'time': dt,
    }
    STORE.put_result(uid, rec)
    return result, dt


def _final_image(result: dict):
    """流程中最后一张「接触角拟合」图，作为导出用标注图。"""
    chosen = None
    for step, sname, img, _desc in result.get('stages', []):
        if step == 4 and '拟合' in sname:
            chosen = img
    if chosen is None and result.get('stages'):
        chosen = result['stages'][-1][2]
    return chosen


# --------------------------------------------------------------------------- #
# Flask 应用
# --------------------------------------------------------------------------- #
def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024
    from studio import lab
    app.register_blueprint(lab)
    from science import science_bp
    app.register_blueprint(science_bp)
    try:                      # Flask >= 2.3
        app.json.ensure_ascii = False
        app.json.sort_keys = False
    except Exception:         # noqa: BLE001  老版本 Flask 走配置项
        app.config['JSON_AS_ASCII'] = False

    # ---------------- 页面与静态资源 ---------------- #
    @app.route('/')
    def index():
        return send_from_directory(WEB_DIR, 'studio.html')

    @app.route('/classic')
    def classic():
        return send_from_directory(WEB_DIR, 'index.html')

    @app.route('/webui/<path:fname>')
    def webui(fname):
        return send_from_directory(WEB_DIR, fname)

    @app.route('/api/ping')
    def ping():
        return jsonify({'ok': True, 'app': APP_NAME, 'version': APP_VERSION})

    @app.route('/api/meta')
    def meta():
        return jsonify({
            'app': APP_NAME,
            'version': APP_VERSION,
            'sr_available': bool(pp.sr_available()),
            'sr_engine': pp.sr_engine(),
            'catalog': P.METHOD_CATALOG,
            'defaults': _config_from({}),
            'extensions': EXT.REG.summary(),
        })

    @app.route('/api/extensions')
    def extensions_info():
        return jsonify(EXT.REG.summary())

    @app.route('/api/extensions/open', methods=['POST'])
    def extensions_open():
        return jsonify({'ok': True, 'path': EXT.open_extensions_dir()})

    @app.route('/api/extensions/reload', methods=['POST'])
    def extensions_reload():
        """重新扫描扩展目录（新放进去的 .py 无需重启程序）。"""
        for d in (EXT.REG.loaded, EXT.REG.errors):
            d.clear()
        EXT.load_extensions()
        return jsonify({'ok': True, 'extensions': EXT.REG.summary(),
                        'catalog': P.METHOD_CATALOG})

    # ---------------- 图片 ---------------- #
    @app.route('/api/upload', methods=['POST'])
    def upload():
        files = request.files.getlist('files') or request.files.getlist('file')
        added, failed = [], []
        for f in files:
            if not f or not f.filename:
                continue
            raw = f.read()
            bgr = _decode_image(raw)
            if bgr is None:
                failed.append(f.filename)
                continue
            uid = STORE.add_image(f.filename, bgr)
            item = STORE.get_image(uid)
            added.append({
                'id': uid, 'name': f.filename,
                'w': item['size'][0], 'h': item['size'][1],
                'thumb': _jpeg_data_url(item['thumb'], 82),
                'bytes': len(raw),
            })
        return jsonify({'added': added, 'failed': failed,
                        'total': len(STORE.images)})

    @app.route('/api/images')
    def images():
        with STORE.lock:
            out = [{'id': k, 'name': v['name'], 'w': v['size'][0], 'h': v['size'][1],
                    'has_result': k in STORE.results} for k, v in STORE.images.items()]
        return jsonify(out)

    @app.route('/api/thumb/<uid>')
    def thumb(uid):
        item = STORE.get_image(uid)
        if item is None:
            return jsonify({'error': 'not found'}), 404
        return Response(_png_bytes(item['thumb']), mimetype='image/png')

    @app.route('/api/full/<uid>')
    def full(uid):
        item = STORE.get_image(uid)
        if item is None:
            return jsonify({'error': 'not found'}), 404
        return Response(_png_bytes(item['full']), mimetype='image/png')

    @app.route('/api/remove', methods=['POST'])
    def remove():
        data = request.get_json(silent=True) or {}
        STORE.remove_image(str(data.get('id', '')))
        return jsonify({'ok': True, 'total': len(STORE.images)})

    @app.route('/api/clear', methods=['POST'])
    def clear():
        STORE.clear()
        return jsonify({'ok': True})

    # ---------------- 运行流水线 ---------------- #
    @app.route('/api/run', methods=['POST'])
    def run():
        data = request.get_json(silent=True) or {}
        uid = str(data.get('id', ''))
        if STORE.get_image(uid) is None:
            return jsonify({'error': '图片不存在，请重新上传'}), 404
        cfg = _config_from(data)
        try:
            result, dt = _run(uid, cfg)
        except Exception as exc:                     # noqa: BLE001
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'处理失败：{exc}'}), 500
        if result is None:
            return jsonify({'error': '图片不存在'}), 404

        steps = result['steps']
        stages = [{'step': int(s), 'name': str(n), 'desc': str(d),
                   'url': _jpeg_data_url(img),
                   'w': int(img.shape[1]), 'h': int(img.shape[0])}
                  for s, n, img, d in result['stages']]
        item = STORE.get_image(uid)
        return jsonify({
            'ok': bool(result['ok']),
            'name': item['name'],
            'image_size': [item['size'][0], item['size'][1]],
            'elapsed': round(dt, 2),
            'config': cfg,
            'stages': stages,
            'preprocess': steps['preprocess'],
            'baseline': steps['baseline'],
            'contact': steps['contact'],
            'angle': steps['angle'],
            'error': result.get('error'),
        })

    # ---------------- 导出 ---------------- #
    @app.route('/api/export/json')
    def export_json():
        uid = request.args.get('id', '')
        rec = STORE.get_result(uid)
        if rec is None:
            return jsonify({'error': '请先运行流水线'}), 404
        txt = json.dumps(P.result_to_dict(rec['trimmed'], rec['name']),
                         ensure_ascii=False, indent=2)
        name = _safe_name(rec['name']) + '_result'
        return Response(txt.encode('utf-8'), mimetype='application/json',
                        headers=_attachment('json', name))

    @app.route('/api/export/csv')
    def export_csv():
        uid = request.args.get('id', '')
        rec = STORE.get_result(uid)
        if rec is None:
            return jsonify({'error': '请先运行流水线'}), 404
        txt = P.result_to_csv(rec['trimmed'], rec['name'])
        name = _safe_name(rec['name']) + '_result'
        return Response(txt.encode('utf-8-sig'), mimetype='text/csv',
                        headers=_attachment('csv', name))

    @app.route('/api/export/png')
    def export_png():
        uid = request.args.get('id', '')
        rec = STORE.get_result(uid)
        if rec is None or rec.get('annotated') is None:
            return jsonify({'error': '请先运行流水线'}), 404
        name = _safe_name(rec['name']) + '_annotated'
        return Response(_png_bytes(rec['annotated']), mimetype='image/png',
                        headers=_attachment('png', name))

    @app.route('/api/export/stages.zip')
    def export_zip():
        uid = request.args.get('id', '')
        rec = STORE.get_result(uid)
        if rec is None:
            return jsonify({'error': '请先运行流水线'}), 404
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
            for i, (step, sname, img, desc) in enumerate(rec['stages'], 1):
                safe = _safe_name(sname) or f'stage{i}'
                zf.writestr(f'{i:02d}_step{step}_{safe}.png', _png_bytes(img))
            zf.writestr('result.json',
                        json.dumps(P.result_to_dict(rec['trimmed'], rec['name']),
                                   ensure_ascii=False, indent=2).encode('utf-8'))
        buf.seek(0)
        name = _safe_name(rec['name']) + '_stages'
        return Response(buf.getvalue(), mimetype='application/zip',
                        headers=_attachment('zip', name))

    @app.route('/api/export/ext/<key>')
    def export_ext(key):
        """调用扩展注册的导出器。"""
        uid = request.args.get('id', '')
        rec = STORE.get_result(uid)
        if rec is None:
            return jsonify({'error': '请先运行流水线'}), 404
        entry = EXT.REG.export.get(str(key).lower())
        if entry is None:
            return jsonify({'error': f'未找到扩展导出器 {key}'}), 404
        label, func = entry
        try:
            out = func(rec)
        except Exception as exc:                          # noqa: BLE001
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'扩展导出失败：{exc}'}), 500
        data, filename, mime = out
        return Response(data, mimetype=mime,
                        headers={'Content-Disposition':
                                 _attachment_any(filename)})

    @app.route('/api/batch', methods=['POST'])
    def batch():
        data = request.get_json(silent=True) or {}
        cfg = _config_from(data)
        with STORE.lock:
            ids = list(STORE.images.keys())
        if not ids:
            return jsonify({'error': '还没有上传图片'}), 400
        rows, summary = [], []
        for uid in ids:
            item = STORE.get_image(uid)
            try:
                result, dt = _run(uid, cfg)
            except Exception as exc:                  # noqa: BLE001
                summary.append({'name': item['name'], 'ok': False, 'error': str(exc)})
                continue
            csv_lines = P.result_to_csv(result, item['name']).splitlines()
            if len(csv_lines) >= 2:
                rows.append(csv_lines[1])
            ang = result['steps']['angle']
            summary.append({
                'name': item['name'], 'ok': bool(result['ok']),
                'avg_angle': ang.get('avg_angle'),
                'left': ang.get('left'), 'right': ang.get('right'),
                'method': ang.get('method_label'),
                'elapsed': round(dt, 2),
                'error': result.get('error'),
            })
        csv_text = '\n'.join([','.join(P.CSV_COLUMNS)] + rows) + '\n'
        return jsonify({'csv': csv_text, 'summary': summary, 'count': len(summary)})

    @app.errorhandler(404)
    def _404(_e):
        return jsonify({'error': 'not found'}), 404

    @app.errorhandler(500)
    def _500(_e):
        return jsonify({'error': 'internal error'}), 500

    return app


app = create_app()
