"""AngleDrop 桌面版 · 启动器。

双击 exe（或 `python app.py`）后：

    1. 在 127.0.0.1 的随机空闲端口上启动本地服务（server.py）；
    2. 用原生窗口（pywebview / Edge WebView2）打开界面；
       若系统缺少 WebView2 运行库，则自动改用默认浏览器打开。

命令行参数
----------
    --port N       固定端口（默认自动选择空闲端口）
    --browser      强制使用系统默认浏览器（不开原生窗口）
    --window       强制使用原生窗口（失败也不回退浏览器）
    --test         只启动服务并打印地址，不开窗口（自动化测试用）
    --host HOST    监听地址（默认 127.0.0.1，仅本机可访问）
    --version      版本号
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser

APP_NAME = 'AngleDrop'
APP_VERSION = '1.3.1'
TITLE = 'AngleDrop · 接触角工作台'


# --------------------------------------------------------------------------- #
# 启动画面（仅在带 splash 的单文件版里存在；其它情况自动忽略）
# --------------------------------------------------------------------------- #
def splash_text(msg: str) -> None:
    try:
        import pyi_splash                     # type: ignore
    except Exception:                         # noqa: BLE001
        return
    try:
        pyi_splash.update_text(msg)
    except Exception:                         # noqa: BLE001
        pass


def splash_close() -> None:
    try:
        import pyi_splash                     # type: ignore
    except Exception:                         # noqa: BLE001
        return
    try:
        pyi_splash.close()
    except Exception:                         # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# 日志：打包成无控制台 exe 后，把输出写到本地文件，便于排查
# --------------------------------------------------------------------------- #
def setup_logging() -> str:
    log_dir = os.path.join(
        os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'), APP_NAME)
    try:
        os.makedirs(log_dir, exist_ok=True)
    except OSError:
        log_dir = os.path.expanduser('~')
    log_path = os.path.join(log_dir, 'app.log')
    if getattr(sys, 'frozen', False):
        try:
            stream = open(log_path, 'a', encoding='utf-8', buffering=1)
            sys.stdout = stream
            sys.stderr = stream
        except OSError:
            pass
    return log_path


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def wait_ready(port: int, host: str = '127.0.0.1', timeout: float = 60.0) -> bool:
    import urllib.request
    url = f'http://{host}:{port}/api/ping'
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                if r.status == 200:
                    return True
        except Exception:                              # noqa: BLE001
            time.sleep(0.15)
    return False


def serve(host: str, port: int) -> None:
    from server import app
    import logging
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)


# --------------------------------------------------------------------------- #
# 界面
# --------------------------------------------------------------------------- #
def open_native_window(url: str) -> bool:
    """用 pywebview 打开原生窗口；失败返回 False。"""
    try:
        import webview
    except Exception as exc:                           # noqa: BLE001
        print('[warn] pywebview 不可用：', exc)
        return False
    try:
        icon = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.ico')
        if getattr(sys, 'frozen', False):
            cand = os.path.join(getattr(sys, '_MEIPASS', ''), 'app.ico')
            if os.path.isfile(cand):
                icon = cand
        window = webview.create_window(
            TITLE, url,
            width=1480, height=940, min_size=(1120, 720),
            background_color='#f5f5f7',
            text_select=False, confirm_close=False,
        )
        webview.start(debug=False, private_mode=False)
        return True
    except Exception as exc:                           # noqa: BLE001
        print('[warn] 原生窗口启动失败：', exc)
        return False


def open_browser(url: str) -> None:
    print('界面地址：', url)
    try:
        webbrowser.open(url)
    except Exception as exc:                           # noqa: BLE001
        print('[warn] 无法自动打开浏览器：', exc)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=APP_NAME, description=TITLE)
    ap.add_argument('--port', type=int, default=0)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--browser', action='store_true', help='强制使用系统浏览器')
    ap.add_argument('--window', action='store_true', help='强制使用原生窗口')
    ap.add_argument('--test', action='store_true', help='只起服务，不开窗口')
    ap.add_argument('--version', action='version', version=f'{APP_NAME} {APP_VERSION}')
    args = ap.parse_args(argv)

    log_path = setup_logging()
    splash_text('正在加载图像算法库…')
    port = args.port or free_port()
    url = f'http://{args.host}:{port}/'

    print(f'== {APP_NAME} {APP_VERSION} ==')
    print('日志：', log_path)
    print('服务：', url, flush=True)

    splash_text('正在启动本地服务…')
    threading.Thread(target=serve, args=(args.host, port), daemon=True).start()
    if not wait_ready(port, args.host):
        splash_text('启动失败，请看日志文件')
        print('[error] 服务启动超时')
        return 2

    if args.test:
        splash_close()
        print('TEST_MODE_READY', url, flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
        return 0

    splash_text('正在打开界面…')
    splash_close()
    if args.window or not args.browser:
        if open_native_window(url):
            return 0
        if args.window:
            print('[error] 原生窗口不可用，且指定了 --window')
            return 3
        print('[info] 回退到系统浏览器')
    open_browser(url)
    return 0


if __name__ == '__main__':
    sys.exit(main())
