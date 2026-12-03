"""在源码环境里模拟「被 exclude 掉」的模块，找出谁导致 scipy 失效。

每个候选模块都在**全新子进程**里测试，避免 C 扩展重复导入的问题。

    .buildenv\\Scripts\\python.exe _test/exclude_probe.py
"""
import json
import os
import subprocess
import sys

CANDIDATES = [
    'scipy.stats', 'scipy.signal', 'scipy.ndimage', 'scipy.io', 'scipy.cluster',
    'scipy.odr', 'scipy.misc', 'scipy.datasets', 'scipy.differentiate',
    'scipy.fft', 'scipy.fftpack', 'scipy.spatial', 'scipy.spatial.transform',
    'matplotlib', 'PIL', 'lxml', 'yaml', 'setuptools', 'pkg_resources',
    'sqlite3', 'pydoc_data', 'lib2to3', 'unittest',
]

WORKER = r'''
import json, sys
blocked = sys.argv[1]
if blocked:
    class Blocker:
        def find_spec(self, name, path=None, target=None):
            if name == blocked or name.startswith(blocked + "."):
                raise ModuleNotFoundError("blocked: " + name)
            return None
    sys.meta_path.insert(0, Blocker())
out = {}
for label, stmt in (
    ("UnivariateSpline", "from scipy.interpolate import UnivariateSpline"),
    ("solve_ivp", "from scipy.integrate import solve_ivp"),
    ("least_squares", "from scipy.optimize import least_squares"),
    ("special", "import scipy.special"),
    ("sparse_linalg", "import scipy.sparse.linalg"),
):
    try:
        exec(stmt, {})
        out[label] = "ok"
    except Exception as exc:
        out[label] = type(exc).__name__ + ": " + str(exc)[:90]
print(json.dumps(out))
'''


def run(blocked):
    p = subprocess.run([sys.executable, '-X', 'utf8', '-c', WORKER, blocked],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {'__error__': (p.stdout + p.stderr)[-200:]}


base = run('')
print('无屏蔽:', base)
bad = []
for name in CANDIDATES:
    r = run(name)
    if r != base:
        bad.append(name)
        print(f'屏蔽 {name:24s} -> ' + '; '.join(
            f'{k}={v}' for k, v in r.items() if base.get(k) != v))
print()
print('会破坏 scipy 的排除项:', bad or '无 ✓')
