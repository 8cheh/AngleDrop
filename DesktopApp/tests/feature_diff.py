"""对照桌面版与原「UI and output」的参数集合（不参与打包）。"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = os.path.dirname(ROOT)          # .../Step to step


def cfg_keys(path):
    t = open(path, encoding='utf-8').read()
    i = t.find('def _config_from')
    seg = t[i:i + 1200]
    return sorted(set(re.findall(r"'([a-z_]+)':", seg)))


def html_ids(path):
    t = open(path, encoding='utf-8').read()
    return sorted(set(re.findall(r'id="([A-Za-z0-9_]+)"', t)))


d = cfg_keys(os.path.join(ROOT, 'server.py'))
o = cfg_keys(os.path.join(STEP, 'UI and output', 'app.py'))
print('桌面版 server.py 参数 :', d)
print('原 UI and output 参数 :', o)
print('  桌面版独有:', sorted(set(d) - set(o)))
print('  原版独有  :', sorted(set(o) - set(d)))
print()

pairs = [
    ('Pre-process/templates/index.html',),
    ('Sobel-lemma/templates/index.html',),
    ('baseline-lemma/templates/index.html',),
    ('Y-L and other methods/templates/index.html',),
    ('UI and output/templates/index.html',),
]
desk = set(html_ids(os.path.join(ROOT, 'webui', 'index.html')))
print('桌面版界面控件 id:', sorted(desk))
print()
for (p,) in pairs:
    ids = set(html_ids(os.path.join(STEP, p)))
    ctrl = {i for i in ids if i not in ('dz', 'file', 'imglist', 'info', 'placeholder',
                                        'stages', 'status', 'srbadge', 'summary', 'tabs')}
    print(f'{p:38s} 独有控件: {sorted(ctrl - desk)}')
