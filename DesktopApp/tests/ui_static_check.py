"""前端静态自检：app.js 里用到的 #id 是否都在 index.html 中存在。"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(HERE), 'webui')

html = open(os.path.join(WEB, 'index.html'), encoding='utf-8').read()
js = open(os.path.join(WEB, 'app.js'), encoding='utf-8').read()
css = open(os.path.join(WEB, 'style.css'), encoding='utf-8').read()

html_ids = set(re.findall(r'id="([^"]+)"', html))
js_ids = set(re.findall(r"\$\('#([A-Za-z0-9_]+)'\)", js))
js_ids |= set(re.findall(r"\$\('#'\s*\+\s*", js) and [])
# $("#xxx")
js_ids |= set(re.findall(r'\$\("#([A-Za-z0-9_]+)"\)', js))

missing = sorted(i for i in js_ids if i not in html_ids)
print('index.html ids:', len(html_ids))
print('app.js 引用的 ids:', len(js_ids))
print('缺失的 id:', missing or '无 ✓')

# CSS class 检查：html/js 中用到的 class 是否在 css 中有定义（只提示，不报错）
html_classes = set()
for m in re.findall(r'class="([^"]+)"', html):
    html_classes.update(m.split())
for m in re.findall(r"class=\\?\"([^\"\\]+)", js):
    html_classes.update(m.split())
css_classes = set(re.findall(r'\.([A-Za-z][A-Za-z0-9_-]*)', css))
undef = sorted(c for c in html_classes if c not in css_classes)
print('静态 class 未在 css 中定义:', undef or '无 ✓')

# 平衡检查
print('style.css 花括号平衡:', css.count('{') == css.count('}'), css.count('{'), css.count('}'))
