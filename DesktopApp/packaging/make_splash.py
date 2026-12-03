"""生成启动画面 splash.png（仅重建启动图时运行）。

    python make_splash.py
"""
from __future__ import annotations

import math
import os

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'assets')          # 启动画面统一放在 packaging/assets/
W, H = 720, 460
BG_TOP = (22, 32, 45)
BG_BOT = (9, 13, 19)
DROP_A = (56, 189, 248)
DROP_B = (99, 102, 241)
BASE = (150, 174, 196)
ARC = (74, 222, 128)
TXT = (233, 238, 245)
MUTED = (139, 160, 179)


def vertical_gradient(size, top, bot):
    w, h = size
    g = Image.new('RGB', (1, h))
    px = g.load()
    for y in range(h):
        t = y / max(1, h - 1)
        px[0, y] = tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3))
    return g.resize((w, h))


def droplet(cx, cy, r, h, steps=220):
    pts = []
    for i in range(steps + 1):
        a = math.pi * i / steps
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    for i in range(1, steps):
        t = i / steps
        w = r * (1.0 - t ** 2) ** 0.65
        pts.append((cx - w, cy - t * h))
    for i in range(steps, 0, -1):
        t = i / steps
        w = r * (1.0 - t ** 2) ** 0.65
        pts.append((cx + w, cy - t * h))
    return pts


def font(size: int, bold: bool = False):
    """找一个可用的中文字体。"""
    cands = [
        r'C:\Windows\Fonts\msyhbd.ttc' if bold else r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\msyh.ttf', r'C:\Windows\Fonts\simhei.ttf',
        r'C:\Windows\Fonts\segoeui.ttf',
    ]
    from PIL import ImageFont
    for c in cands:
        if os.path.isfile(c):
            try:
                return ImageFont.truetype(c, size)
            except OSError:
                continue
    return ImageFont.load_default()


def build() -> Image.Image:
    img = vertical_gradient((W, H), BG_TOP, BG_BOT).convert('RGBA')

    glow = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([W * .18, -H * .35, W * .82, H * .55],
                                 fill=(56, 189, 248, 46))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(70)))

    # 液滴 Logo
    r, h = 62, 82
    cy = 186
    body = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(body).polygon(droplet(W / 2, cy, r, h), fill=(255, 255, 255, 255))
    body = Image.composite(vertical_gradient((W, H), DROP_A, DROP_B).convert('RGBA'),
                           body, body.split()[3])
    hl = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(hl).ellipse([W / 2 - 34, cy - 62, W / 2 - 4, cy - 8],
                               fill=(255, 255, 255, 120))
    body = Image.alpha_composite(body, hl.filter(ImageFilter.GaussianBlur(10)))
    img = Image.alpha_composite(img, body)

    dr = ImageDraw.Draw(img)
    y = int(cy + r + 5)
    dr.rounded_rectangle([W / 2 - 78, y, W / 2 + 78, y + 8], radius=4, fill=BASE)
    dr.arc([W / 2 - 78 - 66, y - 66, W / 2 - 78 + 66, y + 66],
           start=268, end=326, fill=ARC, width=5)

    # 文字
    f_title = font(44, bold=True)
    f_sub = font(18)
    t = 'AngleDrop'
    tw = dr.textlength(t, font=f_title)
    dr.text(((W - tw) / 2, y + 26), t, font=f_title, fill=TXT)
    s = '接触角测量工作台 · 超分 → 基线 / 分界线 → 轮廓拟合 → 输出'
    sw = dr.textlength(s, font=f_sub)
    dr.text(((W - sw) / 2, y + 88), s, font=f_sub, fill=MUTED)
    # 底部左侧留给 bootloader 的进度文本（text_pos 锚点 sw）

    # 圆角 + 描边
    mask = Image.new('L', (W, H), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=22, fill=255)
    img.putalpha(mask)
    ImageDraw.Draw(img).rounded_rectangle([0, 0, W - 1, H - 1], radius=22,
                                          outline=(38, 49, 61, 255), width=2)
    return img


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'splash.png')
    build().save(out)
    print('written:', out)


if __name__ == '__main__':
    main()
