"""生成程序图标 app.ico / app.png（仅在需要重建图标时运行）。

    python make_icon.py

图标：深色圆角底 + 青紫渐变液滴 + 台面基线 + 接触角弧线。
纯 Pillow 手绘，不依赖任何外部素材。
"""
from __future__ import annotations

import math
import os

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'assets')          # 图标统一放在 packaging/assets/
S = 1024                                  # 先画大图再降采样 → 边缘平滑
BG_TOP = (20, 30, 42)
BG_BOT = (9, 13, 19)
DROP_A = (56, 189, 248)
DROP_B = (99, 102, 241)
BASE = (150, 174, 196)
ARC = (74, 222, 128)


def rounded_mask(size: int, radius: int) -> Image.Image:
    m = Image.new('L', (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size - 1, size - 1],
                                        radius=radius, fill=255)
    return m


def vertical_gradient(size: int, top, bot) -> Image.Image:
    g = Image.new('RGB', (1, size))
    px = g.load()
    for y in range(size):
        t = y / max(1, size - 1)
        px[0, y] = tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3))
    return g.resize((size, size))


def droplet_polygon(cx: float, cy: float, r: float, h: float, steps: int = 220):
    """水滴轮廓：下半为半圆，上半按 (1-t²)^0.65 收缩到尖顶。"""
    pts = []
    for i in range(steps + 1):                       # 底部半圆：右 → 左
        a = math.pi * i / steps
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    for i in range(1, steps):                        # 左侧上行 → 顶点
        t = i / steps
        w = r * (1.0 - t ** 2) ** 0.65
        pts.append((cx - w, cy - t * h))
    for i in range(steps, 0, -1):                    # 右侧下行
        t = i / steps
        w = r * (1.0 - t ** 2) ** 0.65
        pts.append((cx + w, cy - t * h))
    return pts


def build() -> Image.Image:
    size = S
    img = vertical_gradient(size, BG_TOP, BG_BOT).convert('RGBA')

    # 背景光晕
    glow = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([size * .10, size * .04, size * .90, size * .72],
                                 fill=(56, 189, 248, 46))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(size * .09)))

    # 液滴（先画形状，再用竖直渐变填充）
    body = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    bd = ImageDraw.Draw(body)
    base_y = size * .735                     # 台面高度
    r = size * .250                          # 液滴半径（宽度 = 2r）
    h = size * .325                          # 球缺高度，顶点位于 0.16S
    bd.polygon(droplet_polygon(size * .50, base_y - r, r, h),
               fill=(255, 255, 255, 255))
    body = Image.composite(vertical_gradient(size, DROP_A, DROP_B).convert('RGBA'),
                           body, body.split()[3])

    # 高光
    hl = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(hl).ellipse([size * .37, size * .33, size * .49, size * .55],
                               fill=(255, 255, 255, 130))
    body = Image.alpha_composite(body, hl.filter(ImageFilter.GaussianBlur(size * .022)))
    img = Image.alpha_composite(img, body)

    # 台面基线
    dr = ImageDraw.Draw(img)
    y = int(size * .735)
    dr.rounded_rectangle([size * .11, y, size * .89, y + size * .042],
                         radius=size * .021, fill=BASE)
    # 接触角提示弧：以左接触点为圆心（表示测量得到的接触角）
    cx, cy, R = size * .25, y, size * .20
    dr.arc([cx - R, cy - R, cx + R, cy + R],
           start=268, end=326, fill=ARC, width=int(size * .021))

    img.putalpha(rounded_mask(size, int(size * .22)))
    return img


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    img = build()
    png = os.path.join(OUT_DIR, 'app.png')
    ico = os.path.join(OUT_DIR, 'app.ico')
    img.resize((512, 512), Image.LANCZOS).save(png)
    img.save(ico, sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print('written:', png, ico)


if __name__ == '__main__':
    main()
