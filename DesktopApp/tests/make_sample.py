"""生成一张合成液滴图，用于自测（不参与打包）。"""
import os

import numpy as np
import cv2

W, H = 900, 640
img = np.full((H, W, 3), 235, np.uint8)
# 台面
img[470:, :] = (150, 150, 150)
# 液滴（球缺）
cx, base = 450, 470
R = 210
for y in range(H):
    ang = np.arcsin(np.clip((base - y) / R, 0, 1))
    half = R * np.cos(ang)
    x0, x1 = int(cx - half), int(cx + half)
    if x1 > x0:
        img[y, x0:x1] = (40, 60, 90)
noise = np.random.default_rng(0).normal(0, 3, img.shape).astype(np.int16)
img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
cv2.GaussianBlur(img, (5, 5), 1.2, dst=img)
cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'sample_drop.png'), img)
print('written', img.shape)
