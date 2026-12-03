# extensions/ · 软件扩展目录

把 `*.py` 文件放进这个目录，**重启程序**（或点界面上的「重载扩展」），
新方法就会自动出现在对应的下拉框里，不需要重新打包 exe。

* 程序旁边的 `extensions/`（本目录）—— 便携式扩展，跟着 exe 走
* `%LOCALAPPDATA%\AngleDrop\extensions\` —— 用户级扩展，对所有位置的程序生效
* 环境变量 `ANGLEDROP_EXTENSIONS` —— 追加目录，多个用 `;` 分隔

文件名以 `_` 开头的会被跳过。

## 最小例子

```python
# extensions/my_method.py
import numpy as np

def my_angle(r, z, side, ctx):
    """r = f(z) 线性外推到 z=0，求切线角。"""
    import contact_angle as ca
    co = np.polyfit(z, r, 1)
    ang = ca.angle_from_tangent(float(co[0]), 1.0, side)
    return {'angle_deg': ang, 'rms_px': None, 'curve': lambda zs: np.polyval(co, zs)}

def register(api):
    api.register_angle('mymodel', '我的接触角模型', my_angle)
```

## 四类扩展点

### 1. 基线算法

```python
def f(image_bgr, loc, params) -> dict
```
* `loc`：预处理结果，含 `mask` / `k` / `b` / `invert` / `bbox`
* `params`：`{'mode','max_slope','band','seed'}`
* 返回：至少 `{'k','b'}`；可选 `invert`、`vis`、`evidence_vis`、`rmse`、
  `quality`、`n_inliers`、`n_points`、`slope_deg`
* 注册：`api.register_baseline('mykey', '显示名', f)`

### 2. 接触线 / 接触点算法

```python
def f(image_bgr, loc, params) -> dict
```
* `params`：`{'mode','threshold','contact_band'}`
* 返回：至少 `{'left': {'x','y'}, 'right': {'x','y'}}`；可选
  `edge_map`（uint8 0/255）、`vis`、`span`、`arc_length`
* 注册：`api.register_edge('mykey', '显示名', f)`

### 3. 接触角拟合模型

```python
def f(r, z, side, ctx) -> dict
```
* `r, z`：**基线坐标系**下的轮廓点（`z` 为到基线的垂距，`z>0` 为液相侧）
* `side`：`'left'` 或 `'right'`
* `ctx`：`{'side','contact_r','base_w','height','r_apex','r_sorted','z_sorted'}`
* 返回：至少 `{'angle_deg': float}`；可选 `rms_px`、`r0`、
  `curve`（`callable(zs) -> rs`，用于在结果图上画拟合曲线）、`model`
* 角度约定：`contact_angle.angle_from_tangent(tr, tz, side)`，`tz > 0`
* 注册：`api.register_angle('mykey', '显示名', f)`

### 4. 导出格式

```python
def f(record) -> (bytes, filename, mime)
```
* `record`：`{'name', 'trimmed', 'stages', 'annotated', 'time'}`
  （`trimmed['steps']` 就是 `preprocess / baseline / contact / angle` 四段结果）
* 注册：`api.register_export('mykey', '按钮文字', f)`

## 出错了怎么办

单个扩展加载失败不会影响主程序：
界面上「扩展」卡片会显示错误；也可以访问 `http://127.0.0.1:<端口>/api/extensions`
查看完整错误与 traceback。方法**调用时**报错同样只影响那一次测量
（会记录在 `/api/extensions` 里）。

## 自带的示例

`demo_extensions.py` 实现了四个可直接使用的新方法：
Theil–Sen 基线、对角梯度接触线、四次多项式切线、Markdown 报告。
