说明：FSRCNN_x3.pb、FSRCNN_x4.pb 与 FSRCNN-small_x4.pb（合计约 93 KB）已随本仓库一起放在 models 目录中，开箱即用；当运行环境缺少 cv2.dnn_superres （opencv-contrib）或模型文件时，超分仍会自动回退到 IBP 经典反投影，不会报错。

--------------------------------------------------------------------------------

把 FSRCNN 超分模型（*.pb）放到本目录即可启用神经网络超分。

需要的文件
----------
    FSRCNN_x3.pb      ← 3 倍模型（sr_available() 以它是否存在为准）
    FSRCNN_x2.pb      ← 可选
    FSRCNN_x4.pb      ← 可选

同时还需要 opencv-contrib-python（提供 cv2.dnn_superres）：

    pip install opencv-contrib-python
    python -m PyInstaller --clean --noconfirm AngleDrop.spec

模型来源（任选其一，均为公开的 FSRCNN 权重）
--------------------------------------------
1. OpenCV 官方测试模型仓库：
   https://github.com/Saafke/FSRCNN_Tensorflow/tree/master/models
   （下载 FSRCNN_x3.pb 后放到本目录）
2. 也可以使用 EDSR / ESPCN 的 .pb，但需要自行修改
   Pre-process/preprocess.py 中 setModel('fsrcnn', scale) 的算法名。

不放置模型时
------------
程序会自动使用内置的经典超分回退 —— 迭代反投影（IBP）：
双三次插值初值 + 用原始低分图像做残差反投影迭代，
只恢复真实存在的高频，不改变灰度分布，实测接触角精度与 DNN 相当。
