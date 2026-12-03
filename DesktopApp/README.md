# AngleDrop 桌面版 · 接触角测量工作台（单文件 exe + 软件扩展）

把 [`Step to step`](../README.md) 的四步流水线装进**一个双击就能用的 exe**：

```
上传图片 → ① 超分/预处理 → ② 基线·分界线识别 → ③ 接触线/接触点 → ④ 轮廓拟合 → 输出
            每个步骤的中间过程图都会在界面上展示，并可一键导出
```

| | |
|---|---|
| **产物** | [`../AngleDrop/AngleDrop.exe`](../AngleDrop) —— **只有一个文件**，拷到任何 64 位 Windows 上双击即可 |
| **体积** | 77.8 MB（单文件）／196 MB（文件夹版，启动更快） |
| **依赖** | 目标电脑**不需要装 Python**、不需要联网、不需要管理员权限 |
| **界面** | 原生窗口（pywebview + Edge WebView2）；缺 WebView2 时自动改用系统浏览器 |
| **启动** | 单文件版首次约 3–6 秒（带启动画面），文件夹版约 1.3 秒 |
| **扩展** | 支持外部插件：把 `.py` 放进 `extensions/` 就能加算法/导出格式，**不用重新打包** |

---

## 一、目录约定

```
Step to step/
├── AngleDrop/              ★ 发布目录：只放最必要的东西
│   ├── AngleDrop.exe            单文件主程序（77.8 MB）
│   ├── extensions/              软件扩展（可选，删掉也能跑）
│   └── 使用说明.txt
│
├── DesktopApp/             源码工程
│   ├── app.py                   启动器（挑端口 → 起服务 → 开原生窗口 + 启动画面）
│   ├── server.py                Flask 服务层（上传 / 运行 / 导出 / 批量 / 扩展）
│   ├── plugin_host.py           软件扩展宿主
│   ├── webui/                   单页界面（无外部 CDN，完全离线可用）
│   ├── extensions/              扩展目录源码（示例 + 文档）
│   ├── models/                  可选：放 FSRCNN_x*.pb 启用神经网络超分
│   ├── packaging/               打包相关（spec / build.bat / 图标生成 / 版本信息）
│   │   ├── AngleDrop.onefile.spec   单文件版配置
│   │   ├── AngleDrop.spec           文件夹版配置
│   │   ├── build.bat                一键打包
│   │   ├── make_icon.py             纯代码生成 app.ico / app.png
│   │   ├── make_splash.py           纯代码生成 splash.png（启动画面）
│   │   ├── version_info.txt         exe 版本资源
│   │   └── assets/                  上述脚本的产物
│   ├── tests/                   自测脚本（不参与打包）
│   ├── README.md                本文件
│   └── requirements.txt
│
├── _dev/                   构建中间产物（可随时删）
│   ├── venv/                    干净的构建虚拟环境
│   ├── work_1f/ work_nd/        PyInstaller 中间文件
│   └── dist/AngleDrop/          文件夹版输出
│
└── Pre-process/ Sobel-lemma/ baseline-lemma/ Y-L and other methods/ UI and output/
```

---

## 二、直接使用（拿到 exe 的人看这里）

1. 双击 `AngleDrop.exe`（已带启动画面，首次约 3–6 秒）；
2. 左侧点击 / 拖拽 / `Ctrl+V` 上传液滴图片（可多张）；
3. 选好方法（默认「自适应」全自动），点 **开始分析**；
4. 右侧查看四个步骤的全部过程图与接触角结果；
5. **导出** JSON / CSV / 标注 PNG / 全部过程图 ZIP / Markdown 报告。

发布时只需要拷贝这两项：

```
AngleDrop.exe          ← 主程序（必需）
extensions\            ← 软件扩展（可选）
```

---

## 三、软件扩展（不改主程序就能加算法）

程序启动时会扫描以下目录里的 `*.py`：

1. `<程序目录>/extensions/`（便携式，跟着 exe 走）
2. `%LOCALAPPDATA%\AngleDrop\extensions\`（用户级）
3. 环境变量 `ANGLEDROP_EXTENSIONS` 指定的目录（多个用 `;` 分隔）

放进去后点界面上的 **重载扩展** 即可生效（新方法会出现在下拉框里，带 `[扩展]` 前缀）。

| 类型 | 签名 | 注册 |
|---|---|---|
| 基线算法 | `f(image, loc, params) -> {'k','b', ...}` | `api.register_baseline(key, 名称, f)` |
| 接触线算法 | `f(image, loc, params) -> {'left','right', ...}` | `api.register_edge(key, 名称, f)` |
| 接触角模型 | `f(r, z, side, ctx) -> {'angle_deg', ...}` | `api.register_angle(key, 名称, f)` |
| 导出格式 | `f(record) -> (bytes, 文件名, mime)` | `api.register_export(key, 按钮名, f)` |

自带示例 [`extensions/demo_extensions.py`](extensions/demo_extensions.py) 实现了四个可直接使用的新方法：
Theil–Sen 稳健基线、对角梯度接触线、四次多项式切线、Markdown 测量报告。
完整 API 见 [`extensions/README.md`](extensions/README.md)。

单个扩展出错**不会影响主程序**：错误会显示在界面「扩展」卡片里，
也可以在 `http://127.0.0.1:<端口>/api/extensions` 看到完整 traceback。

---

## 四、自己打包

### 一键打包

双击 **`packaging/build.bat`**，它会：

1. 在 `_dev/venv` 创建**独立构建环境**（不污染你的 Python 环境）；
2. 只装最小依赖：`numpy / scipy / opencv-python-headless / Flask / pywebview / pyinstaller / Pillow`；
3. 生成图标与启动画面（缺失时）；
4. 打包单文件版 → `AngleDrop/AngleDrop.exe`，文件夹版 → `_dev/dist/AngleDrop/`；
5. 把 `extensions/` 复制到两个产物旁边。

### 手动打包

```bat
cd DesktopApp\packaging
..\..\_dev\venv\Scripts\python -m PyInstaller --clean --noconfirm ^
    --distpath ..\..\AngleDrop --workpath ..\..\_dev\work_1f AngleDrop.onefile.spec
..\..\_dev\venv\Scripts\python -m PyInstaller --clean --noconfirm ^
    --distpath ..\..\_dev\dist --workpath ..\..\_dev\work_nd AngleDrop.spec
```

> 国内网络慢可以加清华镜像：
> `-i https://pypi.tuna.tsinghua.edu.cn/simple`

### 为什么体积能压到 77.8 MB

| 手段 | 效果 |
|---|---|
| **干净 venv 构建** | 机器上装的 torch / transformers / langchain 等 1.4 GB 无关包再也不会被卷进来 |
| `opencv-python-headless` | cv2 从 112 MB 降到 ~40 MB（本程序不用 GUI 窗口） |
| 剔除 `opencv_videoio_ffmpeg*.dll` | 只处理静态图，省 29 MB |
| 排除 `scipy.stats/signal/ndimage/io/cluster/…` | 省 ~10 MB |
| 排除 `PIL / lxml / tkinter(文件夹版) / matplotlib` 等 | 省 ~20 MB |
| 不用 UPX 壳 | 体积换兼容性 + **大幅降低杀软误报** |

> 踩过的坑（已写进 spec 注释，并有 `tests/exclude_probe.py` 守护）：
> `scipy.fft`、`scipy.spatial`、`unittest` **不能**排除，
> 否则 `scipy.optimize / integrate / interpolate` 会整体导入失败，
> 表现为「Y–L 与样条模型静默失败」。这类问题要靠
> `tests/source_vs_exe.py` 逐方法比对数值才能发现。

### 启用神经网络超分（可选）

默认环境没有 `cv2.dnn_superres`，超分走内置的 **IBP 迭代反投影**（精度相当，见下文）。
要换成 FSRCNN：把 `FSRCNN_x3.pb` 放进 [`models/`](models/README.txt)，
并用装了 `opencv-contrib-python` 的环境打包。

> **关于「无病毒」**：产物是本机用开源工具 PyInstaller 从本仓库源码直接编译的，
> 不含第三方二进制、不写注册表、不建服务、不联网、不采集数据；
> 运行时只在 `127.0.0.1` 开一个本地页面，并在 `%LOCALAPPDATA%\AngleDrop\` 写日志。
> 少数杀软对「PyInstaller 打包的 exe」有启发式误报；遇到就把 `AngleDrop/` 加入信任，
> 或直接用源码运行 `python app.py`（功能完全一致）。

---

## 五、界面功能

### 左侧栏

1. **上传**：点击选择 / 拖拽 / `Ctrl+V` 粘贴，支持多图；列表可切换、可单独移除。
2. **分析参数**（分四组，颜色与流程步骤一一对应，自动记忆到本地）：
   * ① 超分：开关、2×/3×/4×
   * ② 基线：`预处理内置` + 6 种算法、最大倾角、搜索带宽度
   * ③ 接触线：6 种边缘算法 × 3 种阈值、接触带宽度
   * ④ 拟合：9 种模型（含 `自适应`）、拟合窗口占比、多模型对比
3. **扩展**：已加载的扩展列表 + 「重载扩展」/「打开扩展目录」。
4. **开始分析** / **恢复默认参数** / **批量 CSV**。

### 右侧主区

* **结果概览**：左/右接触角、平均接触角、置信度、耗时，以及本次使用的各步方法。
* **过程图库**：按 `① ② ③ ④` 分页展示每一步的中间图——
  原图、超分图、液滴定位（掩码+基线+包围盒）、基线证据图/行剖面、边缘图、
  接触线结果、拟合曲线、模型对比条形图。
  点击任意图进入**大图查看**：滚轮缩放、拖拽平移、`←/→` 切换、`Esc` 关闭。
* **详细数据**：四步的全部数值（方程、坐标、RMSE、内点、Y–L 参数…）+ 各模型对比表。
* **导出**：`JSON` / `CSV` / 标注 `PNG` / 全部过程图 `ZIP` + 扩展提供的格式。

---

## 六、接口（本地 HTTP，仅 127.0.0.1）

| 端点 | 方法 | 说明 |
|---|---|---|
| `/` | GET | 单页界面 |
| `/api/ping` | GET | 健康检查 |
| `/api/meta` | GET | 版本、超分引擎、方法目录、默认参数、**扩展概览** |
| `/api/upload` | POST | multipart 上传（字段 `files`），返回 id / 尺寸 / 缩略图 |
| `/api/thumb/<id>`、`/api/full/<id>` | GET | 缩略图 / 原图 |
| `/api/run` | POST | `{id, ...参数}` → 各阶段 base64 图 + 四步结构化结果 |
| `/api/remove`、`/api/clear` | POST | 删除单张 / 清空 |
| `/api/export/json｜csv｜png｜stages.zip` | GET | `?id=` 导出 |
| `/api/export/ext/<key>` | GET | 扩展提供的导出格式 |
| `/api/extensions`、`/api/extensions/reload`、`/api/extensions/open` | GET/POST | 扩展信息 / 重载 / 打开目录 |
| `/api/batch` | POST | 用同一套参数跑完所有图片，返回汇总 CSV |

命令行参数：`--port N`、`--browser`（强制浏览器）、`--window`（强制原生窗口）、
`--test`（只起服务不开窗口，自动化测试用）、`--version`。

---

## 七、测试（`tests/`，不参与打包）

```bat
cd DesktopApp\tests
..\..\_dev\venv\Scripts\python -X utf8 exe_e2e.py          :: 发布版端到端
..\..\_dev\venv\Scripts\python -X utf8 exe_extensions.py   :: 发布版扩展加载
..\..\_dev\venv\Scripts\python -X utf8 source_vs_exe.py    :: 源码 vs exe 逐方法数值比对
..\..\_dev\venv\Scripts\python -X utf8 exclude_probe.py    :: 验证排除项没有破坏 scipy
..\..\_dev\venv\Scripts\python -X utf8 bench.py            :: 启动/分析耗时基准
```

| 脚本 | 作用 |
|---|---|
| `source_vs_exe.py` | **关键回归测试**：9 种拟合模型在源码与 exe 上逐位一致 |
| `exclude_probe.py` | 一个个屏蔽候选排除项，确认 scipy 仍可导入 |
| `exe_e2e.py` / `exe_extensions.py` / `payload_shape.py` | 打包后端到端 / 扩展 / JSON 结构 |
| `api_e2e.py` / `extensions_check.py` | 源码版端到端 / 扩展 |
| `method_matrix.py` | 9 种拟合模型在合成 90° 液滴上的表现 |
| `sr_ablation*.py`、`ibp_proto.py`、`ibp_init.py` | 超分回退方案选型（见下节） |
| `make_sample.py` | 生成合成液滴图（90° 球缺 + 噪声） |
| `ui_static_check.py` | 前端 id/class 静态检查 |
| `window_probe.ps1` | 枚举进程窗口，确认原生窗口真的弹出来了 |
| `feature_diff.py` | 与 Python 版各步骤 app 做功能对照 |
| `paths.py` | 测试共用的路径解析 |

---

## 八、对算法做的一处修正：超分回退

原 `Pre-process/preprocess.py` 在无 `dnn_superres` 时回退到
`三次插值 + detailEnhance + 反锐化`。实测（合成 90° 液滴，见 `tests/sr_ablation*.py`）：

| 回退方式 | 测得接触角（理论 90°） | 掩码 |
|---|---|---|
| detailEnhance + 反锐化（旧） | **174.0°** ❌ | 溢出到台面 |
| 仅 detailEnhance | 175.0° ❌ | 溢出 |
| 仅反锐化 | 174.0° ❌ | 溢出 |
| 双三次插值 | 88.8° | 正常 |
| **双三次 + IBP 反投影（现）** | **89.1°** ✅ | 正常 |

原因：`detailEnhance` 会重排局部灰度，破坏 Otsu 阈值与边缘极性判断。
改为**迭代反投影**后既锐化了边缘，又保持灰度分布，精度回到 < 1°。
`tests/ibp_init.py` 还比较了初始插值方式（cubic / Lanczos / linear）与迭代次数，
最终选 **cubic + 8 次迭代**（Lanczos 的振铃在合成硬边缘上会带来 ~2° 偏差）。

---

## 九、常见问题

**Q：双击 exe 没反应？**
单文件版会先显示启动画面（解压 + 加载算法库，3–6 秒）。若一直没窗口，
看 `%LOCALAPPDATA%\AngleDrop\app.log`；服务已起来但窗口建不出来时，
用 `AngleDrop.exe --browser` 走浏览器模式。

**Q：端口被占用？**
程序默认自动选空闲端口；也可 `AngleDrop.exe --port 8080` 指定。

**Q：导出的文件在哪？**
原生窗口模式下走 WebView2 的下载（默认「下载」文件夹）；浏览器模式走浏览器下载目录。

**Q：想加自己的算法？**
写一个 `extensions/我的方法.py`，实现 `register(api)`，点「重载扩展」即可。
注意：**直接修改 `DesktopApp` 里的算法源码不会影响已打包的 exe**，需要重新 `build.bat`。

**Q：能处理多少张图？**
单张分析的结果会缓存最近 4 张；「批量 CSV」会依次跑完当前列表里的所有图片并汇总导出。
