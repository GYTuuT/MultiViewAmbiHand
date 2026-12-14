# 开发与无界面运行

日常使用只需[启动 Python 服务](../README.md#第一次使用)。这里介绍真实推理所需的资源、命令行入口，以及修改工作台时如何找到负责相应行为的代码。

## 运行环境与模型

以下以 Ubuntu 24.04（含 WSL）和 Python 3.12 为例。前端已构建，直接运行工作台无需安装 Node.js。浏览器需支持 H.264 视频和 WebGL。

```bash
git clone https://github.com/GYTuuT/MultiViewAmbiHand.git
cd MultiViewAmbiHand
sudo apt-get install -y ffmpeg build-essential ninja-build python3.12-dev python3.12-venv
python3.12 -m venv .venv
source .venv/bin/activate
```

先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)选择 CPU 或 CUDA 版本，安装匹配的 `torch` 和 `torchvision`，再按 [PyTorch3D 安装指南](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md)安装 `pytorch3d`。合成演示也会加载 PyTorch3D。随后安装其余依赖并检查视频工具。

```bash
python -m pip install fastapi uvicorn pydantic python-multipart \
  numpy scipy opencv-python h5py timm pillow plotly viser trimesh tqdm
ffprobe -version
ffmpeg -hide_banner -encoders | grep libx264
```

`ffprobe` 用于读取视频时间戳，`ffmpeg` 的编码器列表中应包含 `libx264`。此时即可[启动工作台](../README.md#第一次使用)体验合成演示。

### 实拍推理资源

四视角示例由 [demo.py](../backend/demo.py) 生成，运行它可以检查页面、视频和任务流程。真实推理还需要下表中的文件，路径相对于仓库根目录。

| 使用阶段 | 文件 |
| --- | --- |
| [WiLoR 手部检测](../../PerViewMethods/HandDetection/WiLoRDetector/README.md) | `checkpoints/PerViewMethods/WiLoRDetector/detector_state_dict.pt` |
| [位姿与运动](../backend/inference/prediction.py) | `checkpoints/PerViewMethods/AmbiHypoHandSwarm-VitLarge/PoseDynamics-261201173600/model_weights.pt` |
| [关节热图](../backend/inference/prediction.py) | `checkpoints/PerViewMethods/AmbiHypoHandSwarm-VitLarge/HeatmapTrans-261128200853/model_weights.pt` |
| [MANO 手模型](../../common/kinematics/mano/model.py) | `checkpoints/mano_models/MANO_LEFT.pkl` 和 `MANO_RIGHT.pkl` |

模型下载入口见[项目首页](../../README_zh.md#模型下载)。转换 WiLoR 检测器时，将可信的官方 `detector.pt` 放在 [ProjectPathManager.py](../../ProjectPathManager.py) 中 `wilor_checkpoint_root` 指向的目录，按需修改该路径。安装转换依赖后在仓库根目录运行脚本，生成表中的 `detector_state_dict.pt`。

```bash
python -m pip install ultralytics dill
python PerViewMethods/HandDetection/WiLoRDetector/scripts/convert_wilor_detector.py
```

工作台优先使用 `cuda:0`，CUDA 不可用时使用 CPU。首次实拍推理可能需要编译原生算子，请确保 C++ 编译器支持 OpenMP，算子目录和 PyTorch 扩展缓存可写。使用 CUDA 时还需匹配的 CUDA Toolkit。

若演示能完成而实拍任务失败，先按出错阶段检查模型和设备。若出现「等待推理设备」，同一服务中的其他任务可能正在占用推理锁。

## 无界面运行

[run_pipeline.py](../scripts/run_pipeline.py) 调用与网页相同的实拍处理阶段。准备好模型和[翻书片段](built-in-clips.md)后，从仓库根目录运行以下示例，用 CPU 以 10 fps 处理前 1 秒。

```bash
python - <<'PY'
from fractions import Fraction
from MultiViewWebStudio.scripts.run_pipeline import RunConfig, main

main(RunConfig(clip="mobile_phone_book_subject_2", end_s=Fraction(1),
               fps=Fraction(10), device="cpu"))
PY
```

终端会打印运行目录和各阶段目录。打开 `selection` 一行指向的目录即可找到 `results.h5`。如果只想验证抽帧，可在 `RunConfig` 中传入 `stages=()`，再查看运行目录中的 `samples.json` 和 `camera-0/sampled.mp4`。

直接执行脚本会使用 `cuda:0`，以 30 fps 处理完整的 20 秒翻书片段。完整运行会保存逐帧图像、四类推理数据和视频，需预留更多磁盘空间和内存。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python MultiViewWebStudio/scripts/run_pipeline.py
```

- 换片段时传入 `clip` 标识。创建新运行时 `start_s`、`end_s`、`fps` 控制采样，命令行默认固定为 30 fps。可以用 `device="cpu"` 指定 CPU 推理。
- 继续已有运行时，把 `existing_run` 设为[真实运行目录](results.md#找到未导出的运行)的 `Path`，使用现有图像和标定。若缺少分相机采样视频，脚本会用已有抽帧图像重新编码。
- `stages` 给出本次实际执行的顺序。默认会依次运行 `detection`、`pose`、`heatmap`、`selection`，包括已经完成的阶段。若只打算重做筛选，先确认 `outputs.json` 指向两项有效估计，再传 `stages=("selection",)`。成功重做检测会撤下下游结果。

## 前端构建与调试

FastAPI 直接提供 [frontend/dist](../frontend/dist/) 的内容。修改 Vue、JS、样式、文案或静态资源后需要重新构建。下面的命令使用 Node.js 24 和 npm，从仓库根目录开始。`npm ci` 会按锁文件重装当前前端目录的依赖，`npm run build` 会更新 `dist/`。交付前端改动时应包含与源码对应的发行文件。

```bash
cd MultiViewWebStudio/frontend
export STUDIO_PYTHON="$(command -v python)"
npm ci
npm run build
```

调试时，在另一个终端从仓库根目录启动 [app.py](../app.py)，在上面已设置好环境变量的前端目录执行 `npm run dev`。访问 Vite 输出的本地地址即可预览修改。[Vite 配置](../frontend/vite.config.js)将 `/api` 请求转发到 `127.0.0.1:8096`，包括进度事件、视频与网格。最终再打开 8096 端口的页面检查发行文件。

构建和启动开发服务器都会调用 [generate_presentation.py](../frontend/scripts/generate_presentation.py)。它用 `markdown2` 生成帮助内容，从 NiceGUI 安装目录定位 Quasar 样式和图标字体。`STUDIO_PYTHON` 未设置时使用 `python`。若页面文字与任务提示不一致，检查 [strings.json](../frontend/content/strings.json) 中的两种语言及 [text.py](../text.py) 的进度翻译，重新构建并重启 Python 服务。面板分组、片段列表和标定示例来自 [presentation.json](../frontend/content/presentation.json)。字体、视频预检组件和 3D 材质见[浏览器资产说明](../frontend/public/studio-assets/README.md)。

## 从点击按钮到发布结果

以重做关节热图为例。用户点击按钮时仍能播放原来的筛选视频，成功发布新热图后需要重新筛选。要解释这一变化，可以顺着下面几个位置检查。

1. [App.vue](../frontend/src/App.vue) 保存当前视频阶段、弹窗和表单草稿。[WorkflowPane.vue](../frontend/src/workspace/WorkflowPane.vue) 结合任务状态、采样参数与已发布结果决定按钮是否可用。页面通过 `POST /api/sessions/{sid}/jobs` 提交阶段和参数。
2. [app.py](../app.py) 按会话接收任务，[session.py](../session.py) 检查当前采样参数，安排抽帧或推理。[stages.py](../backend/stages.py) 决定输入依赖，热图和位姿都读取检测结果，彼此独立。
3. [workflow.py](../backend/workflow.py) 对同一运行加锁，在临时阶段目录完成计算。[report.py](../backend/reports/report.py) 按采样行生成视频、校验时间轴并统计覆盖率。成功后 [Capture.record](../backend/run.py) 更新 `outputs.json`。新热图保留已有位姿，撤下依赖旧热图的筛选。
4. [state.py](../state.py) 将当前结果整理成可播放视图、统计和下载链接。浏览器通过 `GET /api/sessions/{sid}/events` 接收 SSE，连接和重连时取 `snapshot`，运行时用 `activity` 更新进度，发布后再取完整快照。旧筛选链接随结果撤下而失效。
5. [export.py](../backend/export.py) 复制发起导出时已发布的一组文件。排查「导出的还是旧结果」时，先确认导出是否早于新结果发布，再核对[导出目录](results.md#导出目录)。

一次失败的重跑会保留上次发布的结果。相同采样、上游输出和设备下重试，真实阶段可以复用未发布目录中写完的 H5，再次生成报告。检测另外保留完整的原始候选批次。切换输入后不会沿用不匹配的待处理目录。

### 采集、推理与时间

- 本地导入从 [ImportCapture.vue](../frontend/src/import/ImportCapture.vue) 和 [视频元数据读取](../frontend/src/import/video_import.js) 开始。浏览器使用 MediaInfo WASM 预读，服务用 [preflight.py](../preflight.py) 预检，再由 [imports.py](../imports.py) 对上传的实际文件复核。[内置片段](../backend/capture/clips.py) 按 `calibration.json` 中的相机顺序读取 MP4，并校验各路时间戳是否一致。两种输入都由 [sampling.py](../backend/capture/sampling.py) 按视频时间戳抽帧并矫正图像。
- [检测](../backend/inference/detection.py) 关联左右手框。[裁剪](../backend/inference/crop.py) 将框扩为 1.5 倍并取 256 像素方图。[预测](../backend/inference/prediction.py) 分相机和手侧按时间分块，PoseDynamics 使用 3 个积分步和[默认容量为 9 的运动记忆](../../PerViewMethods/AmbiHypoHandSwarm/factory.py)。
- [selection.py](../backend/inference/selection.py) 汇集同一手侧的候选和热图，利用多路 root 位置估计空间平移，并按公共采样时间划分连续段。相邻时间差大于 `max(0.3, 2.5 / fps)` 秒时切段，跨段运动增量不可用。轨迹算法见 [MultiViewTrajSelect](../../MultiViewTrajSelect/docs/architecture.md)，实际写出的坐标、有效位和时间轴见[结果指南](results.md)。

### 会话、播放与存储

[浏览器客户端](../frontend/src/api/client.js) 通过 `POST /api/sessions` 建立会话，用标签页存储和浏览器锁区分刷新与复制。刷新可接回仍存活的会话，复制标签页会新建会话。事件连接断开后，服务通常保留会话 30 分钟，执行任务或解码网格时会推迟回收。服务进程重启会丢失内存会话，磁盘文件仍保留。

[同步播放器](../frontend/src/players/synchronized_videos.js) 使用支持 HTTP Range 的视频地址，将各路播放器位置换算到共同时间。定位时写入每一路的播放位置，播放时以第一路为基准校正偏差。精确回查帧号要使用采样映射。

首次打开 3D 时，[mesh.py](../backend/reports/mesh.py) 从当前筛选结果解码双手网格，[mesh_player.js](../frontend/src/players/mesh_player.js) 按每块 120 帧读取顶点和有效位。结果变化时会清除对应网格。若视频正常但 3D 失败，可分别检查网格解码请求、分块请求和浏览器 WebGL 初始化。

默认根目录为 [`PROJECT_PATH_MANAGER`](../../ProjectPathManager.py) 的 `run_root / "MultiViewWebStudio"`。`demo/` 放演示视频，`uploads/` 保存上传录像，`runs/` 放运行，`exports/` 放导出。网页保存的中间和最终目录写入 `settings.json`，新会话也会加载。它们影响之后的网页抽帧，命令行新建运行仍使用默认的 `runs/`。

## 修改后如何检查

先按 [README](../README.md#第一次使用) 跑四视角示例，确认默认抽帧产生 40 行、两项估计可交换顺序、筛选可播放且演示禁止完整导出。改动导入时再用两路以上本地视频验证相机名、画幅错误和上传后复核。改动广角矫正时选头戴片段，检查修改俯仰角后是否要求重新抽帧。

涉及真实产物时用[翻书短例](../README.md#用翻书片段重建双手)核对 10 行映射、各相机视频、3D 查看器及 H5。改动发布逻辑时，重做热图，检查位姿仍可用、筛选需重做，刷新后两者状态一致。
