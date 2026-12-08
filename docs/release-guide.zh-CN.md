# HuScale 发布版使用手册

[项目简介](../README.zh-CN.md) · [English](release-guide.md) · [Viser 按钮速查](viser-controls.zh-CN.md) · [自定义原子技能](custom-skills.zh-CN.md) · [报错排查](troubleshooting.zh-CN.md)

使用 Viser 编辑六点跟踪参考，搭配已验证的 **14490 全身 Tracker** 在 MuJoCo 中进行物理采集，随后在本地回放和导出 RGB。

| [01 · Viser 标定](#在-viser-中标定) | [02 · 物理采集](#物理采集示例) | [03 · 本地渲染](#本地回放示例) |
| :---: | :---: | :---: |
| <img src="media/workflow-calibration.webp" width="248" alt="HuScale 标定示例"> | <a href="#物理采集示例"><img src="media/room-collection-thumb.webp" width="248" alt="机器人在客厅抬起瓶子"></a> | <a href="#本地回放示例"><img src="media/room-render-thumb.webp" width="248" alt="办公室茶水间回放"></a> |
| CPU · 编辑不需要规划器 | CPU 或 CUDA 批量 IK · 无需图形后端 | NVIDIA EGL 或 Mesa 软件渲染 |

## 推荐环境

推荐使用 **Ubuntu 24.04 LTS x86-64、Conda（Python 3.11）和 Bash**。发布版固定 MuJoCo **3.8.1**、CPU ONNX Runtime **1.26.0** 和 Viser **1.1.1**。无论用 CUDA IK 还是 GPU 渲染，PyTorch 都可安装 **2.11.0 CPU 版**。导航、MuJoCo 物理和底层推理仍走 CPU，CUDA IK 需要 Warp 和兼容的 NVIDIA 驱动，GPU 渲染则单独使用 EGL。Windows 用户可在 WSL2 或远端 Linux 运行完整流程，用本机浏览器打开 Viser。

| 使用场景 | 建议配置 |
| --- | --- |
| Viser 标定与 IK 预览 | 仅 CPU。运行 `--for editor` 检查环境，不需要 SONIC 或服务端 OpenGL。 |
| 不带 RGB 的物理采集 | 默认 CPU，下载固定版本 SONIC，从 `--workers 1` 开始。 |
| CUDA IK 并行采集 | 可用的 NVIDIA CUDA 设备与[可选 Warp 依赖](../requirements-cuda-ik.txt)。从每卡两个 worker 开始，按实测吞吐调整。 |
| 无 GPU 的 RGB 或 MP4 导出 | 安装 Mesa OSMesa 或 Mesa 软件 EGL，使用 `--cpu-render`。先跑一个渲染进程。 |
| 经常导出 RGB 或 MP4 | 先用一张通过 `--for replay --gl egl` 检查的 GPU，Python 依赖仍用 CPU 版。 |

首次安装并跑单 worker，可以按 **8 个逻辑 CPU 线程、16 GiB 内存、SSD 预留 20 GiB** 规划。这是起步建议，不是测得的最低要求。20 GiB 只考虑安装、规划器和短测试，不是数据集容量。正式采集前，先按计划的分辨率和 RGB 设置采几条，再估算空间和并发。

### Ubuntu 安装步骤

先安装通用 Linux 工具和 CPU 原生运行库。有渲染需求时，再按用途选装图形选项。

```bash
sudo apt update
sudo apt install git curl ca-certificates bash coreutils findutils util-linux mawk libgomp1 libgl1

# 方案 A：CPU 软件渲染（OSMesa 和 Mesa EGL）。
# sudo apt install libosmesa6 libegl1 libegl-mesa0 libgl1-mesa-dri

# 方案 B：GPU EGL 加载器。先确保匹配的厂商驱动已可用。
# sudo apt install libegl1 libopengl0
```

先安装 Conda，再用仓库的 [`environment.yml`](../environment.yml) 创建 `huscale` 环境。配置文件安装 Python 和 pip，随后的命令在这个 Conda 环境内安装固定的 Python 依赖。[Conda 环境文档](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)

```bash
git clone https://github.com/GuanyuCai-SJTU/Huscale.git
cd Huscale
conda env create --file environment.yml
conda activate huscale
python -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.check_runtime --for editor
```

先从 PyTorch 官方 CPU 源安装 PyTorch，再从 PyPI 安装仓库固定的依赖。同一环境不混装 `onnxruntime` 和 `onnxruntime-gpu`。[PyTorch CPU wheel](https://pytorch.org/get-started/previous-versions/)

### 补充导航规划器并自检

只编辑和试解 IK 不需要下载导航权重。到站导航、物理采集和物理预览使用 NVIDIA 的 GEAR-SONIC 行走参考规划器。它不是执行动作的底层策略，需单独下载，也可用 `--planner` 指向已有文件。

```bash
mkdir -p models/sonic
curl --fail --location \
  https://huggingface.co/nvidia/GEAR-SONIC/resolve/7980b819ef25e35590be2e60b9354544399a072b/planner_sonic.onnx \
  --output models/sonic/planner_sonic.onnx
echo '39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea  models/sonic/planner_sonic.onnx' | sha256sum -c -
python collect.py --check-tracker
python -m scripts.check_runtime --for collect
```

要导出视频，用 `python -m scripts.check_runtime --for replay --cpu-render` 检查软件渲染，或用 `python -m scripts.check_runtime --for replay --gl egl` 检查 GPU EGL。两者都会真实渲染一帧并试编码 MP4，默认使用 `imageio-ffmpeg` 提供的编码器。运行 `python -m scripts.check_runtime --for all` 可以查看每个模块的自检结果。[硬件兼容与报错排查](troubleshooting.zh-CN.md) 列出驱动、Linux 系统依赖和各错误码的处理方式。

## 在 Viser 中标定

```bash
# 全任务 IK 编排，默认打开任务 2。
python calibrate.py --task task2 --lang zh

# 对物体标定抓取和放置动作。
python calibrate.py --mode binding --task task2 --port 10089 --lang zh
```

在浏览器打开 `http://127.0.0.1:10088` 进入任务编排器，或打开 `http://127.0.0.1:10089` 进入绑定工作台。顶部的 **Language / 语言** 可随时切换，不会清除草稿，也不会翻译自定义名称。远端 Linux 上运行时，用 `ssh -N -L 10088:127.0.0.1:10088 -L 10089:127.0.0.1:10089 user@host` 转发所需端口，再打开同样的本机地址。草稿和场景副本写在 `runs/calibration`，可用 `--workdir runs/my_calibration` 分开存放。

[![发布版中文 Viser 实屏，左侧为机器人和场景，右侧为语言、工作区和动作段控件](media/viser-binding-zh.webp)](media/viser-binding-zh.webp)

*绑定工作台左侧是机器人和场景，右侧选择工作区和动作段。图中展示的是可在本仓库复现的瓶子抓取示例，点击可放大。*

两个面板的具体操作和各按钮的作用见 [Viser 按钮与控件速查](viser-controls.zh-CN.md)。

### 示例 A · 标定任务 2 的完整流程

1. 在「当前任务段」选择首段 SONIC 导航。用场景中的根坐标轴调整终点 XY 和朝向。
2. 切换到抓取 IK 段并选中预抓取 Phase。拖动「右手」关键点，再点「预览求解当前 Phase IK」。如果当前 Phase 只开手或闭手，身体姿态继承上一段，不在该 Phase 再做身体 IK。
3. 点「预览播放全部 Phase」检查参考动作。然后点「保存整个 Task 并导出物理 Rollout」。复制界面里显示的导出 JSON 路径，传给 `collect.py --target`。

如果要调整站立默认姿态，在首段 SONIC 里用「编辑 Auto Route / IK 共用默认姿态（29 个全身关节）」，再点「保存为 Auto Route / IK 共用默认姿态」。新版把具名 MuJoCo 关节角写到当前工作目录的共享姿态中，不依赖旧版动作转换器，也不会覆盖仓库里的示例模板。

### 示例 B · 标定物体坐标系下的瓶子抓取

1. 在绑定工作台选择「瓶子抓取」，选中空间动作 Phase 后拖动关键点。该位姿以瓶子坐标系保存。手的闭合时机用独立的「闭手动作」Phase 表达。
2. 点「预览当前 Phase」，确认后点「保存绑定草稿」。如果需要用本次标定更新本地模板，再点「发布 Binding / Interaction」。
3. 点「启动物理预览」，用页内滑条查看实际执行和参考。也可切换到「箱内放置」继续标定。绑定模式的预览是单个技能的接触检查，不算整任务成功，整任务验收请走示例 A 和采集入口。

如需在六个示例之外定义任务，见[自定义原子技能与任务组合](custom-skills.zh-CN.md)。手册给出可复用模板、任务 YAML 和完整运行命令。

### 启动或预览失败时

| 现象 | 处理方式 |
| --- | --- |
| 端口占用 | 保留已有窗口，新的实例加 `--port 10090`。 |
| 缺包或导入失败 | 在用于启动的 Python 环境中运行 `python -m scripts.check_runtime --for editor`。界面已验证 Viser 1.0.30 和 1.1.1。 |
| 缺少 SONIC | 可以继续编辑和试解 IK。物理预览、采集时再下载或指定 `--planner`。 |
| EGL 不可用 | 可试 `--preview-gl osmesa` 或 `--preview-gl egl-software`。有桌面显示环境时可用 `--preview-gl glfw`。无法导出 MP4 时仍可保留物理状态，点「载入最近回放」查看。 |
| 求解或预览卡住 | IK 和物理预览在子进程中运行，超时不会关闭编辑器。默认分别是 120 秒和 300 秒，可用 `--ik-timeout`、`--preview-timeout` 调整。物理日志位于 `runs/calibration/previews`。 |

在 Linux 上可运行 `python tests/smoke_viser.py`，检查两个面板、中英文切换、草稿保存和重载、缺少规划器时的提示以及隔离 IK 求解。此测试不需要 SONIC 权重。

## 采集、回放与导出

### 物理采集示例

[![同一条录制轨迹的三个时刻：走近、抓取与抬起](media/room-collection-preview.webp)](media/room-collection-preview.webp)

*从左到右分别是走近、抓取和抬起。点击可放大。*

```bash
# 先采一条任务 1，要求通过物理验收。
python collect.py --task task1 --require-all --output runs/smoke

# 用内置场景和种子，六个任务各采一条。
python collect.py --task all --workers 2 --require-all --output runs/six_tasks

# 采任务 3，同时记录 320×320 头部单目 RGB。
python collect.py --task task3 --ego-rgb --require-all --output runs/task3-rgb

# 把路径替换成 Viser 保存并导出时显示的目标 JSON。
python collect.py --target "/path/to/exported_task.json" --output runs/custom
```

| 参数 | 任务 |
| --- | --- |
| `task1` | 抓取并抬起瓶子 |
| `task2` | 抓瓶并放入开口箱 |
| `task3` | 踩踏板投放 |
| `task4` | 操作床头柜门 |
| `task5` | 抽屉收纳 |
| `task6` | 双物体搬运 |

每次采集选新的输出目录。用 `--attempts N` 增加每个场景的尝试数，`--seed` 可覆盖示例种子。每次尝试写到 `OUTPUT/physics/<task>/attempt_*`，`actual_replay.npz` 存实际仿真状态，`rollout/` 存 50 Hz 控制序列。有回放不代表验收通过，成功样本以 `batch_attempt.json` 中的 `verified_success` 为准。

### CUDA IK

在同一个 Conda 环境安装 Warp。用 `--gpus` 指定 `nvidia-smi` 显示的物理卡号，例如 `--gpus 0,1`。不指定时自动选择一张当前可见的 GPU。

```bash
conda activate huscale
python -m pip install -r requirements-cuda-ik.txt
python -m scripts.check_runtime --for collect --ik-backend cuda --gpus 0
python collect.py --task all --ik-backend cuda --gpus 0 \
  --workers-per-gpu 2 --attempts 2 --output runs/cuda-ik
```

GPU 批量执行密集 IK 雅可比的有限差分正运动学计算。优化器、MuJoCo 仿真、SONIC 和 Tracker 推理仍走 CPU。建议从每卡两个 worker 开始，以每分钟完成的轨迹数调并发。批量采集时可先录物理轨迹，再离线渲染 RGB。

CUDA 模式会先在每张指定卡上运行真实的 Warp 内核，失败会报告 `HS_IK_CUDA`。无 GPU 时用 `--ik-backend cpu --workers 2`。尝试记录里每个完成的 IK 段都有 `gpu_jacobian_batch_count`。同一个种子下，CPU 和 CUDA 走出的接触轨迹不保证相同，大规模采集前应先在目标场景核对物理验收结果。

### 本地回放示例

以下是同一条已通过物理验收的任务 1 轨迹在两套带家具的房间里重渲染的画面。左侧是第三人称，右侧是同步头部相机 RGB，点击可放大。

[![公寓客厅内的任务 1 回放和同步头部视角](media/room-replay-apartment.webp)](media/room-replay-apartment.webp)

[![同一条任务 1 轨迹在办公室茶水间中的回放和同步头部视角](media/room-replay-break-room.webp)](media/room-replay-break-room.webp)

房间只用于离线可视化，机器人、任务物体和执行轨迹保持不变。下面的命令回放实际采集时的场景。两套房间素材均为 CC0。[公寓客厅](https://tevy.dev/models/apartment-room) · [办公室茶水间](https://tevy.dev/models/break-room) · [渲染来源记录](media/room-replay-provenance.json)

把 `actual_replay.npz` 和配套 `.mjb` 保存在同一尝试目录。以下命令接用上面任务 1 的 `runs/smoke`，无需重跑策略。

```bash
REPLAY=$(find runs/smoke/physics -name actual_replay.npz -print -quit)
python -m scripts.render_g1_replay "$REPLAY" --output runs/replay.mp4 --width 1280 --height 720

# 给已采轨迹追加 320×320 单目 RGB。
python -m scripts.augment_g1_rollout_ego_rgb_from_replay \
  --manifest runs/smoke/physics/batch_manifest.json --width 320 --height 320
```

离线 RGB 导出会原地更新 rollout NPZ 和元数据，要保留原始文件请先复制。如需刷新批次汇总，可在导出后单独运行同一入口并加 `--refresh-manifest`。这个选项只刷新元数据，不渲染图像。

渲染命令可加 `--cpu-render` 强制软件渲染，或加 `--gl egl` 要求使用 EGL。采集不加 `--ego-rgb` 时始终禁用 OpenGL。可先跑 `python -m scripts.check_runtime --for replay --cpu-render` 验证本机后端。

## Tracker 与补偿

底层 ONNX 的三路输入分别是 `actor_obs_current [1,1,99]`、`actor_obs_past [1,10,75]`、`actor_obs_future [1,10,60]`，输出 `[1,23]`。输入是运行时组装的观测，不是直接输入关节角。参考窗口含当前帧与之后九帧，覆盖 0–180 ms。请将权重、相邻配置与 ABI 文件放在一起。可用 `python collect.py --check-tracker` 核验摘要、张量形状和控制时序。权重 SHA-256 为 `fb210583679bf024a89e9085b2c4274af3c75fc2ffc27fab6ea71766c3f81e3d`。

采集使用 SONIC 生成导航，并通过物体相对的全身 IK 执行操作。只有显式授权的绑定点才允许在冻结仿真时间时按实测偏差重规划，补偿不会直接修改机器人关节状态，也不会移动物体。进入下一 SONIC 段会清零补偿，记录可在该尝试的 `*_compensation_*.json` 中查看。

许可见[仓库许可](../LICENSE-CC-BY-NC-4.0.md)、[GEAR-SONIC 模型许可](https://huggingface.co/nvidia/GEAR-SONIC/blob/7980b819ef25e35590be2e60b9354544399a072b/LICENSE)及[房间素材出处](media/room-replay-provenance.json)。
