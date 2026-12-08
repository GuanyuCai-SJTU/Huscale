# 硬件兼容、Linux 依赖与报错排查

[English](troubleshooting.md) · [发布版使用手册](release-guide.zh-CN.md) · [项目简介](../README.zh-CN.md)

## 先检查你要做的操作

请在**实际运行 HuScale 的同一个 Python 环境、WSL 发行版或容器**内运行。自检启动有超时限制的子进程，不会安装依赖、下载模型或改动系统驱动。

```bash
python -m scripts.check_runtime --for editor
python -m scripts.check_runtime --for collect --planner /path/to/planner_sonic.onnx --output-dir runs/check
python -m scripts.check_runtime --for replay --cpu-render
python -m scripts.check_runtime --for all --json > runtime_report.json
```

| 检查项 | 实际检查内容 |
| --- | --- |
| `editor` | 导入 Viser／IK 依赖，用小模型走一步 MuJoCo 物理，不创建 GL 上下文。不需要 GPU、SONIC、显示器或 FFmpeg。正常启动另检查端口和工作区。 |
| `tracker` | 用 ONNX Runtime 的 CPU provider 真实推理一次，验证输出为有限的 `[1,23]`。`python collect.py --check-tracker` 另核验摘要、ABI 和时序。 |
| `collect` | 检查 Linux 命令、SONIC 文件哈希、CPU Tracker 和原生库。加 `--ik-backend cuda` 可在指定卡上验证 Warp 内核。不需要 OpenGL。 |
| `rgb` | 实际渲染并读回一帧测试 RGB。只导无损 NPZ 时不要求 FFmpeg。 |
| `replay` | 测试真实 RGB 帧，再用 `libx264` 编码一帧 MP4。 |
| `preview` | 检查物理链路。如果缺显示后端或编码器，只给警告，仍可保留状态回放。 |

有检查项不可用时退出码为 **2**。`--for all` 返回 2 不表示整个项目不可用，请分别看 `editor`、`collect` 等状态。`python calibrate.py --doctor` 是完整 JSON 自检的快捷入口。

## 按硬件选择运行方式

**物理仿真和 ONNX 推理在 CPU 上运行。** CUDA 批量 IK 和 EGL 渲染是两条独立的 GPU 路径。渲染自检会报告实际的 `GL_RENDERER`。

| 环境 | 建议用法 |
| --- | --- |
| 无 GPU，甚至没有 OpenGL | `python collect.py --task task1 --require-all --output runs/physics_only`。不加 `--ego-rgb` 就关闭 GL，先采轨迹，再用本机软件渲染，或传到另一台机器渲染。 |
| 有 GPU 的无桌面服务器 | 渲染命令可加 `--gl egl`。没指定时 `auto` 会先验证 EGL，再尝试软件后端。 |
| 强制 CPU 渲染 | 在线采集 `--ego-rgb --cpu-render`，或在 MP4／离线 RGB 导出加 `--cpu-render`。先试 OSMesa，再试 Mesa 软件 EGL，并拒绝使用硬件 renderer。Viser 启动可用 `--preview-gl osmesa` 或 `--preview-gl egl-software`。 |
| Linux 桌面 | 有可用的 X11／Wayland 会话时可用 `--gl glfw`。普通 SSH 终端不等于桌面会话。 |
| 原生 Windows 或 macOS | 可单独运行 `--for editor`、`--for replay` 检查本地依赖和渲染。完整物理采集依赖 Linux/Bash，请在 Linux、WSL2 或远端 Linux 主机运行。 |

`--gl` 优先于环境变量。显式指定的后端失败时不会换成别的后端。`MUJOCO_EGL_DEVICE_ID` 是 **EGL 的设备序号**，不保证等于 CUDA 或 `nvidia-smi` 的编号。未限定设备的 `auto` 才会尝试其它后端。物理预览默认尽量保留状态回放；若 MP4 必须成功，独立预览入口 `scripts.run_g1_interaction_binding_physics_preview` 可加 `--require-video`。只想保留回放可加 `--no-video`，不探测 OpenGL。

```bash
python collect.py --task task1 --output runs/cpu_only
python -m scripts.augment_g1_rollout_ego_rgb_from_replay \
  --manifest runs/cpu_only/physics/batch_manifest.json --cpu-render

MUJOCO_EGL_DEVICE_ID=0 python -m scripts.render_g1_replay \
  path/to/attempt/actual_replay.npz --gl egl --output runs/replay.mp4
```

## 按错误码处理

| 报错 | 对应处理 |
| --- | --- |
| `HS_PY_VERSION`、`HS_PY_PACKAGE` | 激活 `huscale` Conda 环境，按[安装步骤](release-guide.zh-CN.md#ubuntu-安装步骤)先装 CPU PyTorch，再装 `requirements.txt`。对照报告的 `executable` 确认使用了同一个 Python。 |
| `HS_NATIVE_IMPORT` 或 `lib*.so` 缺失 | 看 `detail` 点名的库。Debian／Ubuntu 常见对应项有 `libgomp1`、`libgl1` 和 `libegl1`。如果是 `GLIBC`／`GLIBCXX` 版本不匹配，应换兼容的发行版或环境，不要手工覆盖系统库。原生进程崩溃时也要查 wheel 的架构和 CPU 指令集。 |
| `HS_PLATFORM`、`HS_SHELL` | 用 Linux 跑物理采集和预览。根据报告补 shell 工具。Debian／Ubuntu 下 `flock` 来自 `util-linux`，`tee`／`mktemp` 来自 `coreutils`，另需 `bash` 和 `mawk` 或 `gawk`。容器中也要在 `PATH` 可见。 |
| `HS_ORT_CPU`、`HS_TRACKER` | 使用发布要求的 CPU `onnxruntime`，不要在同一环境混装 GPU 版和 CPU 版。执行 `python collect.py --check-tracker`，必要时从同一个提交恢复 ONNX、相邻配置和 ABI 文件。 |
| `HS_IK_CUDA` | 激活 HuScale 的 Conda 环境并安装 `requirements-cuda-ik.txt`。确认选中的物理卡号在当前任务内可见，且 NVIDIA 驱动能运行 Warp 内核。如果提示内核缓存不可写，把 `WARP_CACHE_PATH` 指向可写目录。可用 `--for collect --ik-backend cuda` 复查，或用 `--ik-backend cpu` 走 CPU。 |
| `HS_PLANNER_MISSING`、`HS_PLANNER_HASH` | [下载并校验固定版本的 SONIC 规划器](release-guide.zh-CN.md#补充导航规划器并自检)。放在其他位置时，运行 `calibrate.py`、`collect.py` 或自检时用 `--planner` 指定。独立的绑定物理预览入口读取 `G1_SONIC_PLANNER_PATH`。不安装规划器也能打开 Viser 标定和预览 IK。 |
| `HS_RENDER_OPTION` | 清理旧的 `MUJOCO_GL`／`HUSCALE_RENDER_BACKEND`，或显式加 `--gl auto`、`egl`、`osmesa`、`egl-software` 或 `glfw`。`--cpu-render` 不要与 `egl`／`glfw` 同时使用。 |
| `HS_RENDER_BACKEND`，EGL 初始化失败或设备无效 | 在目标容器内跑诊断，核对 GPU 驱动和 EGL/OpenGL 库，清理无效 `MUJOCO_EGL_DEVICE_ID`。NVIDIA 容器即使能用 CUDA，也可能未挂载 graphics 库，启动时需包含 `graphics` capability。无 GPU 图形支持可换 `--cpu-render` 或先不采 RGB。 |
| `HS_RENDER_BACKEND`，OSMesa／Mesa 软件渲染失败 | Debian／Ubuntu 中 OSMesa 对应 `libosmesa6`，Mesa 软件 EGL 检查 `libegl1`、`libegl-mesa0` 和 `libgl1-mesa-dri`。分别用 `--for replay --gl osmesa` 或 `--gl egl-software` 验证。`glGetError` 出现在 `NoneType` 上通常是 OSMesa 运行库不可用。 |
| `HS_RENDER_BACKEND`，GLFW 找不到显示 | 只在具备有效显示和访问权限的桌面环境用 GLFW。无桌面请用 EGL 或软件渲染，手工填一个 `DISPLAY` 不会创建显示服务。 |
| `HS_FFMPEG` | 安装 `imageio-ffmpeg`，确认其可执行文件能运行且带 `libx264`。取消错误的 `IMAGEIO_FFMPEG_EXE`，或指向可用系统版本。不导 MP4 时，纯物理和无损 RGB NPZ 不依赖 FFmpeg。 |
| `HS_PORT`、`HS_OUTPUT` | 换 Viser 端口或新的可写输出位置。检查用户配额、挂载权限和剩余空间。采集不会覆盖已存在的目录。 |
| 启动 Viser 时的 `HS_INPUT` | 核对技能 ID 和工作区目录中的场景、模板、绑定路径。用 `python calibrate.py --init-only` 列出内置技能 ID。修正本地工作区后即可重开。 |
| 渲染时的 `HS_INPUT`、`HS_REPLAY` | 保持 `actual_replay.npz` 和配套 `.mjb` 在一起，用采集时相同的 MuJoCo 版本。移动数据后修正 manifest 中的路径。若已有状态但没导出 MP4，可在 Viser 播放或单独重渲染。 |
| `HS_PREVIEW_RUN`、`HS_COLLECT_RUN` | 查 `physics_preview.log`、`batch_manifest.json` 及各尝试日志。若程序正常结束但抓取或接触验收不通过，应看物理执行，不要当作硬件故障。 |
| `HS_COMPOSE` | 检查场景路径、对象名、已发布的绑定 ID 和技能前置条件。详见[任务组合指南](task-composition.zh-CN.md)。 |

预检只验证小尺寸渲染和一帧编码，不保证任意分辨率或并发数都能运行。高分辨率失败时，用单 worker 或更低分辨率复核，必要时把物理采集和渲染分开。参见 [MuJoCo 渲染文档](https://mujoco.readthedocs.io/en/latest/programming/rendering.html) 和 [NVIDIA 容器图形能力说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html#driver-capabilities)。

## 复现测试

`python tests/test_release_docs.py` 不用联网，检查仓库内链接、章节跳转和中英文命令是否对齐。`python tests/test_runtime.py` 不需要 GPU，检查依赖与后端回退。`python tests/smoke_viser.py` 在配好依赖的 Linux 上检查两个标定面板。验证完整流程可先[采一条任务 1](release-guide.zh-CN.md#物理采集示例)，再[离线渲染](release-guide.zh-CN.md#本地回放示例)。

本版在 Ubuntu 24.04 x86-64、Python 3.11 上完成回归。NVIDIA EGL、Mesa 软件 EGL 和 OSMesa 都从真实轨迹导出了 MP4。同一主机上，纯 CPU 配置分别通过无 GL 采集和 320×320 RGB 采集。无显示时的物理预览虽然没有视频，仍保存了状态回放。这些测试未覆盖原生 Windows/macOS/ARM 图形环境，也未实测 AMD/Intel 硬件加速。
