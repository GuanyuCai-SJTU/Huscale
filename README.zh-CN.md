# HuScale · Viser 标定与仿真数据采集

[English](README.md)

本仓库包含 Viser 六点标定、MuJoCo 物理采集和本地回放、RGB 导出。唯一随仓库发布的模型是已验证的底层推理权重 `models/tracker/model_14490.onnx`。不包含底层训练代码、其他权重、上层 VLA 模型或训练代码，也不包含已采集的数据和真机部署链路。

## 安装与自检

完整流程在 Linux x86-64、Python 3.11 和 Bash 上验证。IK、导航和底层推理用 CPU，视频和 RGB 导出需要可用的 MuJoCo OpenGL 后端。Windows 用户可在 WSL2 或 Linux 服务器运行，在本机浏览器打开标定界面。

```bash
git clone https://github.com/GuanyuCai-SJTU/Huscale.git
cd Huscale
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m scripts.check_runtime --for editor
python collect.py --check-tracker
```

只编辑和试解 IK 不需要下载导航权重。到站导航、物理采集和物理预览使用 NVIDIA 的 GEAR-SONIC 行走参考规划器。它不是执行动作的底层策略，需单独下载，也可用 `--planner` 指向已有文件。

```bash
mkdir -p models/sonic
curl --fail --location \
  https://huggingface.co/nvidia/GEAR-SONIC/resolve/7980b819ef25e35590be2e60b9354544399a072b/planner_sonic.onnx \
  --output models/sonic/planner_sonic.onnx
echo '39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea  models/sonic/planner_sonic.onnx' | sha256sum -c -
```

运行 `python -m scripts.check_runtime --for all` 可以分别检查标定、底层推理、物理采集、RGB、回放和预览。[硬件兼容与报错排查](docs/troubleshooting.zh-CN.md) 列出纯 CPU、GPU EGL、桌面显示、Linux 系统依赖和各错误码的处理方式。

## 在 Viser 中标定

```bash
# 全任务 IK 编排，默认打开任务 2。
python calibrate.py --task task2 --lang zh

# 对物体标定抓取和放置动作。
python calibrate.py --mode binding --task task2 --port 10089 --lang zh
```

分别在浏览器打开 `http://127.0.0.1:10088` 或 `http://127.0.0.1:10089`。页面顶部的 **Language / 语言** 可随时切换，切换不会清除草稿，也不会翻译你输入的物体名和 Phase 名。服务器上运行时可用 `ssh -L 10088:127.0.0.1:10088 user@host` 转发到本机。草稿和场景副本写在 `runs/calibration`，可用 `--workdir runs/my_calibration` 为一套新标定分开存放。

### 示例 A · 标定任务 2 的完整流程

1. 在「当前任务段」选择首段 SONIC 导航。用场景中的根坐标轴调整终点 XY 和朝向。
2. 切换到抓取 IK 段并选中预抓取 Phase。拖动「右手」关键点，再点「预览求解当前 Phase IK」。如果当前 Phase 只开手或闭手，身体姿态继承上一段，不在该 Phase 再做身体 IK。
3. 点「预览播放全部 Phase」检查参考动作。然后点「保存整个 Task 并导出物理 Rollout」。复制界面里显示的导出 JSON 路径，传给 `collect.py --target`。

如果要调整站立默认姿态，在首段 SONIC 里用「编辑 Auto Route / IK 共用默认姿态（29 个全身关节）」，再点「保存为 Auto Route / IK 共用默认姿态」。新版把具名 MuJoCo 关节角写到当前工作目录的共享姿态中，不依赖旧版动作转换器，也不会覆盖仓库里的示例模板。

### 示例 B · 标定物体坐标系下的瓶子抓取

1. 在绑定工作台选择「瓶子抓取」，选中空间动作 Phase 后拖动关键点。该位姿以瓶子坐标系保存。手的闭合时机用独立的「闭手动作」Phase 表达。
2. 点「预览当前 Phase」，确认后点「保存绑定草稿」。如果需要用本次标定更新本地模板，再点「发布 Binding / Interaction」。
3. 点「启动物理预览」，用页内滑条查看实际执行和参考。也可切换到「箱内放置」继续标定。绑定模式的预览是单个技能的接触检查，不算整任务成功，整任务验收请走示例 A 和采集入口。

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

```bash
# 六个示例任务各采一条，要求全部通过物理验收。
python collect.py --task all --workers 2 --require-all --output runs/smoke

# 使用示例 A 中导出的任务。
python collect.py --target /path/to/interactive_task_segments.json --output runs/custom

# 不重跑策略，从已录制的轨迹离线渲染 MP4。
python -m scripts.render_g1_replay \
  path/to/attempt/actual_replay.npz --output runs/replay.mp4 --width 1280 --height 720

# 给一批已有轨迹追加 320×320 单目 RGB。
python -m scripts.augment_g1_rollout_ego_rgb_from_replay \
  --manifest runs/smoke/physics/batch_manifest.json --width 320 --height 320
```

每次采集选新的输出目录。回放需要把 `actual_replay.npz` 和对应 `.mjb` 保存在同一尝试目录。离线 RGB 导出会原地更新已记录的 rollout NPZ 和元数据，若要保留未附 RGB 的原始版本，请先复制。成功样本看 `batch_attempt.json` 中的 `verified_success`，有回放不代表验收通过。

渲染命令可加 `--cpu-render` 强制软件渲染，或加 `--gl egl` 要求使用 EGL。采集不加 `--ego-rgb` 时始终禁用 OpenGL。可先跑 `python -m scripts.check_runtime --for replay --cpu-render` 验证本机后端。

底层 ONNX 的三路输入分别是 `actor_obs_current [1,1,99]`、`actor_obs_past [1,10,75]`、`actor_obs_future [1,10,60]`，输出 `[1,23]`。这些是运行时组装的观测，不是直接输入关节角。权重 SHA-256 为 `fb210583679bf024a89e9085b2c4274af3c75fc2ffc27fab6ea71766c3f81e3d`。资产与外部规划器的许可说明见英文 README。
