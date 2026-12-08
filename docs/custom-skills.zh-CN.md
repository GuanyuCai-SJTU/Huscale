# 标定与自定义原子技能

[项目简介](../README.zh-CN.md) · [发布版使用手册](release-guide.zh-CN.md) · [Viser 按钮速查](viser-controls.zh-CN.md) · [任务组合](task-composition.zh-CN.md) · [English](custom-skills.md)

HuScale 把**技能怎么做**和**任务在哪做、先做什么**分开。技能 YAML 保存导航、Phase、开闭手动作、前置条件和效果，绑定 JSON 保存相对物体的关键点位姿，任务 YAML 则指定场景和技能调用顺序。先按[发布版手册](release-guide.zh-CN.md#推荐环境)配好 Conda 环境。

## 标定内置的七个技能之一

```bash
python calibrate.py --workdir runs/project --skill grasp_bottle_right --lang zh
```

打开 `http://127.0.0.1:10088`，在**工作区切换**选择技能。各任务所用的技能见[组合表](task-composition.zh-CN.md)。在 IK 空间 Phase 拖动关键点调整相对物体的位姿。明确的开闭手动作用独立 Phase。在 SONIC 段用根坐标轴和**朝向规则**调整可复用的接近站位。

- **预览当前 Phase**用来检查参考能否求解。**启动物理预览**用当前草稿做独立的 MuJoCo 试跑，可以**载入最近回放**检查接触与开闭手时序。单独预览放置技能不能验证之前的抓取和运输路径。
- **保存绑定草稿**写到 `runs/project/skills/interactions/authoring/`。**发布 Binding / Interaction** 写入 `runs/project/skills/interactions/` 下的本地模板和 `runs/project/skills/bindings.json`。工作区目录是 `runs/project/skills/catalog.json`。发布后的 Phase 和分段将在下次组合时被调用方共享，已经导出的任务和六个固定示例不会被改写。

## 1. 创建独立的标定工作区

下面的抓取示例会新建一个有独立 ID 的技能。

在仓库根目录运行下面的命令。它从已有抓取复制起步几何，给新技能分配独立 ID 和绑定 ID。修改它不会覆盖仓库附带的抓取或六个示例任务。

```bash
python calibrate.py --mode binding --init-only \
  --workdir runs/my_skills --new-grasp-id my_bottle_grasp

W=runs/my_skills/binding/task2
python calibrate.py --mode binding --lang zh --port 10089 --workdir runs/my_skills \
  --workspace-catalog "$W/binding_workspaces.json" \
  --binding-library "$W/global_object_keypoint_bindings_g1.json"
```

打开 `http://127.0.0.1:10089`。选择「自定义瓶子抓取」，进入 IK 段里的空间动作 Phase，拖动相对瓶子的关键点。需要改变手爪状态时，单独用「闭手动作」或「开手动作」Phase。点「预览当前 Phase」并「保存绑定草稿」。确认后点「发布 Binding / Interaction」，把位姿和 Phase 序列写入工作区的技能 YAML 和绑定 JSON。**只保存草稿不会更新任务组合读取的模板。**

「启动物理预览」可检查单个技能的接触。对需要持物的放置预览，手可能只是空载闭合。抓取到放置的交接要通过完整任务 rollout 验证。发布几何不等于通过验收，也不会自动把 `needs_authoring` 改成 `ready`。

## 2. 组合抓取、导航和放置

命令会生成 `$W/my_task.yaml`，其中的两个调用如下。放置技能自带一段导航，机器人会持瓶走到目标箱。编译器会检查放置前指定的手是否正握着 `pantene_bottle`。

```yaml
schema: g1_semantic_task_v1
id: custom_bottle_pick_place
scene_instance: binding_scene.yaml
steps:
  - op: grasp
    object: pantene_bottle
    hand: right
    template: my_bottle_grasp
  - op: place_in
    object: pantene_bottle
    target: task2_open_box
    hand: right
    template: container_place_in_right
```

```bash
W=runs/my_skills/binding/task2
python compose.py --task "$W/my_task.yaml" \
  --interactions "$W/interactions" \
  --bindings "$W/global_object_keypoint_bindings_g1.json" \
  --output runs/my_composed_task
```

`compose.py` 会输出 `generated_task.json`、配套的 `task.backend_project.json` 和段落摘要。保留引用到的场景 XML、网格和元数据。重新发布技能后，选一个新输出目录重新编译。

## 3. 采一条并验收完整任务

按[发布版手册](release-guide.zh-CN.md#补充导航规划器并自检)下载外部 SONIC 规划器。先单条验证，再增加尝试量或并发。

```bash
python collect.py --target runs/my_composed_task/generated_task.json \
  --seed 438000001 --output runs/my_composed_rollouts
```

查看 `physics/batch_manifest.json` 和尝试目录下的 `batch_attempt.json`。保存了回放只表示记录到了轨迹，**物理验收以 `verified_success` 为准**。如果有任何未通过或未验证的试验就应该退出失败，加 `--require-all`。量产前可用[本地回放命令](release-guide.zh-CN.md#本地回放示例)检查完整动作。

## 接入自己的物体和场景

1. 以生成的 `binding_scene.yaml` 为例，填写 `g1_scene_instance_v1` 的机器人初始姿态、场景物体名、MuJoCo body、类别和允许的交互方式。配上兼容的 G1 MJCF 和场景元数据，可对照[仓库中的 Task 2](../tasks/task2/)。自定义标定建议用绝对资产路径。组合器也支持相对路径，`scene_instance` 相对任务 YAML，`base_scene` 下的两个路径相对场景 YAML。
2. 在 `interactions/` 添加 `g1_interaction_template_v1` 文件，用现有抓取和放置作为结构参考。每个技能用唯一 ID，按动作维护 `preconditions`、`effects` 和 `success`。绑定文件放在自己的工作区。上面的抓取复制入口会分配独立 ID，直接手工复制 YAML 而不换绑定 ID 时，修改共享位姿会影响其他引用者。
3. 在 `g1_interaction_binding_workspace_catalog_v1` 增加一项，填写 `id`、`label`、`scene_instance`、`interaction_template`、`object` 和 `object_argument`。其中 `object` 填场景物体名。标定抓取时 `object_argument` 填 `object`，给放置示例标定目标时填 `target`。再用上面的两个 `calibrate.py` 参数打开这个工作区。
4. 在任务 `steps` 里引用新模板 ID。放置验收需要场景元数据中的物体 `local_bounds` 和目的容器 `containment`。如果几何缺失，应回看轨迹并补齐元数据，不能把未验证结果计为成功。

`HS_COMPOSE` 会显示底层 schema 或编译错误。这个入口组合显式的任务步骤，不会从一句自然语言自动生成任务或自创符号操作。可运行 `python tests/smoke_custom_skills.py` 验证独立绑定 ID、任务导出及「未抓先放」的顺序错误，无需下载 SONIC。
