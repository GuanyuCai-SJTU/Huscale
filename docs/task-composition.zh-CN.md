# 任务组合与技能间导航

[项目简介](../README.zh-CN.md) · [English](task-composition.md) · [技能标定](custom-skills.zh-CN.md) · [使用手册](release-guide.zh-CN.md)

可复用的动作几何在 Viser 里标定。技能顺序、场景中的物体实例、用哪只手、只在本任务使用的绕行路线，都写在任务配方里。六个任务共用七个技能。T6 接近桌边时多一个途经点，由配方指定，左手抓瓶仍与 T5 共用同一套标定。

| 任务 | 原子技能顺序（Viser 工作区 ID） |
| --- | --- |
| T1 · 抓瓶并抬起 | `grasp_bottle_right` |
| T2 · 抓瓶并放入箱中 | `grasp_bottle_right` → `place_box_right` |
| T3 · 脚踩踏板后投放 | `grasp_bottle_right` → `pedal_disposal_right` |
| T4 · 床头柜收纳 | `grasp_bottle_right` → `bedside_stow_right` |
| T5 · 抽屉收纳 | `grasp_bottle_left` → `drawer_stow_left` |
| T6 · 双桌双瓶搬运 | `grasp_bottle_right` → `place_box_right` → `grasp_bottle_left` → `place_box_left` |

## 修改配方、审查和物理运行

在仓库根目录的 [Conda 环境](release-guide.zh-CN.md#ubuntu-安装步骤)中执行。组合器和 Viser 用同一个 `--workdir`，才能读到刚发布的标定。

```bash
python compose.py --preset task6 --workdir runs/project --init-only
python compose.py --task runs/project/recipes/task6.yaml --workdir runs/project --check
python compose.py --task runs/project/recipes/task6.yaml --workdir runs/project --output runs/task6_candidate
python collect.py --target runs/task6_candidate/generated_task.json --require-all --output runs/task6_trial
```

第一条命令后编辑 `runs/project/recipes/task6.yaml`。再次执行 `--init-only` 不会覆盖修改。`steps` 中用技能模板 YAML 的 `id`，物体名称取自 `runs/project/scenes/task6/scene.yaml`。上表列的是 Viser 选择用的工作区 ID，与模板 ID 的对应关系见[技能目录](../data/g1_task_generation/skill_catalog.json)。新建任务可以复制配方、改 `id`，并让场景路径相对于新配方仍然有效。编译器会检查前置条件，例如放置之前指定手里必须已经拿着该物体。

`--check` 输出调用顺序、模板哈希、绑定后的前置条件和效果、SONIC/IK 段顺序、手部状态及物理验收规则，不会运行仿真。导出目录含 `composition_review.json`、`generated_task.json` 和 `task.backend_project.json`，要保留其引用的场景文件。运行后查看 `physics/batch_manifest.json` 与单条的 `batch_attempt.json`，以 `verified_success` 判断物理验收，并用[本地回放](release-guide.zh-CN.md#本地回放示例)确认。直接用 `collect.py --task task6` 仍会运行发布版固定快照，验证新组合请用 `--target`。

## 衔接多段 IK 和 SONIC

配方是有序列表，不限于「一段走路接一段操作」。单个技能也可有多个 SONIC 和 IK 段，一个 IK 段内可有多个 Phase。可以用 Viser 绑定工作台的**在后面添加 SONIC 段**或**在后面添加 IK 段**编辑可复用技能。某个任务专用的路线则改配方，例如 T6 本身就有四段 SONIC 和四段 IK。

要额外插入导航，可以在 `steps` 下添加独立的 `navigate`，两段可以连续。下面只展示插入片段，坐标要按自己的场景设在可通行区域，后面要保留实际的技能调用。

```yaml
- op: navigate
  goal_world_xy_m: [-2.25, -0.05]
  facing_yaw_deg: 0
  navigation:
    speed_m_s: 0.35
- op: navigate
  goal_world_xy_m: [-2.03, -0.05]
  facing_yaw_deg: 0
  handoff_duration_s: 0.9
```

目标位置使用世界坐标 XY，单位米。到达朝向以度表示，绕世界 +Z 旋转，0° 朝 +X。途中沿路线朝向行走，最后再对准指定 yaw。独立导航不算新原子技能，不改变抓持状态，也不触发开闭手。持物时沿用上一段参考的持物上身姿态。如果只是要在**同一导航段**必经几个点，不需要独立交接，就用下面的 `via_goal_heading_xy_m`。

## 导航怎么衔接，改哪里

1. 编译时，下一技能的站位由物体相对偏移和朝向规则确定。起点沿用上一段参考终态，第一段 SONIC 则用场景初始位姿。站位和姿态已经匹配时，重复的技能接近段可能被省略。显式 `navigate` 不会被合并。
2. 物理运行时，第一段用配置的初始位姿。后续段从**正在跟踪的参考动作终点**接出，不从旧的标定起点重走。平面规划器用场景障碍物和必经点搜索路线，SONIC 再生成行走参考。规划期间不推进仿真时间，新参考通过接缝检查后平滑切换，进入 IK 时继承上一段参考与手部状态。

| 想改什么 | 修改位置 |
| --- | --- |
| 所有调用该技能的任务都要改站位或朝向 | 在 Viser 的技能工作区改 SONIC 站位和朝向，确认后发布。模板中的字段是 `root_object_relative` 及其 yaw 规则。 |
| 仅这一次绕开桌角，或减小走路速度 | 在配方的对应调用填写 `navigation.via_goal_heading_xy_m` 或 `navigation.speed_m_s`，只覆盖该技能的第一段 SONIC。途经点相对于该段目标，单位米，+X 是目标朝向前方，+Y 是左方。T6 左手抓瓶的 `[-0.45, 0.0]` 表示先从目标站位后方接近。 |
| 改到站停留或交接时间 | `navigation.terminal_hold_s` 改该调用第一段 SONIC 的到站停留，`handoff_duration_s` 改该调用生成各段的交接时长，范围为 0.8–1.5 秒。要给技能内部各段不同的时长，在 Viser 时间线或模板里分别设置。 |
| 改 SONIC 接 SONIC 的起步后退 | `navigation.departure_retreat_m` 支持 0 到 0.25 米，首段不后退。当前 IK 接 SONIC 仍使用统一的 0.20 米后退。若要改这项通用行为，在[运行时连接器](../humanoidverse/deploy_gripper/interactive_task_runtime.py)里修改 `effective_navigation_retreat_m`，再验证物理回放。 |
| 改障碍布局，或改路径算法本身 | 障碍位置与尺寸要同步改场景 MJCF 和 metadata。路线搜索和障碍膨胀从[平面路径规划器](../scripts/build_auto_route_constraints.py)和[运行时连接器](../humanoidverse/deploy_gripper/interactive_task_runtime.py)入手。行进朝向、末端站稳见[SONIC 参考生成](../scripts/generate_g1_sonic_navigation_motion.py)。 |

改完衔接段至少跑一条物理验证。编译通过只说明配方和引用自洽，不保证必经点可达或机器人能在目标位姿站稳。
