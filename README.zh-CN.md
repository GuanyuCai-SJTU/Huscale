<h1 align="center">HuScale</h1>

<p align="center"><strong>面向人形机器人移动操作的可扩展任务级数据生成与 KeypointVLA</strong></p>

<p align="center">Guanyu Cai · Zheng Cao · Quanbao Lin · Tengjie Zhu · Guanzhu Ren · Yu Zhang · Tianchen Deng · Yao Mu</p>

<p align="center"><a href="https://arxiv.org/abs/2611.36260"><strong>论文</strong></a> &nbsp;·&nbsp; <a href="https://guanyucai-sjtu.github.io/huscale-project-page/"><strong>项目主页</strong></a> &nbsp;·&nbsp; <a href="https://guanyucai-sjtu.github.io/huscale-project-page/#demo"><strong>演示视频</strong></a> &nbsp;·&nbsp; <a href="docs/release-guide.zh-CN.md"><strong>发布版使用手册</strong></a> &nbsp;·&nbsp; <a href="README.md">English</a></p>

<p align="center"><a href="docs/media/huscale-teaser.webp"><img src="docs/media/huscale-teaser.webp" width="100%" alt="HuScale 论文完整总览图，展示人工与 GPT6 Astra 标定、仿真与真机的脚踏投放任务、交互式生成、并行采集与 KeypointVLA 零样本部署"></a></p>

*图 1. HuScale 论文完整总览图。*

## 项目简介

如果场景变了，能不能不重新录一遍人类示范，也采出完整的人形机器人任务？HuScale 把长程任务拆成可复用的原子技能，用相对于物体的关键点位姿描述每个技能。组合得到的全身参考动作由同一个 tracker 执行，物理验收通过后保存同步的视觉观测和动作。 [论文](https://arxiv.org/abs/2611.36260)

论文进一步用这些仿真数据训练 **KeypointVLA**。上层策略和全身 tracker 共用六点接口，将学习到的长程任务迁移到真实 Unitree G1。论文在六个仿真任务上比较了三种 VLA backbone，并报告 HuScale 在单张 RTX 4090 上每小时最多可生成 **683 条轨迹**。 [论文与实验结果](https://arxiv.org/abs/2611.36260)

## 论文中的几个真机任务

| 绿箱放置 | 床头柜操作 | 踩踏板投放 |
| :---: | :---: | :---: |
| [![真实 G1 将瓶子放入绿箱](docs/media/green-box.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) | [![真实 G1 操作床头柜](docs/media/cabinet.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) | [![真实 G1 操作脚踏式垃圾桶](docs/media/pedal.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) |

## 开源进度

- [x] [七个原子技能的双语 Viser 标定](docs/release-guide.zh-CN.md#在-viser-中标定)
- [x] [六个可修改任务配方与自定义 SONIC/IK 组合](docs/task-composition.zh-CN.md)
- [x] [全身 Tracker 推理权重（`model_14490.onnx`）](models/tracker/model_14490.onnx)
- [x] [MuJoCo 物理数据采集](docs/release-guide.zh-CN.md#物理采集示例)
- [x] [CUDA 批量 IK 与多卡并行采集](docs/release-guide.zh-CN.md#cuda-ik)
- [x] [MuJoCo 本地渲染与导出](docs/release-guide.zh-CN.md#本地回放示例)
- [ ] 全身 Tracker 训练
- [ ] GPT6 Astra 标定流程
- [ ] Isaac Sim 视觉增强
- [ ] 仿真任务数据集
- [ ] KeypointVLA 架构与训练
- [ ] 真机部署

## 使用文档

- **[发布版使用手册](docs/release-guide.zh-CN.md)** · 推荐环境、界面配图和六任务操作示例。
- **[Viser 按钮与控件速查](docs/viser-controls.zh-CN.md)** · 任务编排器和绑定工作台中各按钮的用途。
- **[标定与自定义原子技能](docs/custom-skills.zh-CN.md)** · 打开七技能工作区，或新建可复用的技能。
- **[任务组合与导航衔接](docs/task-composition.zh-CN.md)** · 修改配方、审查分段，再进行物理验收。
- **[硬件兼容与报错排查](docs/troubleshooting.zh-CN.md)** · CPU、GPU EGL 和 Mesa 自检及错误码。

## 引用

```bibtex
@misc{cai2026huscalescalabletaskleveldata,
  title         = {HuScale: Scalable Task-Level Data Generation for Humanoid Loco-Manipulation with KeypointVLA},
  author        = {Guanyu Cai and Zheng Cao and Quanbao Lin and Tengjie Zhu and Guanzhu Ren and Yu Zhang and Tianchen Deng and Yao Mu},
  year          = {2026},
  eprint        = {2611.36260},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.36260}
}
```

[HuScale 许可](LICENSE-CC-BY-NC-4.0.md) · [第三方声明](THIRD_PARTY_NOTICES.md)
