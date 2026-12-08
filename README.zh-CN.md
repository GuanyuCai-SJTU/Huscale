<h1 align="center">HuScale</h1>

<p align="center"><strong>面向人形机器人移动操作的可扩展任务级数据生成与 KeypointVLA</strong></p>

<p align="center">Guanyu Cai · Zheng Cao · Quanbao Lin · Tengjie Zhu · Guanzhu Ren · Yu Zhang · Tianchen Deng · Yao Mu</p>

<p align="center"><a href="https://arxiv.org/abs/2611.36260"><strong>论文</strong></a> &nbsp;·&nbsp; <a href="https://guanyucai-sjtu.github.io/huscale-project-page/"><strong>项目主页</strong></a> &nbsp;·&nbsp; <a href="https://guanyucai-sjtu.github.io/huscale-project-page/#demo"><strong>演示视频</strong></a> &nbsp;·&nbsp; <a href="docs/release-guide.zh-CN.md"><strong>发布版使用手册</strong></a> &nbsp;·&nbsp; <a href="README.md">English</a></p>

| 标定原子技能 | 采集任务级示范 | 迁移到真实 G1 |
| :---: | :---: | :---: |
| ![HuScale 以物体为参照标定关键点的示意图](docs/media/workflow-calibration.webp) | ![HuScale 在多个仿真场景中并行采集的示意图](docs/media/workflow-simulation.webp) | ![HuScale 在真实 Unitree G1 上执行任务的示意图](docs/media/workflow-deployment.webp) |

## 项目简介

如果场景变了，能不能不重新录一遍人类示范，也采出完整的人形机器人任务？HuScale 把长程任务拆成可复用的原子技能，用相对于物体的关键点位姿描述每个技能。组合得到的全身参考动作由同一个 tracker 执行，物理验收通过后保存同步的视觉观测和动作。 [论文](https://arxiv.org/abs/2611.36260)

论文进一步用这些仿真数据训练 **KeypointVLA**。上层策略和全身 tracker 共用六点接口，将学习到的长程任务迁移到真实 Unitree G1。论文比较了六个仿真任务上的三种 VLA backbone，并报告单张 RTX 4090 峰值 **683 条轨迹/小时**。这是论文实验结果，不是本发布版的硬件门槛或速度承诺。 [论文与实验结果](https://arxiv.org/abs/2611.36260)

## 论文中的几个真机任务

| 绿箱放置 | 床头柜操作 | 踩踏板投放 |
| :---: | :---: | :---: |
| [![真实 G1 将瓶子放入绿箱](docs/media/green-box.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) | [![真实 G1 操作床头柜](docs/media/cabinet.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) | [![真实 G1 操作脚踏式垃圾桶](docs/media/pedal.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) |

上图是 KeypointVLA 的零样本真机演示，用来介绍完整研究项目。真机部署链路不包含在本仓库中。

## 本仓库提供什么

本次发布包含双语 Viser 标定、自定义原子技能与任务组合、六个仿真任务示例、已验证的 `model_14490.onnx` 推理权重，以及 MuJoCo 物理采集和本地导出。不包含底层 tracker 训练、KeypointVLA 架构代码或训练代码、真机部署代码和已采集的数据集。

- **[发布版使用手册](docs/release-guide.zh-CN.md)** · 推荐环境、界面配图和六任务操作示例。
- **[自定义原子技能与任务组合](docs/custom-skills.zh-CN.md)** · 标定一个可复用抓取，把它与放置组合，再采集一个自定义任务。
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

[许可](LICENSE-CC-BY-NC-4.0.md)
