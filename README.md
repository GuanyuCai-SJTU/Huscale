<h1 align="center">HuScale</h1>

<p align="center"><strong>Scalable Task-Level Data Generation for Humanoid Loco-Manipulation with KeypointVLA</strong></p>

<p align="center">Guanyu Cai · Zheng Cao · Quanbao Lin · Tengjie Zhu · Guanzhu Ren · Yu Zhang · Tianchen Deng · Yao Mu</p>

<p align="center"><a href="https://arxiv.org/abs/2611.36260"><strong>Paper</strong></a> &nbsp;·&nbsp; <a href="https://guanyucai-sjtu.github.io/huscale-project-page/"><strong>Project Page</strong></a> &nbsp;·&nbsp; <a href="https://guanyucai-sjtu.github.io/huscale-project-page/#demo"><strong>Demo</strong></a> &nbsp;·&nbsp; <a href="docs/release-guide.md"><strong>Release Guide</strong></a> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a></p>

| Calibrate a skill | Collect task demonstrations | Transfer to a real G1 |
| :---: | :---: | :---: |
| ![HuScale object-relative keypoint calibration illustration](docs/media/workflow-calibration.webp) | ![HuScale parallel simulation collection illustration](docs/media/workflow-simulation.webp) | ![HuScale real Unitree G1 deployment illustration](docs/media/workflow-deployment.webp) |

## Overview

How can we collect a whole humanoid task without recording a new human demonstration for each scene? HuScale breaks a task into reusable skills. Each skill specifies a small set of object-relative keypoint poses. HuScale composes these skills, executes the resulting reference with a shared whole-body tracker, and records synchronized observations and actions from rollouts that pass physical checks. [Paper](https://arxiv.org/abs/2611.36260)

The paper then uses the generated data to train **KeypointVLA**. The same six-keypoint interface connects the trained policy to the tracker, letting the system execute long-horizon tasks on a physical Unitree G1. The experiments study six simulation tasks across three VLA backbones and report a peak of **683 trajectories per hour on one RTX 4090**. These are paper results, not minimum hardware requirements or performance claims for this release. [Paper and experiments](https://arxiv.org/abs/2611.36260)

## Real-robot examples from the paper

| Green-box placement | Bedside cabinet | Pedal disposal |
| :---: | :---: | :---: |
| [![Unitree G1 places a bottle in a green box](docs/media/green-box.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) | [![Unitree G1 works at a bedside cabinet](docs/media/cabinet.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) | [![Unitree G1 interacts with a pedal-operated bin](docs/media/pedal.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) |

These are KeypointVLA zero-shot demonstrations. They illustrate the full research project. The real-robot deployment stack is not included in this repository.

## Code in this release

This repository provides bilingual Viser calibration, custom atomic-skill authoring and task composition, six simulation task examples, the verified `model_14490.onnx` tracker for inference, and MuJoCo rollout recording and local export. It does **not** include low-level tracker training, KeypointVLA architecture code or training, real-robot deployment, or pre-collected datasets.

- **[Release guide](docs/release-guide.md)** · Recommended environment, illustrated walkthroughs, and commands for the six examples.
- **[Author and compose your own skills](docs/custom-skills.md)** · Build a reusable grasp, combine it with placement, and roll out a custom task.
- **[Troubleshooting](docs/troubleshooting.md)** · Hardware checks and error codes for CPU, EGL, and Mesa.

## Citation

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

[License](LICENSE-CC-BY-NC-4.0.md)
