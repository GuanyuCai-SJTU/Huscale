<h1 align="center">HuScale</h1>

<p align="center"><strong>Scalable Task-Level Data Generation for Humanoid Loco-Manipulation with KeypointVLA</strong></p>

<p align="center">Guanyu Cai · Zheng Cao · Quanbao Lin · Tengjie Zhu · Guanzhu Ren · Yu Zhang · Tianchen Deng · Yao Mu</p>

<p align="center"><a href="https://arxiv.org/abs/2611.36260"><strong>Paper</strong></a> &nbsp;·&nbsp; <a href="https://guanyucai-sjtu.github.io/huscale-project-page/"><strong>Project Page</strong></a> &nbsp;·&nbsp; <a href="https://guanyucai-sjtu.github.io/huscale-project-page/#demo"><strong>Demo</strong></a> &nbsp;·&nbsp; <a href="docs/release-guide.md"><strong>Release Guide</strong></a> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a></p>

<p align="center"><a href="docs/media/huscale-teaser.webp"><img src="docs/media/huscale-teaser.webp" width="100%" alt="Full HuScale paper teaser showing human and GPT6 Astra calibration, simulated and real pedal disposal, interactive generation, parallel collection, and zero-shot KeypointVLA deployment"></a></p>

*Figure 1. The full HuScale teaser from the paper.*

## Overview

How can we collect a whole humanoid task without recording a new human demonstration for each scene? HuScale breaks a task into reusable skills. Each skill specifies a small set of object-relative keypoint poses. HuScale composes these skills, executes the resulting reference with a shared whole-body tracker, and records synchronized observations and actions from rollouts that pass physical checks. [Paper](https://arxiv.org/abs/2611.36260)

The paper then uses the generated data to train **KeypointVLA**. The same six-keypoint interface connects the trained policy to the tracker for long-horizon tasks on a physical Unitree G1. The paper evaluates three VLA backbones across six tasks and reports a peak collection rate of **683 trajectories per hour on one RTX 4090**. [Paper and experiments](https://arxiv.org/abs/2611.36260)

## Real-robot examples from the paper

| Green-box placement | Bedside cabinet | Pedal disposal |
| :---: | :---: | :---: |
| [![Unitree G1 places a bottle in a green box](docs/media/green-box.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) | [![Unitree G1 works at a bedside cabinet](docs/media/cabinet.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) | [![Unitree G1 interacts with a pedal-operated bin](docs/media/pedal.webp)](https://guanyucai-sjtu.github.io/huscale-project-page/#zero-shot) |

## Open-source roadmap

- [x] [Bilingual Viser calibration for seven atomic skills](docs/release-guide.md#calibrate-in-viser)
- [x] [Six editable task recipes and custom SONIC/IK composition](docs/task-composition.md)
- [x] [Whole-body tracker inference weights (`model_14490.onnx`)](models/tracker/model_14490.onnx)
- [x] [MuJoCo physics-based data collection](docs/release-guide.md#collect-episodes)
- [x] [Parallel collection with CUDA-batched IK](docs/release-guide.md#parallel-collection-with-cuda-ik)
- [x] [Local MuJoCo rendering and export](docs/release-guide.md#render-and-export-in-local-mujoco)
- [ ] Whole-body tracker training
- [ ] GPT6 Astra calibration pipeline
- [ ] Isaac Sim visual augmentation
- [ ] Generated task datasets
- [ ] KeypointVLA architecture and training
- [ ] Real-robot deployment

## Documentation

- **[Release guide](docs/release-guide.md)** · Recommended environment, illustrated walkthroughs, and commands for the six examples.
- **[Viser controls reference](docs/viser-controls.md)** · What each button does in the task planner and binding workbench.
- **[Calibrate and author atomic skills](docs/custom-skills.md)** · Open the seven-skill workspace or create a new reusable skill.
- **[Compose tasks and connect navigation](docs/task-composition.md)** · Edit a recipe, review its segments, and run physical acceptance.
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

[HuScale license](LICENSE-CC-BY-NC-4.0.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
