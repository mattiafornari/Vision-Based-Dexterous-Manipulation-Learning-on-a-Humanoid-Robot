# Vision-Based Dexterous Manipulation Learning on a Humanoid Robot

**MSc thesis project in Computer Engineering (Physical AI) — Università degli Studi di Brescia, 2026**

Teacher–student learning of a vision-conditioned, unimanual pick-and-place skill for a **Unitree G1 EDU U6** humanoid with an **Inspire RH56DFTP** dexterous hand, trained in **NVIDIA Isaac Lab** and designed for edge deployment on a **Jetson Orin NX**.

![License: Proprietary](https://img.shields.io/badge/license-proprietary%20(all%20rights%20reserved)-red)
![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.3.2-76b900)
![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.1.0-76b900)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![LeRobot](https://img.shields.io/badge/LeRobot-%E2%89%A50.5-FFD21E?logo=huggingface&logoColor=black)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Status](https://img.shields.io/badge/status-research%20snapshot-lightgrey)

> **Read this first**
>
> - **AI-assisted code.** Most of the source code in this repository was generated with [Claude](https://www.anthropic.com/claude) (Anthropic) and then supervised, reviewed, debugged and validated by the author through simulation experiments. Research design, experimental protocol, hardware work and all result interpretation are the author's.
> - **Comments may be outdated.** Inline comments (`#`) and docstrings (`"""..."""`) in the Python files were written during rapid iteration and **may not reflect the final code** (renamed modules, superseded design decisions, earlier hyperparameters). The code and the evaluation artifacts are the source of truth, not the comments.
> - **Private, all rights reserved.** This repository is shared for evaluation only. See [License](#license) and [Repository access](#repository-access).
> - **Research snapshot, not a turnkey package.** See [Reproducibility status](#reproducibility-status).

---

## Contents

1. [Overview](#overview)
2. [Key results](#key-results)
3. [Approach](#approach)
4. [Task, hardware and interfaces](#task-hardware-and-interfaces)
5. [Repository structure](#repository-structure)
6. [Reproducibility status](#reproducibility-status)
7. [Limitations and honest caveats](#limitations-and-honest-caveats)
8. [Exploratory work](#exploratory-work)
9. [AI-assisted development disclosure](#ai-assisted-development-disclosure)
10. [References](#references)
11. [Third-party software and acknowledgments](#third-party-software-and-acknowledgments)
12. [License](#license)
13. [Repository access](#repository-access)

---

## Overview

Learning dexterous manipulation directly from pixels, or by reinforcement learning on a physical humanoid, is sample-inefficient and risky for the hardware. This project follows the teacher–student recipe used in recent humanoid work ([VIRAL](https://arxiv.org/abs/2511.15200), [AGILE](https://arxiv.org/abs/2603.20147)):

1. A **teacher** policy is trained with PPO in simulation using **privileged state** (exact object pose).
2. A **student** policy is trained to reproduce the teacher using only what the real robot can sense: a **head-mounted RGB camera (Intel RealSense D435i) together with proprioception** (arm and hand joint state, fingertip forces, previous action, end-effector pose). The student never receives the object pose; vision has to replace it.
3. Two student learning algorithms are compared on the same task: **online distillation (DAgger + behavior cloning)** and **offline imitation with ACT** (Action Chunking with Transformers).

The motivation is a feasibility study for humanoid robots that **assist** workers on repetitive or hazardous tasks (collaborative rather than substitutive).

**Task.** Unimanual (left arm + hand) pick-and-place on a fixed-base upper body: grasp a ~200 g open-top box (95 × 95 × 53 mm) from a desk and release it into a cardboard container.

## Key results

All numbers below are **closed-loop success rates in simulation** (Isaac Lab); no real-robot success rate is reported (see [Limitations](#limitations-and-honest-caveats)). Mean ± std over seeds.

**Teacher (privileged state), 5 seeds × 320 episodes**

| Evaluation scenario | Success rate |
|---|---|
| Cold start (RSI off, nominal) | 99.81 ± 0.25 % |
| Object-pose jitter (RSI off) | 99.44 ± 0.12 % |
| **Full domain randomization, RSI off (headline, VIRAL-comparable)** | **97.13 ± 1.03 %** |

**Students (vision + proprioception), 3 seeds × 320 episodes**

| Student | Training data / regime | Success rate |
|---|---|---|
| **ACT + frozen DINOv3 ConvNeXt-T** (chunk size 10) | Offline, 500 teacher episodes (domain-randomized, RSI off) | **96.77 ± 1.21 %** |
| DAgger + BC + frozen DINOv3 ConvNeXt-T | Online distillation, **stopped at ~18 % of the planned budget** (iter 3,634 / 20,000, compute budget exhausted) | 0 % (reaches contact 76.7 %, thumb grasp 31.1 %, never lifts) |

How to read this: the DAgger/BC student was truncated before the grasp-to-lift stage was learned, so its 0 % reflects an **unfinished training run, not a verdict on online distillation**. The two student tracks are also **not a controlled, equal-footing comparison** (different data pipelines, asymmetric tuning budgets); they are reported side by side on shared metrics only.

**ACT visual-backbone ablation** (offline validation, all four candidates at batch size 128 after a batch-size confound-control rerun; lower is better)

| Backbone | Trainable visual pathway | Val. error | MAE | Action-rate RMS (smoothness) |
|---|---|---|---|---|
| ResNet-18, **fine-tuned** (LeRobot default) | Whole backbone | 0.259 | 0.097 | 0.189 |
| ResNet-18, **frozen** | None | 0.284 | 0.098 | 0.182 |
| **DINOv3 ConvNeXt-T, frozen** (selected) | 1×1 channel adapter only (768→512) | 0.260 | 0.095 | **0.176** |
| DINOv3 ConvNeXt-T, **LoRA fine-tuned** | LoRA adapters on the pointwise convs | 0.276 | 0.098 | 0.179 |

The frozen DINOv3 backbone is statistically tied with the fine-tuned ResNet-18 on error but smoother, and has no trainable parameters in the visual pathway, which limits overfitting to rendering artifacts when training on only 500 synthetic episodes. LoRA ranked third once the batch-size confound was controlled (0.265 at batch 64 → 0.276 at batch 128). This is an offline comparison, not a closed-loop one, and see the [normalization caveat](#limitations-and-honest-caveats) below.

**Hand system identification on real hardware** (Inspire RH56DFTP, CMA-ES; joint-position tracking RMSE in degrees, mean over 0.25–3 Hz sinusoidal sweeps)

| Joint | Before | After | Reduction |
|---|---|---|---|
| Little finger | 10.2° | 5.5° | 46 % |
| Ring finger | 10.3° | 5.7° | 45 % |
| Middle finger | 10.6° | 5.7° | 47 % |
| Index finger | 10.3° | 5.8° | 43 % |
| Thumb bend | 8.6° | 2.4° | 72 % |
| Thumb rotation | 5.9° | 2.8° | 53 % |

"Before" uses the midpoint of the search bounds, "after" the identified gains, both simulated on the same recorded real sweeps. Method details are in [Approach](#approach).

Raw evaluation artifacts (per-seed JSON, logs, plots) are in [`tasks/teacher_eval/`](tasks/teacher_eval), [`tasks/student_eval_dagger_bc/`](tasks/student_eval_dagger_bc) and [`tasks/brief_eval_student_act/act_final_rollout/`](tasks/brief_eval_student_act/act_final_rollout).

## Approach

```mermaid
flowchart LR
    subgraph S1["1 · Teacher (simulation, privileged state)"]
        D["Scripted Diff-IK seed demos"] --> R["RSI buffer"]
        R --> T["PPO teacher<br/>asymmetric actor-critic<br/>9-D action"]
    end

    subgraph S2["2 · Students (RGB + proprioception)"]
        T -- "online, DAgger / BC" --> A["Student A<br/>DINOv3 frozen + MLP head"]
        T -- "teacher rollouts → LeRobotDataset" --> B["Student B<br/>ACT + DINOv3 frozen"]
    end

    subgraph S3["3 · Evaluation and deployment path"]
        A --> E["Closed-loop sim eval<br/>multi-seed, per-phase metrics"]
        B --> E
        B --> X["ONNX export → TensorRT FP16<br/>Jetson Orin NX, 50 Hz target"]
        X --> G["Safety filter → Unitree LowCmd<br/>(sketch)"]
    end
```

**Teacher.** PPO (RSL-RL fork shipped with WBC-AGILE) with an asymmetric actor-critic: the actor sees noisy privileged state, the critic sees clean state. A gated dense reward and **synthetic Reference State Initialization (RSI)** seeded from scripted Differential-IK demonstrations make the sparse, contact-rich task learnable; the reward and RSI design follow the VIRAL findings. Two reward variants (complex gated vs. simplified) were trained on two seeds each, and the four teachers were compared a posteriori.

**Student A — DAgger/BC.** Frozen **DINOv3 ConvNeXt-Tiny** (fp16, 768-d embedding) for the image; an MLP encoder for the 36-d proprioceptive vector; late concatenation + LayerNorm; short feature-level history; MLP head → 9-D action. Rollouts mix teacher-driven and student-driven environments (α-mix), and a joint-limit safety clamp is applied to the *executed* action during training rollouts.

**Student B — ACT.** [LeRobot](https://github.com/huggingface/lerobot) ACT trained offline in PyTorch on 500 teacher rollouts (LeRobotDataset v3.0). Four visual backbones were compared inside the same ACT pipeline: **ResNet-18 fine-tuned** end to end (LeRobot default), **ResNet-18 frozen**, **DINOv3 ConvNeXt-T frozen** behind a single trainable 1×1 channel adapter, and **DINOv3 ConvNeXt-T with LoRA** adapters (via `peft`). The frozen DINOv3 variant was selected (see [Key results](#key-results)). A staged, one-variable-at-a-time protocol then selected the action chunk size (10 beat 20 and 100) and the VAE KL weight, with Optuna (TPE) for hyperparameters. Closed-loop evaluation runs the policy in a separate Python 3.12 process (LeRobot) served over a local TCP socket to the Isaac Lab client (Python 3.11).

**Sim-to-real groundwork.** Camera model aligned to the D435i (intrinsics, crop/resize chain, 25 Hz frame-hold jitter), proprioception delay, material/lighting/camera-extrinsics domain randomization, ONNX export of backbone and policies, and a joint-limit / rate-limit safety filter for the real arm. The hand actuators are identified on real hardware as described next.

**Hand system identification (CMA-ES, sinusoidal sweeps).** Sinusoidal position commands at several frequencies (0.25–3 Hz) are sent to each of the 6 actuated DoFs of the real Inspire RH56DFTP over Modbus TCP, recording commanded and measured angles (plus force and current) at about 100 Hz. The same command sequences are replayed in simulation, and the per-joint **stiffness and damping** are fitted with **CMA-ES** ([pycma](https://github.com/CMA-ES/pycma); population 16, initial step size 0.3, search started at the midpoint of the bounds) by minimizing the mean squared joint-position error. CMA-ES is used because the objective passes through a physics simulation and is non-convex and non-differentiable. The identified gains are exported to the Isaac Lab actuator configuration and used to center the actuator-gain domain randomization of the teacher. This identification is independent of the fingertip effort limits, which are derived analytically from the Inspire manual. The collection and optimization scripts are not part of this snapshot.

## Task, hardware and interfaces

| Item | Value |
|---|---|
| Robot | Unitree G1 EDU U6, fixed base; only the **left arm (7 DoF) and left hand** are controlled |
| Hand | Inspire RH56DFTP (6 actuated DoF, 12 joints through tendon coupling), controlled through 2 synergy variables |
| Camera | Intel RealSense D435i, head-mounted. Its RGB stream feeds the vision backbone; the depth stream is not used in the reported experiments |
| Action (9-D) | 7 relative arm joint targets + `alpha_fingers` + `alpha_thumb` (hand synergy integrators) |
| Teacher observation | 49-d privileged state (includes object pose) |
| Student observation | RGB 424×240 → 224×224 for DINOv3, plus 36-d proprioception: arm joints (7), hand DoF (6), fingertip forces (5), hand alpha (2), previous action (9), end-effector pose (3 + 4). **No object pose.** |
| Control rate | 50 Hz policy, ~25 Hz camera in simulation |
| Deployment target | Jetson Orin NX 16 GB, TensorRT FP16, < 20 ms per control step |
| Simulation stack | Isaac Lab 2.3.2 / Isaac Sim 5.1.0, WBC-AGILE (RSL-RL fork), LeRobot (ACT) |
| Compute | RTX A4000 16 GB (teacher, rollout collection), L40S 48 GB (DAgger/BC), A100 80 GB (ACT) |

## Repository structure

```text
.
├── deploy.py                         # Real-robot control-loop sketch (policy → safety filter → LowCmd)
├── safet_guardrail_filter.py         # Joint-limit and per-step delta safety filter for the G1 left arm
└── tasks/
    ├── pickplace_g1_inspireftp_flat_env_cfg_new_v31.py   # Teacher environment (+ older versions kept for provenance)
    ├── rewards_viral*.py, rewards_v*.py                  # Reward variants (gated / simplified)
    ├── rsl_rl_ppo_cfg*.py, rsl_rl_distillation_cfg.py    # PPO teacher and distillation configs
    ├── generate_seed_demos_diff_ik.py, build_rsi.py,     # Scripted seed demos → RSI buffer
    │   trim_rsi_hdf5.py, filter_hdf5.py
    ├── common_config/                # G1 + Inspire robot config, D435i camera config
    ├── envs/                         # Student observations, camera, domain randomization, sensor delay
    ├── models/                       # StudentPolicy, DINOv3 backbone, running normalizer
    ├── distill/                      # DAgger/BC α-mix, VisionStudentTeacher, training hooks, metrics
    ├── student_dagger_bc/            # Student training entry point, env config, evaluation results, thesis chapters (.tex)
    ├── student_eval_dagger_bc/       # DAgger/BC evaluation and multi-seed aggregation
    ├── lerobot_rollout_collections/  # Teacher rollouts → offline dataset, EDA
    ├── student_act/                  # ACT + DINOv3 training, offline eval, error analysis, XAI, ONNX export
    ├── brief_eval_student_act/       # ACT closed-loop evaluation (inference server / Isaac Lab client)
    ├── teacher_eval/                 # Multi-seed teacher evaluation: scenarios, metrics, logs
    ├── teacher_v31_semplificato/     # Simplified-reward teacher variant
    ├── teacher_seed0_ablation/       # Teacher seed ablation
    ├── d435i_teleop/                 # Exploratory teleoperation: MediaPipe → UDP → Isaac Lab, Inspire synergy mapper
    └── utils/, agents/, manager_based/   # Safety clamp, helpers, base task registration
```

Files with `_old`, `_iniziale_*`, version suffixes (`_v20`, `_V10`, …) or `da_non_usare` in the name are **superseded variants kept for provenance**.

## Reproducibility status

This repository is a **snapshot of the project's source and evaluation artifacts**, not an installable, self-contained package.

- The code is meant to live inside an **Isaac Lab extension package** (task path `.../tasks/pickplace/`) next to **WBC-AGILE**. Several imports refer to modules of that package that are **not included here** (for example the image augmentation pipeline, the RSI buffer loader and the real-robot state provider).
- Many scripts contain **absolute paths** from the author's workstation and training containers; adapt them before running.
- **Not included:** training datasets and rollouts (large), the large checkpoints and exports (git-ignored; only a few small checkpoints are kept for reference), the actuator system-identification scripts (data collection and CMA-ES), the training scripts of the non-selected ACT backbones (ResNet-18 fine-tuned/frozen, DINOv3 LoRA; only the ResNet-18 closed-loop evaluation glue in `tasks/brief_eval_student_act/per_resnet18/` is kept), and the full thesis sources.
- Two Python environments are required because of dependency conflicts: Isaac Lab (Python 3.11) and LeRobot ≥ 0.5 (Python 3.12). They communicate through the IPC protocol in `tasks/brief_eval_student_act/`.
- Pinned stack used by the author: `torch==2.7.0+cu128`, `numpy==1.26.4`, Isaac Lab 2.3.2, Isaac Sim 5.1.0.
- The `.zip` files under `tasks/` are archive copies of the neighboring folders.

## Limitations and honest caveats

- **Simulation only.** No real-robot success rate is reported. Real-world deployment was limited by hardware faults on the Inspire hands (a defective control board on the right hand and a connectivity failure on the left one), so the real-robot pipeline (`deploy.py`, safety filter, ONNX/TensorRT export) is a **sketch and groundwork**, not a validated deployment.
- **Camera not calibrated on hardware.** Camera intrinsics follow the D435i datasheet and the extrinsic ranges are taken from VIRAL; no rendered-vs-real image matching was performed. By contrast, the actuator gains of the hand were identified on real recorded sweeps.
- **DAgger/BC track is incomplete** (budget exhausted at ~18 % of the planned iterations), so the student comparison is indicative, not conclusive.
- **ACT posterior collapse.** The ACT VAE posterior collapses (`active_units_frac → 0`) in long runs even with KL annealing and a narrowed KL weight; the policy still reaches 96.8 % success, but the latent is effectively unused. Free-bits or a different scheduling technique would be the next step.
- **Normalization inconsistency.** The ImageNet-normalization fix for the frozen DINOv3 backbone was applied only to the final ACT retraining, not to the earlier selection sweeps or to the ResNet-18 pipelines. A frozen backbone cannot compensate for the mismatch through gradients while a fine-tuned one partly can, so the bias is asymmetric: the ResNet-18-vs-DINOv3 backbone decision had a narrow margin (0.259 vs 0.260) and may have been affected. The ablation table is therefore indicative, not conclusive.
- **Backbone ablation is not strictly single-variable.** It compares best-practice configurations per backbone (fine-tuned ResNet-18 vs frozen/LoRA DINOv3), not one isolated factor, and it is evaluated offline on validation data.
- **Distilled teacher was not the best one.** A later comparison of four teacher checkpoints found a better teacher (v31, seed 42) than the one used for distillation (v30, seed 42).
- **Single task, single object, single arm.** The setup is fixed-base and unimanual; the results do not claim generalization beyond it.
- **VIRAL is a methodological reference, not a benchmark.** VIRAL uses real teleoperated demos, a different hand, far larger compute and a multi-stage loco-manipulation task, so its published numbers are not used as a direct comparison.

## Exploratory work

Explored as data-collection and strategy groundwork, without strong quantitative claims:

- **Kinesthetic teaching + ACT** on real demonstrations recorded through the robot's demo-teaching feature.
- **VLM-guided finite-state machine** with Differential-IK grasp primitives.
- **Isaac Lab Mimic / SkillGen** augmentation of scripted seed demos (attempted, abandoned).
- **Teleoperation:** live MediaPipe retargeting with a D435i, and VR teleoperation with Meta Quest 3 (arm worked; the hand could not be exercised because of the hardware fault). See [`tasks/d435i_teleop/`](tasks/d435i_teleop).

## AI-assisted development disclosure

The code in this repository was **generated with Claude (Anthropic) and then supervised by the author**: architecture and experimental decisions were set by the author, generated code was reviewed, run, debugged and iterated against simulation results, and several bugs found along the way (camera mounting, ACT optimizer learning rate, reward-module mismatch in evaluation, image normalization) were diagnosed and fixed through that loop. Because the process was iterative, **comments and docstrings can lag behind the final behavior** of the code.

## References

- T. He et al., *VIRAL: Visual Sim-to-Real at Scale for Humanoid Loco-Manipulation*, arXiv:2511.15200, 2025.
- H. Zhao, R. Cathomen et al., *AGILE: A Comprehensive Workflow for Humanoid Loco-Manipulation Learning*, arXiv:2603.20147, 2026.
- T. Z. Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), RSS 2023.
- O. Siméoni et al., *DINOv3*, arXiv:2508.10104, 2025.
- K. He et al., *Deep Residual Learning for Image Recognition* (ResNet), CVPR 2016.
- E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- N. Hansen and A. Ostermeier, *Completely Derandomized Self-Adaptation in Evolution Strategies* (CMA-ES), Evolutionary Computation, 2001.
- M. Mittal et al., *Isaac Lab*, 2025.
- C. Schwarke et al., *RSL-RL: A Learning Library for Robotics Research*, arXiv:2509.10771, 2025.
- Inspire Robots, *RH56DFTP Dexterous Hand User Manual V1.0.0*.

## Third-party software and acknowledgments

This project builds on third-party software that **keeps its own license**. The restrictive license below applies only to the author's original work.

| Component | License | Notes |
|---|---|---|
| [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) | BSD-3-Clause | Simulation framework |
| [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim) | Apache-2.0 (as stated in Isaac Lab docs) | Simulator |
| [WBC-AGILE](https://github.com/nvidia-isaac/WBC-AGILE) | Apache-2.0 (RSL-RL compatibility patch: BSD-3-Clause) | Some files (e.g. `tasks/teacher_eval/eval_teacher_pickplace.py`, `tasks/student_dagger_bc/train_student.py`) are adapted from AGILE / Isaac Lab scripts and keep the original license terms |
| [PyTorch](https://pytorch.org/) | BSD-3-Clause | Deep learning framework |
| [LeRobot](https://github.com/huggingface/lerobot) | Apache-2.0 | ACT implementation and dataset format |
| [DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-license) | DINOv3 License (Meta) | The ONNX exports in this repository embed DINOv3 weights |

**Built with DINOv3.**

Thanks to the authors of the works listed in [References](#references).

## License

**Copyright © 2026 Mattia Fornari. All rights reserved.**

The original source code, documentation, evaluation artifacts and model files in this repository are published under a **very restrictive, evaluation-only license** (see [`LICENSE`](LICENSE)): you may **read** the material to assess the author's work, and nothing else without prior written permission. In particular, copying, modification, redistribution, commercial use, running on robots or production systems, and use as training data for machine-learning models are **not permitted**. Third-party components keep their own licenses, as listed above.

## Repository access

This repository is **private by design**. It is shared on request with recruiters, hiring teams and academic reviewers for evaluation purposes. A guided walkthrough (architecture, results, trade-offs) can be provided as an alternative to repository access.

<!--**Contact:** *[mail@gmail.com/ LinkedIn]*-->
