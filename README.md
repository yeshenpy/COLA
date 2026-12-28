# (NeurIPS 2025) COLA: Towards Efficient Multi-Objective Reinforcement Learning with Conflict Objective Regularization in Latent Space

**:triangular_flag_on_post: SOTA Performance** (NeurIPS 2025, Version 1)

This repository contains the official implementation of **COLA**, a *general-policy* Multi-Objective Reinforcement Learning (MORL) framework that learns in a shared latent space and mitigates optimization conflicts across preferences.

[Conference paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/745aab792345825f8b4b6219aaf285fe-Paper-Conference.pdf) · [OpenReview](https://openreview.net/forum?id=Cldpn7H3NN) · [Citation](#heart-citation) · [Quick Start](#-quick-start)

> [!IMPORTANT]
> **Why we provide two versions of COLA**
>
> We sincerely thank everyone who opened a GitHub issue. Your reports helped us identify two problems we had overlooked. [Issue #2](https://github.com/yeshenpy/COLA/issues/2) highlighted differences between the rewards used in three tasks and their descriptions in Appendix B. [Issue #3](https://github.com/yeshenpy/COLA/issues/3) showed how our target Q-value selection could mix outputs from two critics for a single transition.
>
> We wrote our original contributions to COLA by hand, without assistance from large language models (LLMs). After receiving these reports, we used LLMs to help us review both the paper and the code for additional errors and omissions. We also used them to help prepare these corrections.
>
> **We recommend Version 1 for reproducing the paper's results.** Despite the issues described above, Version 1 can reproduce the strong performance reported in our paper when run with the original training and evaluation settings.
>
> **Version 2** corrects the reward definitions and target Q-value selection. We have not yet evaluated Version 2 in full training runs, so we do not know how its performance compares with the published results.
>
> [Version 1 · Paper reproduction](#paper-reproduction) · [Version 2 · Corrected implementation](#corrected-implementation) · [Corrections and reproducibility notes](#corrections-and-reproducibility-notes)

| Version | Use it for | Target Q selection | Task rewards |
| --- | --- | --- | --- |
| [1 · Paper reproduction](#paper-reproduction) | Comparing with the published experiments | Original mask | Original environments |
| [2 · Corrected implementation](#corrected-implementation) | Training new models and baselines | One complete Q-vector per transition | Revised HalfCheetah-2d, HalfCheetah-5d and Ant-5d |

<a name="overview"></a>

## ✨ Overview

COLA addresses two key challenges in general-policy MORL.

- The **Objective-agnostic Latent Dynamics Model (OADM)** builds a shared latent space capturing environment dynamics via temporal consistency, enabling efficient knowledge sharing across diverse preferences.
- **Conflict Objective Regularization (COR)** regularizes value updates when optimization directions under different preferences conflict, stabilizing value approximation and improving policy learning.

COLA builds on **Envelope SAC**. Both the policy and the critics take the objective weights as input. In the released implementation, the gradient cosine similarity in Eq. (6) uses each critic's final linear layer. The optimizer updates all critic layers.

## ✅ Features

- **Objective-agnostic latent space (OADM)** learns compact representations of states and state-action pairs.
- **Conflict-aware value learning (COR)** reduces interference between updates for different preferences.
- **General policy conditioning** lets a single policy $\pi(a\mid s,\omega)$ adapt to different objective weights $\omega$.
- **CPU support** lets you train on MuJoCo tasks without a GPU.

<a name="installation"></a>

## 🔧 Installation

Both versions use the original Gym and MuJoCo stack. The environment specification targets Python 3.7, Gym 0.15.3, MuJoCo 2.0 and `mujoco-py` 2.0.2.9. The native MuJoCo installation is a separate prerequisite. On Linux, clone the repository and create the Conda environment. If you already have the source, start with the Conda commands in that directory.

```bash
git clone https://github.com/yeshenpy/COLA.git
cd COLA

conda env create -f environment.yml -n cola
conda activate cola
export WANDB_MODE=offline
```

For online logging, use your own W&B login. Keep each version in its own directory so that local logs and saved return vectors stay separate.

### Paper reproduction

**Version 1** preserves the training and environment code from the [historical snapshot `c437df0`](https://github.com/yeshenpy/COLA/tree/c437df0ef28169e9356ea54505350ffde13d925a). If you already have the `COLA-paper` folder, run the [training commands](#-quick-start) there.

To prepare it from a full Git clone of Version 2, run the following from the corrected repository root. The copy step replaces only the two historical launchers with their credential-free counterparts.

```bash
git worktree add --detach ../COLA-paper c437df0ef28169e9356ea54505350ffde13d925a &&
  cp main.py motivation.py ../COLA-paper/ &&
  cd ../COLA-paper
```

Follow the [training commands](#-quick-start) in that directory. The paper reports five independent runs with a budget of 3 million environment steps per run. The released launcher demonstrates one seed per task and `main.py` sets a longer training horizon of 8 million steps. For comparisons at the paper's budget, retain evaluations at or below 3 million steps and report the seeds and checkpoint selection rule you used.

### Corrected implementation

**Version 2** is the code in this directory. In the two-version archive, use the `COLA-corrected` folder. The corrections are active by default. Run these checks from the corrected directory, then follow the same [training commands](#-quick-start).

```bash
python -m unittest discover -s tests -v
```

Use matching reward definitions for every method in a comparison. The Q-selection change affects training, so evaluating an old checkpoint alone cannot measure its effect.

## 🚀 Quick Start

Run the following command from **one** of the two directories. This starts a single Ant-2d run using the settings from [`run.sh`](run.sh).

```bash
mkdir -p logs
python main.py --env_id MO-Ant-v2 --seed 1 --old_Q_update_freq 1 --regular_bar 0.25 \
  --consider_other --regular_alpha 0.001 --prefer 0 --buf_num 0 --q_freq 1000 \
  --EA_policy_num 0 --RL_policy_num 0 --iso_sigma 0.005 --line_sigma 0.05 \
  --Use_Critic_Preference --Use_Policy_Preference --train_with_fixed_preference \
  --latent_dim 50 --reward_coef 1.0 --dynamic_coef 1.0 --value_coef 1.0 \
  --encoder_update_freq 1 --Policy_use_latent --Policy_use_s --Policy_use_w \
  --Critic_use_both --Critic_use_s --Critic_use_a --use_avg
```

To start all ten examples instead, run `mkdir -p logs && bash run.sh`. The script launches ten background jobs in parallel. Repeat runs with distinct `--seed` values when aggregating results.

## 🌍 Supported Environments

The ten tasks in [`run.sh`](run.sh) have an episode limit of 500 steps. Depending on the task, the objectives include forward speed, lateral speed, jump height and energy efficiency. Some tasks measure the effort of individual limbs.

| Objectives | Registered environment IDs |
| --- | --- |
| 2 | `MO-Ant-v2`, `MO-New-HalfCheetah-v2`, `MO-Hopper-v2`, `MO-Walker2d-v2` |
| 3 | `MO-Hopper-v3`, `MO-Ant-v3` |
| 4 | `MO-Ant-v4` |
| 5 | `MO-HalfCheetah-v5`, `MO-Hopper-v5`, `MO-Ant-v5` |

<a name="training"></a>

## 📊 Training

### Preference grids

We evaluate the learned policy using **hypervolume (HV)** and **expected utility (UT)**. The grid spacing for HV depends on the number of objectives, as described in the [paper appendix](https://proceedings.neurips.cc/paper_files/paper/2025/file/745aab792345825f8b4b6219aaf285fe-Paper-Conference.pdf#page=15) and implemented in [`agent.py`](agent.py).

| Objectives | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- |
| Grid spacing | `0.005` | `0.05` | `0.1` | `0.2` |

### Hardware

Training uses the CPU by default. To use an available CUDA GPU, add `--cuda` to the training command.

## 📁 Project Structure

```
COLA/
├── agent.py              # SAC-based agent with COLA changes
├── motivation_agent.py   # Agent for the motivation experiments
├── main.py               # Training entry
├── model.py              # Networks (policy/critic/encoders)
├── base.py               # Replay buffers
├── utils.py              # Target Q selection and helpers
├── hypervolume.py        # Hypervolume computation
├── compute_hv.py         # Hypervolume evaluation
├── multi_step.py         # Multi-step learning utils
├── environments/         # MuJoCo multi-objective tasks & assets
├── run.sh                # Example training commands for ten tasks
├── tests/                # Regression tests for Q selection and rewards
├── requirements.txt
├── environment.yml
└── README.md
```

## 🧪 Baselines

The paper compares COLA with four MORL baselines.

- **PGMORL**
- **Envelope SAC**
- **CAPQL**
- **Q-Pensieve**

## 📈 Results at a Glance

The [NeurIPS 2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/745aab792345825f8b4b6219aaf285fe-Paper-Conference.pdf#page=7) reports higher sample efficiency and improved final HV and UT across a range of continuous-control tasks with two to five objectives. Figure 3 compares learning curves, and Figure 4 shows the Pareto fronts.

These results describe [Version 1](#paper-reproduction). We have not measured the effect of the [Version 2 corrections](#corrections-and-reproducibility-notes) on the published scores.

## Corrections and reproducibility notes

<a name="reward-definitions"></a>

### 1. Environment reward definitions (Appendix B)

We trained and evaluated the policies reported in the paper using the **Version 1** environments. The descriptions of the following three tasks in [Appendix B](https://proceedings.neurips.cc/paper_files/paper/2025/file/745aab792345825f8b4b6219aaf285fe-Paper-Conference.pdf#page=14) differ from the rewards used in those experiments.

| Task | Version 1 · Paper | Version 2 · Corrected |
| --- | --- | --- |
| [HalfCheetah-2d](environments/new_half_cheetah.py) | R1 = `0.5 * vx + 1` | R1 = `vx + 1`, without a speed cap |
| [HalfCheetah-5d](environments/half_cheetah_v5.py) | R3–R5 use `[0,3]`, `[1,2]`, `[3,4]` | R3–R5 use `[4,5]`, `[0,3]`, `[1,2]` |
| [Ant-5d](environments/ant_v5.py) | Only R1 includes forward velocity. R2–R5 measure the effort of each leg. | R1 is unchanged. Each of R2–R5 also includes `+vx` |

HalfCheetah actuator indices are zero-based. The [model](environments/assets/half_cheetah.xml) has no independent torso actuator. Version 2 uses the front shin and foot for R3, both thigh joints as the middle group for R4, and the rear shin and foot for R5. Each actuator contributes to exactly one effort term.

To reproduce the paper, use the **Version 1** environment definitions and the environment IDs in [`run.sh`](run.sh). See [Issue #2](https://github.com/yeshenpy/COLA/issues/2#issuecomment-7618431478) for our clarification.

<a name="figure-6-task-name"></a>

### 2. Typographical error in Section 4.3

The five-objective ablation in [Figure 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/745aab792345825f8b4b6219aaf285fe-Paper-Conference.pdf#page=10) is **HalfCheetah-5d**. Section 4.3 incorrectly calls it Hopper-5d.

<a name="target-q-value-selection"></a>

### 3. Target Q-value selection

In Version 1, repeating and reshaping the selection mask can mix Q-values from two critics or apply one transition's choice to another. In Version 2, we compute each critic's preference-weighted score separately for each transition. We use the **complete Q-vector** from the critic with the lower score and select the second critic on ties.

Both [`agent.py`](agent.py) and [`motivation_agent.py`](motivation_agent.py) use [`select_target_q`](utils.py). See [Issue #3](https://github.com/yeshenpy/COLA/issues/3#issuecomment-7617903973) for the original report and verification.

> We built COLA on the official implementation of [Q-Pensieve (ICLR 2023)](https://openreview.net/pdf?id=AwWaBXLIJE). We inherited both the [target Q-value selection error](https://github.com/rl-bandits-lab/Q-Pensieve/blob/bb48d3b382d090d5566f3f5aa4250c4a960252ec/agent.py#L278-L285) and an [incorrect entry in the two-objective evaluation list](https://github.com/rl-bandits-lab/Q-Pensieve/blob/bb48d3b382d090d5566f3f5aa4250c4a960252ec/agent.py#L22) from that implementation.
>
> Because the Q-Pensieve paper had passed peer review, we placed too much trust in the accompanying code. We should have checked the components we reused more carefully. We sincerely apologize for this oversight.

---

We hope these clarifications help readers reproduce the published experiments and use the corrected implementation in future work. We apologize for any inconvenience caused. If you encounter further issues, please [contact us](#-contact) or [open a GitHub issue](https://github.com/yeshenpy/COLA/issues).

<a name="citation"></a>

## :heart: Citation

If you use this repository, please cite the paper.

```bibtex
@inproceedings{Li2025COLA,
  title     = {COLA: Towards Efficient Multi-Objective Reinforcement Learning with Conflict Objective Regularization in Latent Space},
  author    = {Pengyi Li and Hongyao Tang and Yifu Yuan and Jianye Hao and Zibin Dong and Yan Zheng},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  url       = {https://openreview.net/forum?id=Cldpn7H3NN}
}
```

<a name="license"></a>

## 📄 License

This project is released under the terms in `LICENSE`.

<a name="contact"></a>

## 📫 Contact

For questions about either version, please [open an issue](https://github.com/yeshenpy/COLA/issues) or contact us.
