# Bilinear Flow Policy

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://bilinearflow.netlify.app)
[![arXiv](https://img.shields.io/badge/arXiv-2610.05765-b31b1b.svg)](https://arxiv.org/abs/2610.05765)
[![Project page](https://img.shields.io/badge/project-page-blue.svg)](https://bilinearflow.netlify.app)
[![Data](https://img.shields.io/badge/%F0%9F%A4%97%20data-7%20tasks-yellow.svg)](https://huggingface.co/datasets/RoboWonsuhk/bilinear-flow-policy)
[![Policies](https://img.shields.io/badge/%F0%9F%A4%97%20policies-all%20seeds-yellow.svg)](https://huggingface.co/RoboWonsuhk/bilinear-flow-policy)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](#license)

![Demonstrations fill 10 of the 32 holes of a rack. At five selected other holes, Flow fails and BFP inserts the pipette. The same with a mug and a plate. Success rate at all unseen goals, real robot: Flow 18%, BT 39%, BFP 50%. Simulation: Flow 29%, BT 58%, BFP 76%.](docs/assets/teaser.gif)

Code for **Bilinear Flow Policy** [[project website](https://bilinearflow.netlify.app)] (ICLR 2027)<br>
Wonsuhk Jung, Sundhar Vinodh Sangeetha, Chen Xu, Abhishek Gupta, Masha Itkina, Shreyas Kousik, Haruki Nishimura


- 🛠️ [Install](#%EF%B8%8F-install)
- 📦 [1. Download the expert demonstrations](#-1-download-the-expert-demonstrations)
- 🏋️ [2. Train BFP (optional)](#%EF%B8%8F-2-train-bfp-optional)
- 📊 [3. Evaluate](#-3-evaluate)
- 🩺 [4. Diagnose before any rollout](#-4-diagnose-before-any-rollout)
- 🚀 [5. Advanced](#-5-advanced)
- 🔬 [6. Reproduce the paper](#-6-reproduce-the-paper)
- 💬 [7. Contact](#-7-contact)

## Before you start: policy extrapolation

<img src="docs/assets/goals.jpg" width="480" alt="The same rack twice. Left: the 10 seen goals. Right: the 22 unseen goals.">

A robot learns from demonstrations to insert a pipette at 10 places of a rack. Then it should do the same at the other 22.
Most imitation policies fail there, because no demonstration shows these goals. **Policy extrapolation** means to solve
them without new demonstrations.

**BFP** starts from a similar moment in a demonstration, the *anchor*, and asks how the action changes with the difference to
it, the *residual*. An unseen goal is then a new combination of a familiar anchor and a familiar residual. This bilinear form
comes from [bilinear transduction (BT)](https://arxiv.org/abs/2304.14329). BFP brings it to flow matching, and learns which
anchors to use (*Retrieval Policy* in the figure).

<img src="docs/assets/method.png" width="760" alt="The retrieval policy picks an anchor from the demonstrations. The encoder turns the observation and the anchor into a residual and a latent anchor. The bilinear flow head combines both into the flow that turns noise into actions.">

## 🛠️ Install

Linux with an NVIDIA GPU, and micromamba, mamba or conda ([uv](https://docs.astral.sh/uv/) for `toy_problem`). Each domain has
its own environment, so install only what you need. The examples below use the first one.

```bash
git clone https://github.com/goldenhazard/bilinear-flow-policy.git
cd bilinear-flow-policy
./setup.sh mujoco_based_sim                  # creates .venvs/mujoco_based_sim
source .venvs/mujoco_based_sim/activate
bfp-download r3m                             # the pretrained image encoder
```

| Domain | Tasks |
|---|---|
| `mujoco_based_sim` | `push_cube_d0`, `push_cube_d1`, `relocate_d0`, `relocate_d1`, `rotate_pen` |
| `maniskill` | `pick_cube`, `stack_cube` |
| `toy_problem` | `toy` with `task.problem=mm_pg_sm`, `mm_pg_pm` or `mm_widen`, and with `anchors=uniform` for `bfp` |

## 📦 1. Download the expert demonstrations

```bash
bfp-download data push_cube_d1               # 0.4 GB, to data/push_cube_d1/
```

You get 200 demonstrations, their image features, and the test episodes: 100 with goals from the region of the demonstrations
(`in_dist`, the *seen goals*) and 100 with goals outside of it (`ood`, the *unseen goals*). Add `--images` for the camera images,
which `resnet34`, CTA and EquiDP train on. [docs/data.md](docs/data.md) describes the files.

## 🏋️ 2. Train BFP (optional)

> **To skip the training**, download our policies and go to [3. Evaluate](#-3-evaluate):
> ```bash
> bfp-download checkpoints push_cube_d1/image/bfp_s0 push_cube_d1/image/flow_s0
> ```

```bash
bfp-train task=push_cube_d1 method=bfp seed=0      # -> runs/push_cube_d1_image_bfp_s0/
```

Each part of BFP can be changed on the command line:

| Part | Default | Other choices |
|---|---|---|
| Anchor policy | `anchors=learned` | `sync`, `uniform` |
| Image encoder | `encoder=r3m` | `dino`, `resnet34` |
| Backbone | `policy.backbone=mlp` (MuJoCo), `unet` (ManiSkill) | `unet` or `transformer`, with `action_horizon=16` |
| Bilinear rank | `policy.rank=32` | `128`, `512` |
| Phase estimator | `phases=rule` | `none`, `sarm` (learning-based), `car` (written by an LLM) |
| Observation | `obs=image` | `state` |

```bash
bfp-train task=push_cube_d1 encoder=dino                                # another image encoder
bfp-train task=push_cube_d1 policy.backbone=unet action_horizon=16      # another backbone
bfp-train -m task=push_cube_d1 anchors=learned,sync seed=0,1,2          # all six combinations
bfp-train task=push_cube_d1 training.num_steps=1000                     # a short try, not 300,000 steps
```

All settings with their defaults are in [configs/train.yaml](configs/train.yaml).

### Baselines for policy generalization

Same data, same training loop, same evaluation. Change `method`, for example `bfp-train task=push_cube_d1 method=flow`:

| Baseline | How it extrapolates | Override |
|---|---|---|
| Flow | Standard behavior cloning | `method=flow` |
| [BT](https://arxiv.org/abs/2304.14329) | Bilinear regression + synchronized anchors | `method=bt` |
| [DARP](https://github.com/WEIRDLabUW/darp) | Retrieval + robustness | `method=darp` |
| [CTA](https://github.com/rllab-snu/CTA) | Bilinear + hierarchical RL | `method=cta_image`, or `method=cta obs=state` |
| [EquiDP](https://arxiv.org/abs/2407.01812) | Symmetry | `method=equidp` |

The paper also chose the learning rate and other settings for each method and task. `bfp-reproduce main --show` prints them.

## 📊 3. Evaluate

```bash
bfp-eval checkpoint=checkpoints/push_cube_d1/image/bfp_s0.safetensors visualize=4      # a downloaded policy
bfp-eval checkpoint=runs/push_cube_d1_image_bfp_s0/step_300000.safetensors             # your own
```

This runs 200 episodes in the simulator, in about 5 minutes on a GPU.

### Outputs

```
seen goals (in_dist): 99% success, mean return 772.2
unseen goals (ood): 78% success, mean return 586.3
```

| Output files | Content |
|---|---|
| `bfp_s0.json` | success and return of every episode |
| `bfp_s0_rollouts.gif` | video of the first 4 episodes at seen and at unseen goals, with `visualize=4` |
| `bfp_s0_goals.png` | which goals were solved, and the success near and far from the demonstrations, with `visualize=4` |

<sub>**Different numbers?** Another GPU changes a few episodes, and training seeds differ by about 10 points here, so compare
averages of three. The main table of the paper has another setting of BFP on this task, see
[docs/reproduce.md](docs/reproduce.md). Render on a GPU, because a CPU draws the images differently. If you see any other
inconsistency, please help us and [open an issue](https://github.com/goldenhazard/bilinear-flow-policy/issues/new?template=different_result.md).</sub>

## 🩺 4. Diagnose before any rollout

**Where will BFP struggle?** `bfp-diagnose` shows it in seconds, without a simulator. It uses a few expert demonstrations at
unseen goals, which come with the data and are never used for training.

```bash
bfp-diagnose checkpoint=checkpoints/push_cube_d1/image/bfp_s0.safetensors
```

```
held-out demonstrations (in_dist): flow error 0.000423, median of 1000 steps
unseen goals (ood): flow error 0.00256, median of 800 steps
  from the least to the best covered fifth of these steps: 0.00793, 0.00322, 0.00303, 0.00259, 0.00136
```

- **Flow error** says how far the policy is from the expert's actions. Lower is better.
- **Residual coverage** says how familiar a residual is from the training. On our MuJoCo tasks, **low coverage marks the hard
  steps**: their flow error is the highest.

## 🚀 5. Advanced

### Test your own policy on unseen goals

**[Benchmark page](https://bilinearflow.netlify.app/benchmark/)**: the tasks, the results of all methods, and how to submit.

Your policy stays in its own program, with its own Python and packages. Copy
[benchmark/policy_server.py](benchmark/policy_server.py) there and give it a function from an observation to actions. Then

```bash
bfp-benchmark push_cube_d1 --policy http://localhost:8000 --visualize 4
```

runs the test episodes of the paper and prints the success at the seen goals, and at the near, middle and far unseen goals.
`bfp-compare` tells which policies are significantly different, with the statistical test of the paper.
[docs/benchmark.md](docs/benchmark.md) has an example and the rules for a fair comparison.

### Test your own task

A new task needs a class for its simulator, demonstrations, and a config. A new method needs a class and a config.
[docs/new_task.md](docs/new_task.md) goes through a complete example.

## 🔬 6. Reproduce the paper

At a time when language models can write code, text and even convincing results, we think that scientific honesty matters more
than anything else. So we try our best to make every number of the paper something that you can check, not something that you
have to believe:

- **Every run of these experiments is listed** with its settings, seed and stored result in [reproduce/runs/](reproduce/runs/).
- **The policies are released** with all their seeds, also the baselines and most ablations.
- **One command tests them again** and prints the stored result next to the new one.
- **We did this ourselves**, with code, data and policies downloaded from here into a new installation on our computer. All 168
  success rates of the main comparison (Tables 5 and 6) came out as in the paper, rounded to whole percent.

```bash
bfp-reproduce                                              # lists the experiments with their tables and figures
bfp-download checkpoints 'push_cube_d1/image/flow_s[0-9]'  # our policies, all seeds
bfp-reproduce main --only push_cube_d1/image/flow          # tests them and prints stored | now
bfp-reproduce main --only push_cube_d1/image/flow --train  # trains them again first
bfp-reproduce main --show                                  # the bfp-train commands with the settings of the paper
```

[docs/reproduce.md](docs/reproduce.md) says which command belongs to which table or figure.

Not included yet: some rows of the BFP ablations, and the robot experiments. If you find any inconsistency, please help us and
[open an issue](https://github.com/goldenhazard/bilinear-flow-policy/issues/new?template=different_result.md).

## 💬 7. Contact

Questions, problems, or a result that you cannot reproduce: please reach out to
[wonsuhk.jung@gatech.edu](mailto:wonsuhk.jung@gatech.edu) or open an issue.

## Repository layout

| Folder | Content |
|---|---|
| `configs/` | the settings of all methods. Those of the tasks are in `domains/<name>/configs/` |
| `benchmark/` | the file that connects your own policy |
| `reproduce/` | the runs of the paper |
| `src/bfp/policies/` | BFP, Flow, BT and concatenation, with MLP, U-Net and transformer backbones |
| `src/bfp/anchors/` | anchor policies: learned, synchronized and uniform, and the phases of a task, from a rule or an estimator |
| `src/bfp/encoders/` | image networks (R3M, timm) and the encoder of an observation |
| `src/bfp/baselines/` | DARP, CTA and EquiDP |
| `src/bfp/data/`, `training/`, `rollout/` | demonstrations, the training loop and the evaluation, the same for all policies |
| `src/bfp/experiment.py` | builds a run from its config |
| `src/bfp/diagnostics.py` | flow error and residual coverage, before any rollout |
| `domains/<name>/` | what differs between the domains: simulator, phases, configs, and the environment in `env/` |
| `domains/mujoco_based_sim/visual_shift.py` | changed colors, light, camera and distractors at test time |
| `domains/mujoco_based_sim/image_goals.py` | features of images of the goal |
| `domains/*/car/` | phase rules written by a language model, with the prompt |
| `third_party/` | MuJoCo task files from Meta-World, mj_envs and mjrl |
| `docs/` | how to reproduce the paper, the data, and new tasks and methods |
| `tests/unit/` | fast tests |


## Tests

```bash
python -m pytest        # in each environment, a few minutes, no GPU needed
```

The tests cover the methods, the configs of every run of the paper, and the statistical test.

## Citation

```bibtex
@inproceedings{jung2027bilinear,
  title     = {Bilinear Flow Policy: Distributional Extrapolation for Goal-Conditioned Visuomotor Imitation},
  author    = {Jung, Wonsuhk and Vinodh Sangeetha, Sundhar and Xu, Chen and Gupta, Abhishek and Itkina, Masha and
               Kousik, Shreyas and Nishimura, Haruki},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

MIT, see [LICENSE](LICENSE). Some parts have other licences. The most important one: `src/bfp/baselines/cta` is a port of
[CTA](https://github.com/rllab-snu/CTA) under CC BY-NC-SA 4.0, which does not allow commercial use.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists all sources.
