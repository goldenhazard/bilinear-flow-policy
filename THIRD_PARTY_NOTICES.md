# Included and adapted code

This repository is under the MIT licence (`LICENSE`), except for the parts below. Licence texts are in `third_party/licenses/`.

| Files | Source | Licence |
|---|---|---|
| research code this project grew from | Netanyahu et al., bilinear transduction | MIT, the second name in `LICENSE` |
| `third_party/metaworld` | [Farama-Foundation/Metaworld](https://github.com/Farama-Foundation/Metaworld); `reward_utils.py` from [dm_control](https://github.com/google-deepmind/dm_control) | MIT; Apache-2.0 |
| `third_party/mj_envs` | [vikashplus/mj_envs](https://github.com/vikashplus/mj_envs), [aravindr93/hand_dapg](https://github.com/aravindr93/hand_dapg) | Apache-2.0 |
| `third_party/mjrl` | [aravindr93/mjrl](https://github.com/aravindr93/mjrl), only the files of the simulator | Apache-2.0 |
| `src/bfp/baselines/equidp` | [chang-jl/EfficientFlow](https://github.com/chang-jl/EfficientFlow), [pointW/equidiff](https://github.com/pointW/equidiff) | MIT |
| `src/bfp/policies/blocks.py` (U-Net blocks) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) | MIT |
| `src/bfp/policies/blocks.py` (transformer blocks) | after [DiT](https://arxiv.org/abs/2212.09748) and the action transformer of [NVIDIA Cosmos](https://github.com/nvidia-cosmos), rewritten here | Cosmos code: Apache-2.0 |
| `domains/mujoco_based_sim/visual_shift.py` (colours, ranges) | [robot-colosseum](https://github.com/robot-colosseum/robot-colosseum) | MIT according to its `setup.cfg`; it has no licence file |
| `impala.py` and `data.py` in `src/bfp/baselines/cta` | [deepindermann/dual-goal-representations](https://github.com/deepindermann/dual-goal-representations) | MIT |
| `data.py` in `src/bfp/baselines/cta` | also parts from [OGBench](https://github.com/seohongpark/ogbench) and [HIQL](https://github.com/seohongpark/HIQL) | MIT |
| `domains/*/car` | written by a language model for the row "BFP + CaR" of Table 12 | MIT |
| the other files in `src/bfp/baselines/cta` | PyTorch port of [rllab-snu/CTA](https://github.com/rllab-snu/CTA) | **CC BY-NC-SA 4.0**: non-commercial, share alike |
| `src/bfp/baselines/darp.py` | our implementation of the method of [DARP](https://github.com/WEIRDLabUW/darp), with its settings. That repository has no licence | MIT |
