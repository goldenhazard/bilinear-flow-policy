# Data and checkpoints

All files are NumPy arrays or safetensors, so they cannot contain code.

| File in `data/<task>/` | Content |
|---|---|
| `demos.npz` | the demonstrations: `lengths` (N,), `actions` (all steps, action size), `obs/<part>` (all rows, size) |
| `demos_<camera>.npy` | the images of one camera (all rows, 224, 224, 3), `uint8`; read from disk while training |
| `demos_image.npz`, `demos_image_<camera>.npy` | on `push_cube_d0`, `pick_cube` and `stack_cube`: the states that belong to the images, from another recording or rounded (`push_cube_d0`). `stack_cube` has 199 demonstrations here. Policies from images use it instead of `demos.npz` |
| `demos_ood*.npz` | 8 demonstrations of the expert for goals outside the training range, for `bfp-diagnose` only |
| `conditions*.npz` | the start and the goal of every test episode, for example `ood/3/goal`. `goal_obs` (ManiSkill) is the end of a motion plan for this episode, the goal of CTA. `matched_goal_frame` (MuJoCo) is the last frame of a demonstration with the goal of this episode, the goal of CTA from images. `goal_frame` is not used |
| `features/` | features of the images, written by the first training that needs them |
| `phases_sarm.npz`, `phases_car.npz` | estimated phases, from `bfp-phases` |
| `sarm.safetensors` | the weights of the phase estimator |
| `goal_images.npz`, `goal_r3m.npz`, `goal_dino.npz` | images of the goals, and their features from `domains/mujoco_based_sim/image_goals.py` |

`bfp-download data <task>` gets all of these files but the images, `--images` also them. They are packed for the download,
see `unpack` in `src/bfp/download.py`.

The demonstrations are one after the other. If a demonstration has one more observation than actions, the last one is the
observation after its last action.

| Part of an observation | Content |
|---|---|
| `proprio` | the state of the robot |
| `object` | the state of the objects, only seen with `obs=state`. On Relocate also the position of the palm, which EquiDP always sees |
| `goal`, `goal_rotation` | where the object has to go |
| the name of a camera | its image |

The sizes and units are in the classes in `domains/*/tasks.py`.

A checkpoint is one safetensors file with the weights and, in its header, the complete config and the training step:

```python
from bfp.checkpoint import load_checkpoint
from bfp.commands import load_run

print(load_checkpoint("checkpoints/push_cube_d1/state/bfp_s0.safetensors")["config"])
run = load_run("checkpoints/push_cube_d1/state/bfp_s0.safetensors")  # run.policy and run.anchors, ready for rollouts
```

Policies with anchors need the demonstrations also after the training.
