# Add your own task or method

## A task

A task is a class, a phase rule, two data files and a config. This example moves a point to a goal.

**1. The simulator**, `domains/<name>/tasks.py`. `horizon` is the number of steps of an episode.

```python
import numpy as np
from bfp.rollout import Environment, Observation


class Reach(Environment):
    horizon = 20
    action_low, action_high = np.full(2, -1.0), np.full(2, 1.0)

    def reset(self, condition):  # the start and the goal of one test episode
        self.position, self.goal = condition["start"].copy(), condition["goal"]
        return self.observation()

    def step(self, action):  # -> next observation, reward, is the task solved now?
        self.position = self.position + 0.1 * action
        distance = np.linalg.norm(self.position - self.goal)
        return self.observation(), -distance, bool(distance < 0.05)

    def observation(self):
        return Observation({"proprio": self.position, "goal": self.goal}, self.render)

    def render(self, camera):  # only for policies from images: (height, width, 3), uint8
        raise NotImplementedError
```

**2. The phase rule**, `domains/<name>/phases.py`, says how far a frame is in the task. BFP takes its anchors from the same
phase. Without a rule, use `phases=none`.

```python
import numpy as np


class ReachPhases:
    names = ("move", "arrive")
    inputs = ("proprio", "goal")  # the parts of the observation that it reads

    def __call__(self, obs):  # all frames so far -> the phase of each
        return (np.linalg.norm(obs["proprio"] - obs["goal"], axis=1) < 0.2).astype(int)
```

**3. The data**, `data/reach/`. Demonstrations are a list of observations and actions, and conditions are what `reset` gets.
See [data.md](data.md) for the files.

```python
import numpy as np
from bfp.data import Demonstrations
from bfp.rollout import save_conditions
from domains.example.tasks import Reach


def demonstration(condition, env=Reach()):
    demo, obs = {"obs": {"proprio": [], "goal": []}, "action": []}, env.reset(condition)
    for _ in range(env.horizon):
        action = np.clip(10 * (obs["goal"] - obs["proprio"]), -1, 1)
        for name, frames in demo["obs"].items():
            frames.append(obs[name])
        demo["action"].append(action)
        obs, _, _ = env.step(action)
    return {"obs": {name: np.array(x) for name, x in demo["obs"].items()}, "action": np.array(demo["action"])}


def conditions(n, low, high, random=np.random.default_rng(0)):
    return [{"start": random.uniform(-0.1, 0.1, 2), "goal": random.uniform(low, high, 2)} for _ in range(n)]


Demonstrations.from_list([demonstration(x) for x in conditions(50, 0.0, 0.5)]).save("data/reach/demos.npz")
save_conditions("data/reach/conditions.npz", {"in_dist": conditions(20, 0.0, 0.5), "ood": conditions(20, 0.6, 0.9)})
```

**4. The config**, `domains/<name>/configs/task/reach.yaml`. For a new domain, also add its `configs` folder to
`hydra.searchpath` in `configs/train.yaml`.

```yaml
# @package _global_
task:
  name: reach
  environment: {_target_: domains.example.tasks.Reach}
  low_dim: [proprio, goal]  # what a policy with obs=state sees
  cameras: []
  phases:
    state: {_target_: bfp.anchors.RulePhases, rule: {_target_: domains.example.phases.ReachPhases}}
  backbone: mlp             # mlp, unet or transformer
  num_steps: 500
action_horizon: 1           # number of actions that are predicted at once
```

Then all commands work:

```bash
bfp-train task=reach obs=state method=bfp
bfp-eval checkpoint=runs/reach_state_bfp_s0/step_500.safetensors
```

## A method

To only test a policy that you train in your own program, see [benchmark.md](benchmark.md). To train it here, put it in a new
file in `src/bfp/policies/`. A policy is a `bfp.policies.base.Policy` with `loss(batch)` and `predict_action(obs, anchor)`.
`src/bfp/policies/flow.py` is a short example. A policy that compares with a demonstration is an `AnchoredPolicy` and gets its anchors from an
`AnchorPolicy` (`src/bfp/anchors/base.py`). Give it a config in `configs/method/`:

```yaml
# @package _global_
policy: {_target_: bfp.policies.my_policy.MyPolicy, my_option: 3}
```

The training loop, the evaluation and the commands stay the same.
