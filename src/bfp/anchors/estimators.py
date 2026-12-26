"""Phases from an estimator that sees the images, instead of a hand-written rule: Table 12."""
import importlib
from pathlib import Path

import numpy as np


class EstimatedPhases:
    """A phase source like RulePhases, see phases.py.

    file: the estimates for the demonstrations, which `bfp-phases` writes.
    estimator: an object with step(obs) -> (label, progress) for rollouts, label(obs) for a whole demonstration, and
        reset(). See sarm.py and CodeAsReward.
    use_progress: match frames by their progress within the phase instead of the time since the phase began.
    """

    def __init__(self, file, estimator, use_progress=True):
        self.file, self.estimator, self.use_progress = Path(file), estimator, use_progress

    def label_demos(self, dataset):
        if not self.file.exists():
            raise FileNotFoundError(f"{self.file} is missing. The command bfp-phases makes it")
        self.estimator.device = dataset.device
        with np.load(self.file) as data:
            ours, theirs = recording(dataset), data["recording"][:len(dataset)]
            if ours.shape != theirs.shape or not np.allclose(ours, theirs, atol=1e-3):
                raise ValueError(f"{self.file} belongs to other demonstrations")
            self.num_phases = int(data["num_phases"])
            labels = [data[f"stage_{j}"] for j in range(len(dataset))]
            return labels, [data[f"prog_{j}"] for j in range(len(dataset))] if self.use_progress else None

    def estimate(self, demos, num_phases):
        """Write the file for these demonstrations. In it, neither the phase nor the progress within it goes back."""
        self.estimator.device = demos.device
        estimates = {"num_phases": num_phases, "recording": recording(demos)}
        for j in range(len(demos)):
            labels, progress = self.estimator.label(demos.obs_of(j))
            labels = without_steps_back(labels, num_phases)
            for phase in np.unique(labels):
                part = labels == phase
                n = part.sum()
                progress[part] = isotonic(np.clip(progress[part], 0, 1)) if self.use_progress else np.arange(n) / n
            estimates[f"stage_{j}"] = labels.astype(np.int8)
            estimates[f"prog_{j}"] = np.clip(progress, 0, 1).astype(np.float32)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.file, **estimates)

    def reset(self):
        self.estimator.reset()

    def update(self, obs):
        label, progress = self.estimator.step(obs)
        return int(np.clip(label, 0, self.num_phases - 1)), float(progress) if self.use_progress else None


class CodeAsReward:
    """A rule that a language model has written after it saw images of a demonstration (CaR, Venuto et al., 2024).

    module: has the function label_episode(obs), which labels all frames that it gets, see domains/*/car/.
    """

    def __init__(self, module, camera):
        if module is None:
            raise ValueError("this task has no phase rule of a language model")
        if not module.startswith("domains."):
            raise ValueError(f"{module} is not a module of this repository")
        self.module, self.camera = module, camera
        self.reset()

    def reset(self):
        self.seen = []

    def step(self, obs):
        """Labels the whole episode again at every step, because the rule gets all frames at once."""
        self.seen.append({name: np.asarray(obs[name], np.float32 if name in ("proprio", "goal") else None)
                          for name in (self.camera, "proprio", "goal")})
        labels, _ = self.label({name: np.stack([frame[name] for frame in self.seen]) for name in self.seen[0]})
        return int(labels[-1]), 0.0

    def label(self, obs):
        rule = importlib.import_module(self.module).label_episode
        labels = np.asarray(rule({"rgb": np.array(obs[self.camera]), "proprio": np.array(obs["proprio"], np.float64),
                                  "goal": np.array(obs["goal"], np.float64)}))
        return labels.astype(np.int64), np.zeros(len(labels))


def recording(demos):
    """The length and the sum of the actions of each demonstration (N, 1 + D). They tell two recordings apart."""
    return np.array([[n, *demos.actions[first:first + n].sum(axis=0, dtype=np.float64)]
                     for first, n in zip(demos.first_action, demos.lengths)])


def without_steps_back(labels, num_phases):
    """The labels that never go back and differ from the given ones in as few frames as possible."""
    wrong = np.asarray(labels)[:, None] != np.arange(num_phases)
    cost, before = wrong[0].astype(int), []
    for row in wrong[1:]:
        best = np.minimum.accumulate(cost)
        # the first phase up to this one that has the lowest cost
        before.append(np.maximum.accumulate(np.where(np.r_[True, cost[1:] < best[:-1]], np.arange(num_phases), 0)))
        cost = best + row
    result = [int(np.argmin(cost))]
    for phases in reversed(before):
        result.append(phases[result[-1]])
    return np.array(result[::-1])


def isotonic(values):
    """The closest values (least squares) that never decrease."""
    blocks = []  # mean and size
    for value in np.asarray(values, np.float64):
        blocks.append((value, 1))
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (b, n), (a, m) = blocks.pop(), blocks.pop()
            blocks.append(((a * m + b * n) / (m + n), m + n))
    return np.repeat(*zip(*blocks))
