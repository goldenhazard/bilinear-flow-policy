"""The toy problems of the paper. Every x has two right answers y, and the test asks for x outside the training range.

    python -m domains.toy_problem.problems      # writes the data to data/toy_<name>/ and prints the oracle's scores
"""
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

from bfp.data import Demonstrations
from bfp.policies.base import AnchoredPolicy
from bfp.rollout import save_conditions
from bfp.seed import set_seed

SIGMA = 1.0  # noise of the answers
RANGES = {"in_dist": (20, 29), "ood": (29, 35)}  # of x. The training data covers the first one


def g(u):
    """A sine, a line and a parabola, one after the other on [0, 3)."""
    return np.select([u < 1, u < 2], [np.sin(10 * u), np.sin(10) + (u - 1)], np.sin(10) + 1 + (u - 2) ** 2)


def growing(x):
    """f_pg: g is repeated and grows."""
    return x // 3 * g(x % 3)


def shifted(x):
    """f_sm: g is repeated and moves up."""
    return x // 3 * 3 + g(x % 3)


def growing_slowly(x):
    """f_pm: g and then g at half the speed are repeated and grow."""
    u = x % 9
    return x // 9 * g(np.where(u < 3, u, (u - 3) / 2))


def sawtooth(x):
    """f_sbl: a triangular wave."""
    u = x % 1
    return 6 * np.where(x // 1 % 2 == 0, u, 1 - u) + 11.5


PROBLEMS = {"mm_pg_sm": (growing, shifted), "mm_pg_pm": (growing, growing_slowly), "mm_widen": (shifted, sawtooth)}


class ToyProblem:
    """The answers to x are distributed as 1/2 N(f1(x), 1) + 1/2 N(f2(x), 1)."""

    def __init__(self, name):
        self.functions = PROBLEMS[name]

    def answers(self, x):
        """Both answers without noise, first the lower one."""
        return np.sort([f(np.asarray(x, dtype=np.float64)) for f in self.functions], axis=0)

    def draw(self, x, random):
        """One noisy answer to each x."""
        first, (y1, y2) = random.rand(*x.shape) < 0.5, (f(x) for f in self.functions)
        return np.where(first, y1, y2) + SIGMA * random.randn(*x.shape)

    def test(self, policy, demos, conditions):
        """Score 500 answers of a policy to each x."""
        set_seed(0)
        x = np.array([condition["x"][0] for condition in conditions])
        return self.score(x, np.stack([self.ask(policy.eval(), demos, v) for v in x]))

    @torch.no_grad()
    def ask(self, policy, demos, x, num_samples=500):
        """Answers of a policy to the same x. An anchor is the training input next to x."""
        inputs = [x]
        if isinstance(policy, AnchoredPolicy):
            known = demos.obs["x"][:, 0]
            inputs.append(known[np.abs(known - x).argmin()])
        inputs = [{"x": torch.full((num_samples, 1), float(v), device=policy.device)} for v in inputs]
        y = policy.sample(*inputs) if hasattr(policy, "sample") else policy(*inputs)
        return policy.normalizer["action"].unnormalize(y)[:, 0, 0].cpu().numpy()

    def score(self, x, samples):
        """Compare the answers (N, K) to each x (N,) with their true distribution. Zero is best.

        nw2: Wasserstein distance W2, divided by the distance between both answers.
        balance: how far the share of samples that are closer to the lower answer is from one half.
        """
        low, high = self.answers(x)
        share = (np.abs(samples - low[:, None]) <= np.abs(samples - high[:, None])).mean(axis=1)
        distance = [wasserstein(*row) for row in zip(samples, low, high)]
        return {"nw2": float(np.mean(distance / (high - low))), "balance": float(np.mean(np.abs(share - 0.5)))}


def wasserstein(samples, low, high, points=20000):
    """W2 between samples and 1/2 N(low, 1) + 1/2 N(high, 1): the distance between their quantile functions."""
    level = (np.arange(points) + 0.5) / points
    y = np.linspace(low - 8 * SIGMA, high + 8 * SIGMA, 2 * points + 1)
    quantiles = np.interp(level, (norm.cdf(y, low, SIGMA) + norm.cdf(y, high, SIGMA)) / 2, y)
    return np.sqrt(np.mean((quantiles - np.sort(samples)[(level * len(samples)).astype(int)]) ** 2))


def training_data(name):
    """10 answers to each of 2,000 random x. Every pair is a demonstration with a single step."""
    random = np.random.RandomState(0)
    x = np.repeat(np.sort(random.uniform(*RANGES["in_dist"], size=2000)), 10)
    y = ToyProblem(name).draw(x, random)
    return Demonstrations(np.ones(len(x), dtype=int), y[:, None].astype(np.float32),
                          {"x": x[:, None].astype(np.float32)})


def test_points():
    """The same 100 random x per split for all problems."""
    random = np.random.RandomState(0)
    random.shuffle(random.uniform(*RANGES["in_dist"], size=2000))  # other data was drawn before the paper's points
    points = {}
    for split, bounds in RANGES.items():
        points[split] = random.uniform(*bounds, size=100)
        random.shuffle(points[split])
    return {split: x.astype(np.float32) for split, x in points.items()}


def main():
    for name in PROBLEMS:
        folder, points = Path("data") / f"toy_{name}", test_points()
        training_data(name).save(folder / "demos.npz")
        save_conditions(folder / "conditions.npz", {split: [{"x": [v]} for v in x] for split, x in points.items()})
        print(f"wrote {folder}. The oracle, which knows the true distribution, gets")
        for split, x in points.items():
            many = np.repeat(x[:, None], 500, axis=1).astype(np.float64)
            scores = [ToyProblem(name).score(x, ToyProblem(name).draw(many, np.random.RandomState(seed)))
                      for seed in range(3)]
            print(f"  {split:8}" + "  ".join(f"{k} {np.mean([s[k] for s in scores]):.3f}" for k in scores[0]))


if __name__ == "__main__":
    main()
