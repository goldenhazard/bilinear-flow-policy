"""The command bfp-compare: which policies are significantly different on a task, with the test of the paper.

Each pair of policies is compared with N-SCORE (Snyder et al., "Beyond binary success", arXiv 2603.13616), a test that
goes through the episodes one by one and bets on the better policy. It decides when a policy without an advantage would
win so much with a probability below alpha. The error rate of 5% is divided by the number of pairs (Bonferroni).
"""
import argparse
import json
from glob import glob
from itertools import combinations
from zlib import crc32

import numpy as np

from .reproduce import scaled_reward

BETS = (np.arange(100) + 0.5) / 100


def n_score(x, y, alpha, levels):
    """1 if the mean of y is higher, -1 if the mean of x is, 0 without a decision.

    x and y are the results of two policies in [0, 1], in order. The bets use a histogram with this number of levels.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    values = np.linspace(0, 1, levels)
    log_gain = np.log1p(BETS[:, None, None] * (values - values[:, None]))  # of each bet, for each pair of results

    def expected(results):  # the distribution of the results, as known before each episode
        seen = np.eye(levels)[np.searchsorted(values, results + 1e-9, side="right") - 1]
        counts = np.vstack([np.zeros(levels), np.cumsum(seen, axis=0)[:-1]]) + 2 / levels
        return counts / counts.sum(axis=1, keepdims=True)

    p, q = expected(x), expected(y)
    decided = []
    for low, high, difference in ((p, q, y - x), (q, p, x - y)):
        better = (high * values).sum(axis=1) > (low * values).sum(axis=1)
        bet = np.where(better, BETS[mean_growth(low, log_gain, high).argmax(axis=1)], 0)
        won = np.cumsum(np.log1p(bet * difference)) >= np.log(1 / alpha)
        decided.append(won.argmax() if won.any() else np.inf)
    return 0 if min(decided) == np.inf else 1 if decided[0] < decided[1] else -1


def mean_growth(low, log_gain, high):
    """The expected log gain of each bet before each episode (episode, bet).

    Without matrix products (@, or optimize=True): on some new processors, NumPy 1.23 multiplies large matrices wrongly.
    """
    return np.einsum("ti,bij,tj->tb", low, log_gain, high, optimize=False)


def letters(different, order):
    """Policies that share a letter are not significantly different (Piepho, 2004). order: the best policy first."""
    groups = [set(order)]
    for a, b in different:
        split = [part for group in groups
                 for part in ((group - {a}, group - {b}) if a in group and b in group else (group,))]
        groups = []
        for group in split:
            if group and group not in groups and not any(group < other for other in split):
                groups.append(group)
    groups.sort(key=lambda group: sorted(map(order.index, group)))
    return {name: "".join(chr(ord("a") + i) for i, group in enumerate(groups) if name in group) for name in order}


def compare(results, levels, shuffle=False, error_rate=0.05):
    """The letters of all policies. results: for each policy an array [seed, episode] with values in [0, 1]."""
    if shuffle:  # the episodes of all seeds, so that the test does not see one seed after the other
        # the order depends only on the name of the policy: it stays the same when other policies are added
        streams = {name: np.random.default_rng(crc32(name.encode())).permutation(np.concatenate(x))
                   for name, x in results.items()}
    else:  # the average over the seeds, with the same order of the goals for all policies
        streams = {name: np.mean(x, axis=0) for name, x in results.items()}
    pairs = list(combinations(streams, 2))
    different = [(a, b) for a, b in pairs if n_score(streams[a], streams[b], error_rate / len(pairs), levels)]
    return letters(different, sorted(streams, key=lambda name: -streams[name].mean()))


def compare_files(task, files, split="ood"):
    """For success and reward: the mean, its standard error over the seeds, and the letters of each policy."""
    success, reward = {}, {}
    for name, paths in files.items():
        seeds = []
        for path in paths:
            with open(path) as file:
                seeds.append(json.load(file)["results"][split])
        success[name] = np.array([seed["success"] for seed in seeds], float)
        reward[name] = (scaled_reward(task, np.array([seed["return"] for seed in seeds])) / 100).clip(0, 1)
    if len({x.shape for x in success.values()}) > 1:
        raise ValueError("the policies need the same number of seeds and episodes, but have (seeds, episodes) = "
                         + ", ".join(f"{name} {x.shape}" for name, x in success.items()))
    table = {}
    for metric, results, levels in (("success", success, 2), ("reward", reward, 21)):
        groups = compare(results, levels, shuffle=metric == "success")
        for name, x in results.items():
            means = 100 * x.mean(axis=1)
            error = means.std(ddof=1) / len(means) ** 0.5 if len(means) > 1 else float("nan")
            table.setdefault(name, {})[metric] = (means.mean(), error, groups[name])
    return dict(sorted(table.items(), key=lambda row: -row[1]["success"][0]))


def main():
    parser = argparse.ArgumentParser(description="Compares policies on a task with the statistical test of the paper.")
    parser.add_argument("task", help="for example push_cube_d1")
    parser.add_argument("policies", nargs="+", metavar="name=files",
                        help="result files of all seeds, like 'mine=benchmark_results/mine_s*/push_cube_d1.json'")
    parser.add_argument("--split", default="ood", choices=["ood", "in_dist"])
    options = parser.parse_args()
    files = {}
    for policy in options.policies:
        name, _, pattern = policy.partition("=")
        files[name] = sorted(glob(pattern))
        if not files[name]:
            parser.error(f"no result files for {policy}")
    if len(files) < 2:
        parser.error("give at least two policies")
    print(f"{'':16}{'success':>20}{'reward':>20}")
    for name, row in compare_files(options.task, files, options.split).items():
        print(f"{name:16}" + "".join(f"{mean:9.1f} ± {error:4.1f} {group:<4}" for mean, error, group in row.values()))
    print("Policies that share a letter are not significantly different (N-SCORE, 5% family-wise error rate).")
