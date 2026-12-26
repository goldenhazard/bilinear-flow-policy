"""The command bfp-benchmark: tests a policy that runs in another program, on the test episodes of the paper.

The other program can have its own Python and its own packages, see benchmark/policy_server.py.
"""
import argparse
import io
import json
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch

from .commands import (
    SPLITS, compose_config, demonstrated_goals, film, load_test_episodes, save_report, show, write)
from .experiment import build
from .reproduce import scaled_reward
from .rollout import by_distance, evaluate, goal_distances, summarize


class RemotePolicy:
    """Looks like a policy to the rollouts, and asks the other program for the actions."""
    action_horizon = 1  # the rollouts ask at every step, this class keeps the actions that are not executed yet

    def __init__(self, url, action_size):
        address = urlsplit(url)
        if address.scheme != "http" or not address.hostname:
            raise ValueError(f"the address of the policy should look like http://localhost:8000, not {url}")
        self.connection = HTTPConnection(address.hostname, address.port or 80)
        info = json.loads(self.ask("GET"))
        self.name, self.observations, self.action_size = info["name"], info["observations"], action_size
        self.reset()

    def ask(self, method, body=None):
        self.connection.request(method, "/", body)
        answer = self.connection.getresponse()
        content = answer.read()
        if answer.status != 200:
            raise RuntimeError(f"the policy server answered {answer.status} {answer.reason}")
        return content

    def eval(self):
        return self

    def reset(self):
        self.first, self.plan = True, []

    def predict_action(self, obs, anchor=None):
        if len(self.plan) == 0:
            body = io.BytesIO()
            np.savez(body, first=self.first, **{part: obs[part] for part in self.observations})
            self.plan, self.first = np.load(io.BytesIO(self.ask("POST", body.getvalue()))), False
            if self.plan.ndim != 2 or len(self.plan) == 0 or self.plan.shape[1] != self.action_size:
                raise ValueError(f"the policy gave actions of shape {self.plan.shape}, not (steps, {self.action_size})")
        action, self.plan = self.plan[:1], self.plan[1:]
        return torch.from_numpy(action)


def benchmark(task, url, num_episodes=None, seed=0, output=None, visualize=0):
    """Test the policy of a server. Returns its results and writes them to a file. visualize: see configs/eval.yaml."""
    config = compose_config([f"task={task}", "obs=state", "method=flow"])  # only the task and its files are used
    env = build(config["task"]["environment"])
    policy = RemotePolicy(url, len(env.action_low))
    conditions = {split: x[:num_episodes] for split, x in load_test_episodes(config).items() if split in SPLITS}
    cameras = config["task"]["cameras"]
    episodes = evaluate(env, policy, conditions, seed=seed, log=show,
                        **film(env, cameras, visualize, set(cameras) & set(policy.observations)))
    results = {split: summarize(x) for split, x in episodes.items()}
    for result in results.values():
        result["reward"] = scaled_reward(task, result["mean_return"])  # 0 to 100, as in the paper
    if num_episodes is None:
        distances = goal_distances(episodes["ood"], demonstrated_goals(config["data"]["file"]))
        results["ood"]["by_distance"] = by_distance(results["ood"]["success"], distances)
    output = Path(output or Path("benchmark_results", policy.name, f"{task}.json"))
    write(output,
          {"task": task, "policy": policy.name, "observations": policy.observations, "seed": seed, "results": results})
    if visualize:
        save_report(output, episodes, demonstrated_goals(config["data"]["file"]), f"{policy.name} on {task}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Tests a policy that runs in another program.")
    parser.add_argument("task", help="for example push_cube_d1")
    parser.add_argument("--policy", required=True, help="address of the server, see benchmark/policy_server.py")
    parser.add_argument("--episodes", type=int, help="only the first ones of each split, for a quick look")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--visualize", type=int, default=0, metavar="N",
                        help="film the first N episodes of each split, and draw a map of the solved goals")
    parser.add_argument("--output", help="default: benchmark_results/<name of the policy>/<task>.json")
    options = parser.parse_args()
    results = benchmark(options.task, options.policy, options.episodes, options.seed, options.output,
                        options.visualize)
    for split, result in results.items():
        print(f"{split}: success {100 * result['success_rate']:.0f}%, reward {result['reward']:.0f}")
    for name, x in results["ood"].get("by_distance", {}).items():
        print(f"  {name}, goals {x['distance'][0]:.2f} to {x['distance'][1]:.2f} away: {100 * x['success_rate']:.0f}%")
