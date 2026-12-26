"""Files with the start and the goal of every test episode."""
from pathlib import Path

import numpy as np


def load_conditions(file):
    """{split: list of conditions}, see `reset` of the environments in domains/*/tasks.py."""
    conditions = {}
    with np.load(file) as data:
        for path in data.files:  # such as ood/3/goal
            split, i, *names, last = path.split("/")
            episodes = conditions.setdefault(split, {})
            block = episodes.setdefault(int(i), {})
            for name in names:
                block = block.setdefault(name, {})
            block[last] = data[path]
    return {split: [episodes[i] for i in sorted(episodes)] for split, episodes in conditions.items()}


def save_conditions(file, conditions):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, **{
        f"{split}/{i}/{path}": x for split, episodes in conditions.items() for i, condition in enumerate(episodes)
        for path, x in arrays(condition)})


def arrays(block, prefix=""):
    """(path, array) of all arrays in nested dicts."""
    for name, x in block.items():
        yield from arrays(x, f"{prefix}{name}/") if isinstance(x, dict) else [(prefix + name, np.asarray(x))]
