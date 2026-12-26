"""Draws samples of the trained policies, as in Figure 17:  python -m domains.toy_problem.figure [checkpoints/toy]"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bfp.commands import load_run
from bfp.seed import set_seed

from .problems import PROBLEMS, RANGES, ToyProblem

COLUMNS = {"bfp": ("BFP", "tab:red"), "flow": ("Flow", "tab:purple"), "bt": ("BT", "tab:orange")}


def main(folder="checkpoints/toy", output="toy_samples.png", num_samples=20):
    x = np.arange(RANGES["in_dist"][0], RANGES["ood"][1], 0.05)
    figure, axes = plt.subplots(len(PROBLEMS), 4, figsize=(12, 7), sharex=True, sharey="row", squeeze=False)
    for row, name in zip(axes, PROBLEMS):
        runs = {method: load_run(Path(folder, name, f"{method}_s0.safetensors"), "cpu") for method in COLUMNS}
        demos, task = runs["bfp"].demos, ToyProblem(name)
        row[0].plot(demos.obs["x"][:, 0], demos.actions[:, 0], ".", color="gray", ms=1, alpha=0.3)
        row[0].set(title="training data", ylabel=name)
        for axis, (method, (title, color)) in zip(row[1:], COLUMNS.items()):
            set_seed(0)
            y = [task.ask(runs[method].policy.eval(), demos, v, num_samples) for v in x]
            axis.plot(np.repeat(x, num_samples), np.ravel(y), ".", color=color, ms=1, alpha=0.3)
            axis.set_title(title)
        for axis in row:
            axis.plot(x, task.answers(x).T, "k", lw=0.6)
            axis.axvline(RANGES["ood"][0], color="k", ls=":", lw=1)  # the training data ends here
    figure.tight_layout()
    figure.savefig(output, dpi=200)
    print(f"wrote {output}")


if __name__ == "__main__":
    main(*sys.argv[1:])
