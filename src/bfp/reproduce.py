"""The command bfp-reproduce: repeats the experiments of the paper and compares the results."""
import argparse
import json
import shlex
import statistics
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .checkpoint import load_checkpoint
from .commands import ROOT, SPLITS, compose_config, run_diagnostics, run_evaluation, run_training

TRAINED = Path("runs", "reproduce")  # only --train writes here, so it never touches the results of bfp-train


# --- The paper's runs in reproduce/ -----------------------------------------------------------------------------

def load_experiments():
    return yaml.safe_load((ROOT / "reproduce" / "experiments.yaml").read_text())


def load_runs(task):
    return yaml.safe_load((ROOT / "reproduce" / "runs" / f"{task}.yaml").read_text())


@dataclass
class PaperRun:
    """One seed of a setting in reproduce/runs/<task>.yaml."""
    name: str  # <task>/<obs>/<setting>_s<seed>
    policy: str  # the run that trains the policy. It is another one if only the test is different
    training: list  # what to write after `bfp-train` for this policy
    test: dict  # changes of the config for the test
    paper: dict  # results in the paper, and which checkpoint and episodes they come from

    @property
    def splits(self):
        return [split for split in SPLITS if split in self.paper]


def load_run_of_paper(name, runs=None):
    task, setting = name.split("/", 1)
    setting, seed = setting.rsplit("_s", 1)
    runs = runs or load_runs(task)
    block = runs[setting]
    paper, trained = block["seeds"][int(seed)], block.get("policy", setting)
    config, source = runs[trained]["config"], runs[trained]["seeds"][int(seed)]
    save = [f"training.save_steps=[{source['step']}]"] if "step" in source else []
    return PaperRun(name, f"{task}/{trained}_s{seed}", [f"task={task}", f"seed={seed}", *config.split(),
                    *source.get("extra", "").split(), *save], block.get("test", {}), paper)


def runs_of(experiment, only=""):
    """All runs of an experiment with `only` in their name."""
    for task, settings in experiment["runs"].items():
        runs = load_runs(task)
        names = [f"{task}/{setting}_s{seed}" for setting in settings for seed in runs[setting]["seeds"]]
        yield from (load_run_of_paper(name, runs) for name in names if only in name)


# --- Training and testing ---------------------------------------------------------------------------------------

def trained_checkpoint(name, device):
    """The checkpoint of a policy of the paper that --train has trained, now or earlier with the same settings."""
    checkpoint = TRAINED / f"{name}.safetensors"
    run, changes = load_run_of_paper(name), []
    for change in run.training:
        start = "scorer_from=checkpoints/"  # this run uses the anchor policy of another one
        if change.startswith(start):
            other = change[len(start):-len(".safetensors")].replace("${seed}", name.rsplit("_s", 1)[1])
            change = f"scorer_from={trained_checkpoint(other, device)}"
        changes.append(change)
    config = compose_config([*changes, f"output={checkpoint.with_suffix('')}", f"device={device}", "overwrite=true"])
    if checkpoint.exists():
        before = load_checkpoint(checkpoint)["config"]
        changed = [x for x in {**config, **before} if config.get(x) != before.get(x)
                   and x not in ("name", "device", "overwrite")]
        if changed:
            raise FileExistsError(f"{checkpoint} was trained with other settings of {', '.join(changed)}. Move it away "
                                  "to train this policy again")
        return checkpoint
    print(f"training {name}", flush=True)
    last = run_training(config)
    step = run.paper.get("step")
    (last.with_name(f"step_{step}.safetensors") if step else last).replace(checkpoint)
    return checkpoint


def results_of(run, checkpoint, device):
    """The results of a checkpoint in the test of the paper, from the result file if it already has them."""
    settings = {"splits": run.splits, "num_episodes": run.paper.get("episodes"), "overrides": run.test}
    file = checkpoint.with_name(f"{Path(run.name).name}.json")
    if file.exists() and file.stat().st_mtime >= checkpoint.stat().st_mtime:
        stored = json.loads(file.read_text())
        if stored["settings"] == {**settings, "seed": None}:
            return stored["results"]
    return run_evaluation(checkpoint, device=device, output=file, **settings)


def diagnostics_of(checkpoint, unseen, device):
    """The measurements without a simulator, from the result file if it already has them."""
    file = checkpoint.with_name(f"{checkpoint.stem}_diagnostics.json")
    if file.exists() and file.stat().st_mtime >= checkpoint.stat().st_mtime:
        stored = json.loads(file.read_text())
        if "ood" in stored or not unseen:
            return stored
    return run_diagnostics(checkpoint, unseen, device, file)


def main():
    parser = argparse.ArgumentParser(description="Repeats the experiments of the paper and compares the results. It "
                                     "tests the released checkpoints, or with --train it first trains new ones.")
    parser.add_argument("experiment", nargs="?", help="without it: list all experiments")
    parser.add_argument("--only", default="", help="only runs with this text in their name, such as push_cube_d0/state")
    parser.add_argument("--train", action="store_true", help=f"train the policies again, in {TRAINED}/")
    parser.add_argument("--show", action="store_true", help="only show the commands for the training")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    experiments = load_experiments()
    if args.experiment is None:
        for name, x in experiments.items():
            print(f"{name:18}{len(list(runs_of(x))):4} runs  {x['title']}")
        return
    if args.experiment not in experiments:
        parser.error(f"unknown experiment, choose from {', '.join(experiments)}")
    runs = list(runs_of(experiments[args.experiment], args.only))
    if not runs:
        parser.error(f"no run of this experiment has {args.only!r} in its name")
    if args.show:
        for policy, training in {run.policy: run.training for run in runs}.items():
            print(shlex.join(["bfp-train", *training, f"output=runs/{policy}"]))
        return
    measure = experiments[args.experiment].get("measure")  # None: rollouts
    if not args.train and not measure:
        runs = [run for run in runs if run.splits]
    if not runs:
        parser.error("these runs have no simulator. With --train, their policies are trained")
    results, failed, left_out = {}, [], []
    try:
        for run in runs:
            try:
                checkpoint = Path("checkpoints", f"{run.policy}.safetensors")
                if args.train:
                    checkpoint = trained_checkpoint(run.policy, args.device)
                if measure:
                    results[run.name] = diagnostics_of(checkpoint, measure == "extrapolation", args.device)
                elif run.splits:
                    results[run.name] = results_of(run, checkpoint, args.device)
            except Exception as error:  # go on with the other runs
                package = (getattr(error, "name", None) or "bfp").split(".")[0]
                if isinstance(error, ModuleNotFoundError) and package not in ("bfp", "domains"):
                    print(f"left out {run.name}, this environment does not have the package {package}", flush=True)
                    left_out.append(run.name)
                    continue
                traceback.print_exc()
                print(f"FAILED {run.name}", flush=True)
                failed.append(run.name)
    finally:
        if results:
            show = {None: table, "flow_error": flow_error_table, "extrapolation": extrapolation_table}[measure]
            print(show(results, experiments[args.experiment].get("paper") or {run.name: run.paper for run in runs}))
    if left_out:
        print(f"{len(left_out)} of {len(runs)} runs were left out. Use the environment of their task, see the README")
    if len(left_out) == len(runs):
        sys.exit(1)
    if failed:
        sys.exit(f"{len(failed)} of {len(runs)} runs failed, see above: {', '.join(failed)}")


# --- Results ----------------------------------------------------------------------------------------------------

def scores(task, result):
    """What the paper reports: success in percent and scaled reward, or for the toy problems NW2 and balance error."""
    if "nw2" in result:
        return result["nw2"], result["balance"]
    return 100 * result["success_rate"], scaled_reward(task, result["mean_return"])


def scaled_reward(task, mean_return):
    if mean_return is None:
        return None
    low, high = yaml.safe_load((ROOT / "reproduce" / "reward_range.yaml").read_text())[task]
    return 100 * (mean_return - low) / (high - low)


def table(results, paper):
    """For each setting the mean over its seeds, as stored for the paper and now, and success (or NW2) of each seed."""
    settings = {}
    for name in results:
        settings.setdefault(name.rsplit("_s", 1)[0], []).append(name)
    width = max(map(len, settings)) + 2
    names = ("NW2", "balance") if any("nw2" in x for result in results.values() for x in result.values()) else (
        "success", "reward")
    lines = [f"{'':{width + 9}}{names[0]:>14}{names[1]:>14}   {names[0]} of each seed",
             f"{'':{width}}{'split':9}" + f"{'stored':>8}{'now':>6}" * 2 + "   stored, now"]
    for setting, seeds in settings.items():
        task = setting.split("/")[0]
        for split in SPLITS:
            there = [seed for seed in seeds if split in paper[seed]]
            if there:
                now = [scores(task, results[seed][split]) for seed in there]
                then = [(first, second if "nw2" in results[seed][split] else scaled_reward(task, second))
                        for seed in there for first, second in [paper[seed][split]]]
                means = "".join(f"{'-' if None in old else format(statistics.mean(old), '.3g'):>8}"
                                f"{statistics.mean(new):6.3g}" for old, new in zip(zip(*then), zip(*now)))
                each = "  ".join(f"{'-' if old is None else format(old, '.3g')}, {new:.3g}"
                                 for (old, _), (new, _) in zip(then, now))
                lines.append(f"{setting:{width}}{split:9}{means}   {each}")
    return "\n".join(lines)


def flow_error_table(results, paper):
    """Table 16: the median flow error over the held-out steps, times 1000, for each seed."""
    note = "The paper measured the last weights. The new values are lower, because they belong to the averaged ones."
    settings = {}
    for name, x in results.items():
        pair = f"{paper[name]['flow_error']:.3g}, {1000 * statistics.median(x['in_dist']['flow_error']):.3g}"
        settings.setdefault(name.rsplit("_s", 1)[0], []).append(pair)
    width = max(map(len, settings)) + 2
    return "\n".join([f"{'':{width}}paper, now for each seed (flow error x 1000)"] + [
        f"{setting:{width}}" + "  ".join(pairs) for setting, pairs in settings.items()] + [note])


def extrapolation_table(results, paper):
    """Figure 5a: do the measurements tell which checkpoints and which steps have a high error on unseen goals?"""
    pools, steps = {}, []
    for name, x in results.items():
        task, obs, setting = name.split("/")
        method, stage = f"{setting.rsplit('_s', 1)[0]}_".split("_", 1)  # stage: when during the training
        errors = tuple(statistics.mean(x[split]["flow_error"]) for split in ("in_dist", "ood"))
        pools.setdefault(method, {}).setdefault((task, obs), []).append((stage, errors))
        if method == "bfp" and not stage:
            steps.append(ranks_by_quintile([(x["ood"]["coverage"], x["ood"]["flow_error"])]))
    lines = ["Percentile rank of the flow error on unseen goals, for each fifth from low to high:"]

    def show(label, key, ranks):
        for which, values in ("paper", paper[key]), ("now", ranks):
            lines.append(f"{label:34}{which:6}" + "".join(f"{x:6.2f}" for x in values))

    for method, groups in pools.items():  # the paper compares checkpoints of several stages, on the MuJoCo tasks
        groups = [[errors for _, errors in group] for group in groups.values() if len({s for s, _ in group}) > 1]
        if groups:
            show(f"{method}, by the held-out flow error", method, ranks_by_quintile([tuple(zip(*x)) for x in groups]))
    if steps:
        show("bfp, by the residual's coverage", "coverage", np.median(steps, axis=0))
    return "\n".join([*lines, "The paper's values belong to other checkpoints, see docs/reproduce.md."])


def ranks_by_quintile(groups):
    """Mean percentile rank of y in each fifth of the percentile ranks of x. The ranks are taken within each group."""
    x, y = (np.concatenate([percentile_ranks(group[i]) for group in groups]) for i in (0, 1))
    fifth = np.digitize(x, np.linspace(0, 1, 6)[1:-1])
    return [y[fifth == i].mean() if (fifth == i).any() else np.nan for i in range(5)]


def percentile_ranks(values):
    """From 1/n for the smallest one to 1. Equal values share their mean rank."""
    _, which, count = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[which] / len(values)


if __name__ == "__main__":
    main()
