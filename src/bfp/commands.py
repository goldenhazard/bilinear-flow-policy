"""The commands bfp-train, bfp-eval, bfp-diagnose and bfp-phases.

Their configs are in configs/ and domains/*/configs/.
"""
import csv
import itertools
import json
import os
import re
import sys
from pathlib import Path

import hydra
import numpy as np
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.errors import HydraException
from omegaconf import OmegaConf

from .checkpoint import load_checkpoint, save_checkpoint
from .data import Demonstrations, use_features
from .diagnostics import diagnose
from .experiment import Experiment, build
from .policies import FlowPolicy
from .policies.flow import AnchoredFlowPolicy
from .rollout import Environment, evaluate, load_conditions, save_map, save_video, summarize
from .seed import set_seed

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = str(ROOT / "configs")
SPLITS = ("in_dist", "ood")
os.environ["BFP_ROOT"] = str(ROOT)  # configs/train.yaml finds the tasks of all domains with it
OmegaConf.register_new_resolver("suffix", lambda text: "_" + re.sub(r"[^\w.]+", "-", text).strip("-") if text else "",
                                replace=True)  # makes the changes on the command line a part of the run's name


def compose_config(changes):
    """The config of `bfp-train` with these changes."""
    with initialize_config_dir(CONFIGS, version_base="1.3"):
        config = compose("train", changes, return_hydra_config=True)
    HydraConfig.instance().set_config(config)  # the name of a run depends on it
    OmegaConf.set_struct(config, False)
    del config["hydra"]
    return OmegaConf.to_container(config, resolve=True)


# --- Training ---------------------------------------------------------------------------------------------------

def train():
    hydra.main(version_base="1.3", config_path=CONFIGS, config_name="train")(
        lambda config: run_training(OmegaConf.to_container(config, resolve=True)))()


def run_training(config):
    """Train a policy. Returns its last checkpoint."""
    config = dict(config)
    output, overwrite = Path(config["output"]), config.pop("overwrite")
    if not overwrite and any(output.glob("step_*.safetensors")):
        raise FileExistsError(f"{output} has the checkpoints of another run, use output=<folder> or overwrite=true")
    set_seed(config["seed"])
    run = Experiment(config, load_demos(config), config["device"])

    def file(step):
        return output / f"step_{step}.safetensors"

    def save(step, weights):
        save_checkpoint(file(step), config, step, weights, run.anchors.state_dict() if run.anchors else None)
        print(f"saved {file(step)}")

    with Log(output / "log.csv") as log:
        run.train(save=save, log=log)
    return file(config["training"]["num_steps"])


def load_demos(config):
    data = config["data"]
    demos = Demonstrations.load(data["file"], cameras_of(config), action_horizon=config["action_horizon"],
                                device=config["device"])
    if data["goal_features"]:
        with np.load(data["goal_features"]) as features:
            demos.obs["goal_repr"] = np.repeat(features["demos"], demos.obs_lengths, axis=0)
    return demos


def cameras_of(config):
    """The cameras whose images the policy sees."""
    if config["obs"] is None:  # EquiDP
        return [x for x in map(config["policy"].get, ("image_key", "wrist_key")) if x]
    return config["obs"]["cameras"]


class Log:
    """Writes the mean of all logged values of every `every` steps as one line of a table."""

    def __init__(self, file, every=1000):
        self.path, self.every, self.kept, self.writer = Path(file), every, [], None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w", newline="")
        return self

    def __exit__(self, *error):
        self.write()  # the last steps, if they are fewer than `every`
        self.file.close()

    def __call__(self, step, values):
        self.step = step + 1
        self.kept.append(values)
        if self.step % self.every == 0:
            self.write()

    def write(self):
        if not self.kept:
            return
        names = list(dict.fromkeys(name for line in self.kept for name in line))
        means = {name: mean([line[name] for line in self.kept if name in line]) for name in names}
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, ["step", *names], extrasaction="ignore")
            self.writer.writeheader()
        self.writer.writerow({"step": self.step, **means})
        self.file.flush()
        print(f"step {self.step}: " + ", ".join(f"{name} {value:.4g}" for name, value in means.items()), flush=True)
        self.kept = []


def mean(values):
    values = [x for x in values if x == x]  # without NaN
    return sum(values) / len(values) if values else float("nan")


# --- Phase estimators -------------------------------------------------------------------------------------------

def label_phases():
    """bfp-phases task=push_cube_d1 phases=sarm: takes the same changes of the config as bfp-train."""
    if any(change in ("-h", "--help") for change in sys.argv[1:]) or not sys.argv[1:]:
        print("bfp-phases task=<task> phases=<sarm or car>   writes data/<task>/phases_<sarm or car>.npz\n"
              "overwrite=true replaces this file. All other settings are those of bfp-train")
        return
    try:
        estimate_phases(compose_config(sys.argv[1:]))
    except (HydraException, ValueError, OSError) as error:
        sys.exit(f"Error: {error}")


def estimate_phases(config):
    """Write the estimated phases of all demonstrations. If the estimator has no weights yet, train it first."""
    if "estimator" not in (config["phases"] or {}):
        raise ValueError("choose an estimator with phases=sarm or phases=car")
    phases, rule = build(config["phases"]), config["task"]["phases"].get("state")
    if rule is None:
        raise ValueError(f"{config['task']['name']} has no hand-written rule, and the estimators need its phases")
    if phases.estimator.camera not in cameras_of(config):
        raise ValueError("the estimators see the images, use obs=image")
    if phases.file.exists() and not config["overwrite"]:
        raise FileExistsError(f"{phases.file} exists already. overwrite=true replaces it")
    demos, rule = load_demos(config), build(rule)
    if hasattr(phases.estimator, "train"):
        if phases.estimator.file.exists():
            print(f"using the trained estimator in {phases.estimator.file}. Without this file, a new one is trained")
        else:
            phases.estimator.train(demos.split(config["data"]["val_share"])[0], rule)
    phases.estimate(demos, rule.num_phases)
    print(f"wrote {phases.file}")


# --- Evaluation -------------------------------------------------------------------------------------------------

def evaluate_checkpoint():
    hydra.main(version_base="1.3", config_path=CONFIGS, config_name="eval")(
        lambda config: print_success(run_evaluation(**OmegaConf.to_container(config, resolve=True))))()


def print_success(results):
    names = {"in_dist": "seen goals", "ood": "unseen goals"}
    for split, x in results.items():
        if "success_rate" in x:  # not for a toy problem
            print(f"{names.get(split, split)} ({split}): {100 * x['success_rate']:.0f}% success, "
                  f"mean return {x['mean_return']:.1f}")


def run_evaluation(checkpoint, splits=SPLITS, num_episodes=None, seed=None, device="cuda", output=None, overrides=None,
                   visualize=0):
    """Test a checkpoint in the simulator of its task. Returns {split: summary} and writes it to a file.

    visualize: see configs/eval.yaml.
    """
    settings = {"splits": list(splits), "num_episodes": num_episodes, "seed": seed, "overrides": overrides or {}}
    run = load_run(checkpoint, device, overrides, seed)
    conditions = load_test_episodes(run.config)
    if not splits or not set(splits) <= set(conditions):
        raise ValueError(f"splits={list(splits)} should be from {list(conditions)}")
    conditions = {split: conditions[split][:num_episodes] for split in splits}
    if "environment" not in run.config["task"]:
        raise ValueError(f"there is no simulator of {run.config['task']['name']}")
    task = build(run.config["task"]["environment"])
    output = Path(output or Path(checkpoint).with_suffix(".json"))
    if isinstance(task, Environment):
        episodes = evaluate(task, run.policy, conditions, run.anchors, log=show,
                            seed=run.config["seed"] if seed is None else seed,
                            exec_horizon=run.config["evaluation"]["exec_horizon"],
                            **film(task, run.config["task"]["cameras"], visualize, cameras_of(run.config)))
        results = {split: summarize(x) for split, x in episodes.items()}
    else:  # a toy problem
        if seed is not None or {"evaluation", "anchors"} & set(overrides or {}):
            raise ValueError("a toy problem has a fixed test. A seed and changes of evaluation or anchors do nothing")
        if visualize:
            raise ValueError("python -m domains.toy_problem.figure draws the toy problems, not visualize")
        results = {split: task.test(run.policy, run.demos, x) for split, x in conditions.items()}
        print(results)
    write(output, {"settings": settings, "results": results})
    if visualize:
        goals = demonstrated_goals(run.config["data"]["file"], run.config["data"]["num_demos"])
        save_report(output, episodes, goals, f"{output.stem} on {run.config['task']['name']}")
    return results


def film(env, cameras, num_videos, policy_cameras=()):
    """The settings of `evaluate` that film the first episodes of each split. policy_cameras: what the policy sees."""
    if not num_videos or not cameras:
        return {}
    if not policy_cameras:
        env.render(cameras[0])  # the first rendering of MuJoCo updates the simulation, so do it before the episodes
    return {"camera": cameras[0], "num_videos": num_videos}


def demonstrated_goals(file, num_demos=None):
    """The goal at the start of each demonstration. The cube that is the goal of StackCube can move later."""
    demos = Demonstrations.load(file)
    return demos.obs["goal"][demos.first_obs[:num_demos]] if "goal" in demos.obs else None


def save_report(output, episodes, demo_goals, title):
    """Write the video and the map of an evaluation next to its result file `output`."""
    if any("video" in episode for x in episodes.values() for episode in x):
        file = output.with_name(f"{output.stem}_rollouts.gif")
        save_video(file, episodes)
        print(f"wrote {file}")
    if demo_goals is not None:
        file = output.with_name(f"{output.stem}_goals.png")
        save_map(file, episodes, demo_goals, title)
        print(f"wrote {file}")


def diagnose_checkpoint():
    hydra.main(version_base="1.3", config_path=CONFIGS, config_name="diagnose")(
        lambda config: run_diagnostics(**OmegaConf.to_container(config, resolve=True)))()


def run_diagnostics(checkpoint, unseen=True, device="cuda", output=None):
    """Measure the flow error and the residual coverage of a checkpoint, without a simulator. See `bfp.diagnostics`."""
    run = load_run(checkpoint, device, {"evaluation": {"all_anchors": False}})
    if not isinstance(run.policy, (FlowPolicy, AnchoredFlowPolicy)):
        raise ValueError(f"{type(run.policy).__name__} has no flow error, only bfp, flow and concat do")
    if hasattr(getattr(run.anchors, "phases", None), "estimator"):
        raise ValueError("bfp-diagnose needs phases=rule or phases=none. It has no images for a phase estimator")
    if not len(run.val_set):
        raise ValueError("this run has kept no demonstrations for validation")
    results = diagnose(run, load_unseen_demos(run) if unseen else None)
    print_diagnostics(results)
    write(output or Path(checkpoint).with_name(f"{Path(checkpoint).stem}_diagnostics.json"), results)
    return results


def print_diagnostics(results):
    names = {"in_dist": "held-out demonstrations (in_dist)", "ood": "unseen goals (ood)"}
    for split, x in results.items():
        error = np.array(x["flow_error"])
        print(f"{names[split]}: flow error {np.median(error):.3g}, median of {len(error)} steps")
        if "coverage" in x:
            fifths = np.array_split(error[np.argsort(x["coverage"], kind="stable")], 5)
            print("  from the least to the best covered fifth of these steps: "
                  + ", ".join(f"{np.median(fifth):.3g}" for fifth in fifths))


def load_unseen_demos(run):
    """Demonstrations of the expert for goals outside the training range. No policy was trained on them."""
    data = run.config["data"]
    file = Path(data["file"])
    demos = Demonstrations.load(file.with_name(file.name.replace("demos", "demos_ood", 1)), cameras_of(run.config),
                                action_horizon=run.config["action_horizon"], device=run.device)
    if data["image_size"]:
        demos.shrink_images(data["image_size"])
    elif run.encoder and run.encoder.frozen:
        use_features(demos, run.encoder, data["features"])
    demos.parts = run.policy.obs_parts
    return demos


def write(file, content):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_name(f"{file.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(content, indent=1))
    partial.replace(file)
    print(f"\nwrote {file}")


def load_run(checkpoint, device="cuda", overrides=None, seed=None):
    """The run of a checkpoint, ready for rollouts with its `policy` and `anchors`. Reads the demonstrations, too."""
    saved = load_checkpoint(checkpoint)
    fixed = [name for name in overrides or {} if name not in ("evaluation", "anchors", "policy", "data", "task")]
    fixed += [f"task.{name}" for name in (overrides or {}).get("task", {}) if name != "environment"]
    if fixed:
        raise ValueError(f"after the training, a change of {fixed} has no effect. Possible are changes of evaluation, "
                         "anchors, policy, data and task.environment")
    config = {**change(saved["config"], overrides or {}), "device": device}
    set_seed(config["seed"] if seed is None else seed)
    run = Experiment(config, load_demos(config), device, all_anchors=config["evaluation"]["all_anchors"])
    run.load(saved)
    return run


def change(config, changes, place="overrides"):
    """`config` with some entries changed. Only the options of a class can be new, because it knows its options."""
    config = dict(config)
    for name, value in changes.items():
        if name not in config and "_target_" not in config:
            raise KeyError(f"{place}.{name} does not exist, only {list(config)}")
        if isinstance(value, dict) and isinstance(config.get(name), dict) and "_target_" not in value:
            value = change(config[name], value, f"{place}.{name}")
        config[name] = value
    return config


def load_test_episodes(config):
    """{split: list of conditions}, each with its number and, if the policy sees them, features of the goal image."""
    data = config["data"]
    conditions = load_conditions(data["conditions"])
    for number, condition in enumerate(itertools.chain(*conditions.values())):
        condition["number"] = number
    if data["goal_features"]:
        with np.load(data["goal_features"]) as features:
            for split, starts in conditions.items():
                if len(starts) != len(features[split]):
                    raise ValueError(f"{data['conditions']} has {len(starts)} episodes of {split}, but "
                                     f"{data['goal_features']} has goals for {len(features[split])}")
                conditions[split] = [{**condition, "constant": {"goal_repr": x}}
                                     for condition, x in zip(starts, features[split])]
    return conditions


def show(split, episodes):
    success = sum(bool(e["success"][-1]) for e in episodes)
    print(f"\r{split}: {success} of {len(episodes)} episodes solved", end="", flush=True)
