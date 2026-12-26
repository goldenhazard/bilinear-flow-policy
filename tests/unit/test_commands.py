"""The commands bfp-train, bfp-eval and bfp-reproduce, their configs, and the list of the paper's runs."""
import importlib
import json
import os
import shlex
import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("hydra")
pytest.importorskip("safetensors")
from bfp import experiment  # noqa: E402
from bfp.checkpoint import load_checkpoint  # noqa: E402
from bfp.commands import (  # noqa: E402
    ROOT, Log, change, compose_config, estimate_phases, film, load_demos, load_run, load_test_episodes,
    print_diagnostics, print_success, run_diagnostics, run_evaluation, run_training, save_report)
from bfp.data import Demonstrations  # noqa: E402
from bfp.experiment import Experiment  # noqa: E402
from bfp.reproduce import (  # noqa: E402
    load_experiments, load_run_of_paper, load_runs, main, runs_of, table)
from bfp.rollout import Environment, Observation, load_conditions, save_conditions  # noqa: E402
from domains.mujoco_based_sim.tasks import MuJoCoTask  # noqa: E402

TASKS = sorted(file.stem for file in (ROOT / "reproduce" / "runs").glob("*.yaml"))


class Reach(Environment):
    """Move a point to a goal, the state of PushCube has the same parts."""
    horizon, action_low, action_high = 5, np.full(4, -1.0), np.full(4, 1.0)

    def __init__(self, strength=1):
        self.strength = strength

    def reset(self, condition):
        self.place, self.goal = np.zeros(4), condition["goal"]
        return self.observation()

    def observation(self):
        parts = {"proprio": self.place, "object": self.place[:3], "goal": self.goal}
        return Observation(parts, self.render)

    def render(self, camera):
        return np.full((8, 8, 3), 100, np.uint8)

    def step(self, action):
        self.place = self.place + self.strength * action
        distance = np.abs(self.place[:3] - self.goal).max()
        return self.observation(), -distance, distance < 0.1


@pytest.fixture
def small_task(tmp_path, monkeypatch):
    """Overrides for a task with ten short demonstrations."""
    monkeypatch.setattr("bfp.experiment.MODULES", (*experiment.MODULES, __name__))
    random = np.random.default_rng(0)
    demos = [{"obs": {name: random.normal(size=(12, n)).astype(np.float32) for name, n in (
        ("proprio", 4), ("object", 3), ("goal", 3))}, "action": random.uniform(-1, 1, size=(12, 4))} for _ in range(10)]
    Demonstrations.from_list(demos).save(tmp_path / "demos.npz")
    save_conditions(tmp_path / "conditions.npz", {s: [{"goal": np.full(3, i)} for i in range(3)]
                                                  for s in ("in_dist", "ood")})
    return ["task=push_cube_d1", "obs=state", "device=cpu", "training.num_steps=4", "training.save_steps=[2]",
            f"data.file={tmp_path}/demos.npz", f"data.conditions={tmp_path}/conditions.npz", "data.val_share=0.1",
            "action_horizon=4", f"task.environment._target_={__name__}.Reach", f"output={tmp_path}/run"]


ONE_DEMO = ["method=bfp", "phases=none", "anchors.demos_per_query=1"]


def trained(changes):
    return run_training(compose_config(changes))


def returns(checkpoint, **options):
    return run_evaluation(checkpoint, device="cpu", **options)["ood"]["mean_return"]


@pytest.mark.parametrize("method", [["method=flow"], ["method=bt"], ONE_DEMO])
def test_train_and_evaluate(small_task, method):
    last = trained([*small_task, *method])
    assert last.name == "step_4.safetensors" and last.with_name("step_2.safetensors").exists()
    results = run_evaluation(last, device="cpu", num_episodes=2)
    assert list(results) == ["in_dist", "ood"] and results["ood"]["num_episodes"] == 2
    assert json.loads(last.with_suffix(".json").read_text()) == {
        "settings": {"splits": ["in_dist", "ood"], "num_episodes": 2, "seed": None, "overrides": {}},
        "results": results}
    again = run_evaluation(last, splits=["ood"], device="cpu", output=last.with_name("again.json"), num_episodes=2)
    assert again == {"ood": results["ood"]}
    assert not list(last.parent.glob("*.partial"))


def test_visualize(small_task):
    pytest.importorskip("matplotlib")
    last = trained([*small_task, "method=flow"])
    results = run_evaluation(last, device="cpu")
    assert not list(last.parent.glob("*.gif"))
    assert run_evaluation(last, device="cpu", visualize=2) == results
    assert {file.name for file in last.parent.glob("step_4_*")} == {"step_4_rollouts.gif", "step_4_goals.png"}
    episodes = {"ood": [{"obs": {"goal": np.zeros((2, 3))}, "success": np.array([True])}]}
    save_report(last.with_name("no_camera.json"), episodes, np.ones((3, 3)), "")
    assert [file.name for file in last.parent.glob("no_camera*")] == ["no_camera_goals.png"]


def test_the_first_rendering_is_not_in_an_episode():
    """Except if the policy sees images. Then this rendering is a part of its results without a video, too."""
    env = Reach()
    env.render = lambda camera, seen=[]: seen.append(camera) or seen
    assert film(env, ["corner"], 0) == film(env, [], 3) == {}
    assert film(env, ["corner"], 3, ["corner"]) == {"camera": "corner", "num_videos": 3} and env.render("x") == ["x"]
    assert film(env, ["corner"], 3) == {"camera": "corner", "num_videos": 3} and env.render("x") == ["x", "corner", "x"]


def test_a_missing_checkpoint_names_the_download():
    with pytest.raises(FileNotFoundError, match="bfp-download checkpoints"):
        load_checkpoint("checkpoints/push_cube_d1/image/none_s0.safetensors")


def test_the_diagnostics_are_printed(capsys):
    print_diagnostics({"in_dist": {"flow_error": [0.1, 0.3, 0.2]},
                       "ood": {"flow_error": [5, 4, 3, 2, 1], "coverage": [0.5, 0.1, 0.2, 0.3, 0.4]}})
    assert capsys.readouterr().out.splitlines() == [
        "held-out demonstrations (in_dist): flow error 0.2, median of 3 steps",
        "unseen goals (ood): flow error 3, median of 5 steps",
        "  from the least to the best covered fifth of these steps: 4, 3, 2, 1, 5"]


def test_the_success_is_printed_for_each_split(capsys):
    print_success({"in_dist": {"success_rate": 0.99, "mean_return": 772.24},
                   "ood": {"success_rate": 0.5, "mean_return": 1}})
    assert capsys.readouterr().out.splitlines() == [
        "seen goals (in_dist): 99% success, mean return 772.2", "unseen goals (ood): 50% success, mean return 1.0"]
    print_success({"ood": {"nw2": 0.1}})  # a toy problem
    assert not capsys.readouterr().out


def test_the_evaluated_policy_is_the_trained_one(small_task, monkeypatch):
    runs = []
    monkeypatch.setattr("bfp.commands.Experiment", lambda *a, **k: runs.append(Experiment(*a, **k)) or runs[-1])
    last = trained([*small_task, *ONE_DEMO])
    run_evaluation(last, device="cpu", num_episodes=1)
    before, after = (run.policy.weights() for run in runs)
    assert before.keys() == after.keys() and all(torch.equal(before[name], after[name]) for name in before)
    before, after = (run.anchors.state_dict() for run in runs)
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert [len(run.anchors.lengths) for run in runs] == [9, 10]  # rollouts also use the validation demonstrations


def test_options_of_the_evaluation_have_an_effect(small_task):
    last = trained([*small_task, "method=flow"])
    normal = returns(last)
    assert returns(last, seed=0) == normal != returns(last, seed=1)
    assert returns(last, overrides={"evaluation": {"exec_horizon": 2}}) == normal  # half of the predicted actions
    assert returns(last, overrides={"evaluation": {"exec_horizon": 1}}) != normal
    assert returns(last, overrides={"policy": {"num_inference_steps": 3}}) != normal
    last = trained([*small_task, *ONE_DEMO, "overwrite=true"])
    run = load_run(last, "cpu", {"evaluation": {"all_anchors": False}, "anchors": {"window": 0.5}})
    assert len(run.anchors.lengths) == 9 and run.config["anchors"]["window"] == 0.5


@pytest.mark.parametrize("overrides, error, words", [
    ({"evaluation": {"exec_horizn": 1}}, KeyError, "overrides.evaluation.exec_horizn does not exist"),
    ({"phases": None}, ValueError, r"\['phases'\] has no effect"),
    ({"task": {"cameras": ["corner"]}}, ValueError, "task.cameras"),
    ({"policy": {"num_smples": 1}}, TypeError, "num_smples"),
])
def test_overrides_without_effect_are_refused(small_task, overrides, error, words):
    last = trained([*small_task, "method=flow"])
    with pytest.raises(error, match=words):
        run_evaluation(last, device="cpu", overrides=overrides)


def test_unknown_splits(small_task):
    last = trained([*small_task, "method=flow"])
    for splits in (["odd"], ["ood", "odd"], []):
        with pytest.raises(ValueError, match="should be from"):
            run_evaluation(last, device="cpu", splits=splits)


def test_a_run_does_not_replace_another_one(small_task):
    file = trained([*small_task, "method=flow"])
    before = file.read_bytes()
    with pytest.raises(FileExistsError, match="overwrite=true"):
        trained([*small_task, "method=flow", "seed=1"])
    assert file.read_bytes() == before
    assert trained([*small_task, "method=flow", "seed=1", "overwrite=true"]).read_bytes() != before
    assert "overwrite" not in load_checkpoint(file)["config"]


def test_names_of_runs():
    def name(*changes):
        return compose_config(["task=push_cube_d1", *changes])["name"]
    assert name("seed=3", "obs=state", "method=flow", "device=cpu") == "push_cube_d1_state_flow_s3"
    names = [name(*x) for x in (["anchors=sync"], ["anchors=uniform"], ["++policy.rank=3", "anchors=sync"],
                                ["data.file=/a/b.npz"], ["obs.low_dim=[goal]"])]
    assert names[0] == "push_cube_d1_image_bfp_s0_anchors-sync" and len(set(names)) == 5
    assert all(set(x) <= set("abcdefghijklmnopqrstuvwxyz0123456789_-.") for x in names)
    assert compose_config(["anchors=sync"])["output"] == f"runs/{names[0]}"


@pytest.mark.parametrize("changes, words", [
    (["obs=state", "method=cta_image"], "use obs=image"),
    (["obs=state", "encoder=dino"], "use obs=image"),
    (["encoder=none"], "needs an image network"),
    (["method=equidp", "encoder=dino"], "has its own image network"),
    (["method=flow", "data.train_on_all=true"], "only for CTA"),
    (["method=flow", "scorer_from=x"], "needs anchors=learned"),
    (["anchors=sync", "scorer_from=x"], "needs anchors=learned"),
    (["data.num_demos=0"], "must be positive"),
])
def test_settings_that_do_not_go_together(changes, words):
    with pytest.raises(ValueError, match=words):
        experiment.check(compose_config(changes))


def test_all_settings_of_the_paper_go_together():
    for task in TASKS:
        for name, setting in load_runs(task).items():
            run = load_run_of_paper(f"{task}/{name}_s{next(iter(setting['seeds']))}")
            experiment.check(change(compose_config(run.training), run.test))


@pytest.mark.parametrize("target", ["os.system", "bfp.commands.os.system", "bfp.commands.run_training",
                                    "bfp.policies.base.torch.save", "bfp.policies.base.torch", "numpy.zeros"])
def test_a_config_cannot_run_other_code(target):
    with pytest.raises((ValueError, ImportError)):
        experiment.build({"_target_": target})


def test_missing_parts_are_named(small_task):
    with pytest.raises(ValueError, match=r"no \['speed'\], only .*proprio"):
        trained([*small_task, "method=flow", "obs.low_dim=[proprio,speed]"])


def test_number_of_demonstrations(small_task):
    demos = Demonstrations.load(small_task[5].split("=")[1], action_horizon=4)
    run = Experiment(compose_config([*small_task, "method=flow", "data.num_demos=5", "data.val_share=0.2"]), demos)
    assert (len(run.demos), len(run.train_set), len(run.val_set), len(demos)) == (5, 4, 1, 10)
    assert demos.parts == ["proprio", "object", "goal"]


def test_anchor_policy_of_another_run(small_task, tmp_path):
    bfp = trained([*small_task, *ONE_DEMO, "training.num_steps=30"])
    concat = [*small_task, *ONE_DEMO, "method=concat", "+anchors.frozen=true", f"output={tmp_path}/other"]
    with_scorer, without = (load_checkpoint(trained([*concat, *more, "overwrite=true"]))["anchors"]
                            for more in ([f"scorer_from={bfp}"], []))
    scorer = {name: x for name, x in load_checkpoint(bfp)["anchors"].items() if name.startswith("scorer.")}
    assert scorer and all(torch.equal(with_scorer[name], x) for name, x in scorer.items())
    assert any(not torch.equal(without[name], x) for name, x in scorer.items())


def test_goals_as_images(small_task, tmp_path):
    random = np.random.default_rng(0)
    features = {name: random.normal(size=(n, 6)).astype(np.float32) for name, n in (
        ("demos", 10), ("in_dist", 3), ("ood", 3))}
    np.savez(tmp_path / "goal.npz", **features)
    changes = [*small_task, "method=flow", "obs.low_dim=[proprio,object,goal_repr]",
               "++normalization.goal_repr=identity", f"data.goal_features={tmp_path}/goal.npz"]
    last = trained(changes)
    assert run_evaluation(last, device="cpu")["in_dist"]["num_episodes"] == 3
    episodes = load_test_episodes(load_checkpoint(last)["config"])
    assert np.array_equal(episodes["ood"][2]["constant"]["goal_repr"], features["ood"][2])
    assert np.array_equal(load_demos(compose_config(changes)).obs_of(4)["goal_repr"][7], features["demos"][4])
    np.savez(tmp_path / "goal.npz", **{**features, "in_dist": features["in_dist"][:2]})  # for other episodes
    assert [e["number"] for split in ("in_dist", "ood") for e in episodes[split]] == list(range(6))
    with pytest.raises(ValueError, match="3 episodes of in_dist, but .* has goals for 2"):
        run_evaluation(last, device="cpu")


@pytest.mark.parametrize("method", ["bt", "darp anchors.num_near=20"])
def test_diagnostics_need_a_flow_policy(small_task, method):
    last = trained([*small_task, *f"method={method}".split()])
    with pytest.raises(ValueError, match="has no flow error"):
        run_diagnostics(last, device="cpu")


def test_goal_images_of_demonstrations():
    task, goal = MuJoCoTask(), np.array([0.1, 0.8, 0.02])
    task.demo_goals = True
    task.condition = {"goal": goal, "matched_goal_frame": {"corner": 2, "goal": goal + 1e-8}}
    assert task.goal_observation(["corner"])["corner"] == 2
    with pytest.raises(ValueError, match="no frames of top"):
        task.goal_observation(["top"])
    task.condition["matched_goal_frame"]["goal"] = goal + 1e-3
    with pytest.raises(ValueError, match="the goal in the frame is"):
        task.goal_observation(["corner"])
    task.condition = {"goal": goal, "goal_frame": {"corner": 1, "goal": goal}, "number": 7}  # never another one
    for cameras, message in ((["corner"], "no frames of corner .* in matched_goal_frame of episode 7"),
                             ([], "no frames of any camera")):
        with pytest.raises(ValueError, match=message):
            task.goal_observation(cameras)


def test_goal_images_of_cta_in_the_paper():
    runs = [run for name in ("main", "encoders") for run in runs_of(load_experiments()[name], "/image/cta")]
    mujoco = [run for run in runs if not run.name.startswith(("pick_cube", "stack_cube"))]
    assert len(runs) == 33 and len({run.name for run in mujoco}) == 24
    assert all(run.test == {"task": {"environment": {"demo_goals": True}}} for run in mujoco)
    assert all(run.test == {} for run in runs if run not in mujoco)


def test_phase_estimator_from_its_training_to_a_rollout(small_task, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("bfp.anchors.sarm.Clip", lambda: torch.nn.Sequential(Mean(), torch.nn.Linear(3, 512)))
    monkeypatch.setattr("bfp.anchors.sarm.Network.__init__.__defaults__", (3, 512, 16, 1, 2))
    demos = Demonstrations.load(tmp_path / "demos.npz")
    images = np.random.default_rng(0).integers(0, 256, (len(demos.obs["goal"]), 8, 8, 3), np.uint8)
    Demonstrations(demos.lengths, demos.actions, {**demos.obs, "corner": images}).save(tmp_path / "demos.npz")
    monkeypatch.chdir(tmp_path)
    estimate_phases(compose_config([x for x in small_task if x != "obs=state"] + ["obs=image", "phases=sarm"]))
    assert {file.name for file in (tmp_path / "data/push_cube_d1").iterdir()} == {"sarm.safetensors", "phases_sarm.npz"}
    last = trained([*small_task, "method=bfp", "phases=sarm", "anchors.demos_per_query=2"])
    assert set(run_evaluation(last, device="cpu")) == {"in_dist", "ood"}
    with pytest.raises(ValueError, match="needs phases=rule or phases=none"):
        run_diagnostics(last, device="cpu")

    images_task = [x for x in small_task if x != "obs=state"] + ["obs=image", "phases=sarm"]
    with pytest.raises(FileExistsError, match="overwrite=true"):
        estimate_phases(compose_config(images_task))
    estimate_phases(compose_config([*images_task, "overwrite=true"]))
    assert "using the trained estimator" in capsys.readouterr().out
    for changes, message in ((small_task, "phases=sarm or phases=car"), ([*small_task, "phases=sarm"], "use obs=image"),
                             ([*images_task, "task=rotate_pen"], "no hand-written rule"),
                             ([*images_task, "task=rotate_pen", "phases=car"], "no phase rule of a language model")):
        with pytest.raises(ValueError, match=message):
            estimate_phases(compose_config(changes))

    other = Demonstrations(demos.lengths, demos.actions + 0.1, demos.obs)  # another recording
    other.save(tmp_path / "demos.npz")
    with pytest.raises(ValueError, match="phases_sarm.npz belongs to other demonstrations"):
        trained([*small_task, "method=bfp", "phases=sarm", "overwrite=true"])


class Mean(torch.nn.Module):
    def forward(self, images):
        return images.float().mean((1, 2)) / 255


def test_the_log_has_means_over_many_steps(tmp_path):
    with Log(tmp_path / "log.csv", every=2) as log:
        for step, loss in enumerate([1.0, 3.0, float("nan"), 5.0, 9.0]):
            log(step, {"loss": loss, **({"trust": 0.5} if step == 1 else {})})
    assert (tmp_path / "log.csv").read_text().split() == ["step,loss,trust", "2,2.0,0.5", "4,5.0,", "5,9.0,"]


def test_conditions_are_saved_exactly(tmp_path):
    conditions = {"ood": [{"goal": np.arange(3, dtype=np.float32) / 7, "state": {"a": {"b": np.eye(2)}}},
                          {"goal": np.zeros(3)}], "in_dist": [{"goal": np.array(i)} for i in range(11)]}
    save_conditions(tmp_path / "new" / "x.npz", conditions)
    got = load_conditions(tmp_path / "new" / "x.npz")
    assert [c["goal"] for c in got["in_dist"]] == list(range(11)) and len(got["ood"]) == 2
    a, b = conditions["ood"][0], got["ood"][0]
    assert np.array_equal(a["goal"], b["goal"]) and b["goal"].dtype == np.float32
    assert np.array_equal(b["state"]["a"]["b"], np.eye(2))


def command(module, function, *words, folder):
    """Start a command the way the user does, in another process and folder."""
    code = f"import sys; from bfp.{module} import {function}; sys.exit({function}())"
    return subprocess.run([sys.executable, "-c", code, *words], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, cwd=str(folder), env={
                              **os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])})


def test_the_commands_from_the_training_to_the_table(tmp_path):
    problems = pytest.importorskip("domains.toy_problem.problems")
    for name in problems.PROBLEMS:
        problems.training_data(name).save(tmp_path / f"data/toy_{name}/demos.npz")
        save_conditions(tmp_path / f"data/toy_{name}/conditions.npz", {
            split: [{"x": [v]} for v in x[:2]] for split, x in problems.test_points().items()})
    small = ["training.num_steps=3", "policy.hidden_dim=8", "policy.num_inference_steps=1", "device=cpu"]
    done = command("commands", "train", "-m", "task=toy", "task.problem=mm_widen", "method=flow",
                   "seed=0,1", *small, folder=tmp_path)
    assert done.returncode == 0, done.stderr[-800:]
    files = sorted((tmp_path / "runs").glob("*/step_3.safetensors"))
    assert len(files) == 2 and all(file.with_name("log.csv").exists() for file in files)
    done = command("commands", "evaluate_checkpoint", f"checkpoint={files[1]}", "device=cpu", "splits=[ood]",
                   "+overrides.policy.num_inference_steps=2", folder=tmp_path)
    assert done.returncode == 0, done.stderr[-800:]
    stored = json.loads(files[1].with_suffix(".json").read_text())
    done = command("commands", "evaluate_checkpoint", f"checkpoint={files[1]}", "device=cpu", "seed=1", folder=tmp_path)
    assert done.returncode == 1 and "a toy problem has a fixed test" in done.stderr
    done = command("commands", "train", "task=toy", *small, folder=tmp_path)
    assert done.returncode == 1 and "use anchors=uniform" in done.stderr
    assert stored["results"]["ood"]["nw2"] > 0 and stored["settings"]["overrides"] == {
        "policy": {"num_inference_steps": 2}}
    for seed, file in enumerate(files):
        place = tmp_path / f"checkpoints/toy/mm_widen/flow_s{seed}.safetensors"
        place.parent.mkdir(parents=True, exist_ok=True)
        file.replace(place)
    done = command("reproduce", "main", "toy", "--only", "mm_widen/flow", "--device", "cpu", folder=tmp_path)
    assert done.returncode == 1 and "1 of 3 runs failed" in done.stderr  # seed 2 has no checkpoint
    line = done.stdout.splitlines()[-1].split()
    assert line[:2] == ["toy/mm_widen/flow", "ood"] and float(line[3]) > 0
    assert not {path.name for path in tmp_path.iterdir()} - {"data", "runs", "checkpoints", "multirun.yaml"}


# --- The paper's runs -------------------------------------------------------------------------------------------

def targets(block):
    if isinstance(block, dict):
        yield from [block["_target_"]] if "_target_" in block else []
        for x in block.values():
            yield from targets(x)


@pytest.mark.parametrize("task", TASKS)
def test_configs_of_the_runs(task):
    """One seed of each setting: Hydra accepts the overrides, and all classes exist."""
    found = set()
    for name, setting in load_runs(task).items():
        seed = next(iter(setting["seeds"]))
        config = compose_config(load_run_of_paper(f"{task}/{name}_s{seed}").training)
        assert config["seed"] == seed and config["task"]["name"].split("_mm")[0] == task, name
        found.update(targets({k: x for k, x in config.items() if k != "task"}))
    for target in found:
        module, name = target.rsplit(".", 1)
        if "equidp" in module:
            pytest.importorskip("escnn")
        assert hasattr(importlib.import_module(module), name), target


def test_experiments_consist_of_known_runs():
    names = set()
    for block in load_experiments().values():
        assert block["title"] and block["runs"].keys() <= set(TASKS)
        names.update(name.rsplit("_s", 1)[0] for run in runs_of(block) for name in (run.name, run.policy))
    assert names == {f"{task}/{setting}" for task in TASKS for setting in load_runs(task)}  # none is left over


def test_part_of_an_experiment():
    runs = list(runs_of(load_experiments()["main"], "relocate_d0/state/flow_s"))
    assert [run.name for run in runs] == [f"relocate_d0/state/flow_s{seed}" for seed in (0, 1, 2)]
    assert runs[1].training[:2] == ["task=relocate_d0", "seed=1"] and runs[1].splits == ["in_dist", "ood"]
    changed, = runs_of(load_experiments()["visual_shift"], "push_cube_d1/image/flow_light_color_s2")
    assert changed.policy == "push_cube_d1/image/flow_s2"
    assert changed.test == {"task": {"environment": {"visual_shift": "light_color"}}}


@pytest.fixture
def small_experiment(small_task, tmp_path, monkeypatch):
    """Replaces the paper's runs by small ones: flow, bfp, and concat with the scorer of bfp."""
    config = " ".join(x for x in small_task if not x.startswith(("task=", "device", "output", "training.save")))
    paper = {"in_dist": [70, 1.0], "ood": [20, 1.0]}
    few = {"ood": [20, 1.0], "episodes": 2}
    settings = {"state/flow": {"config": f"{config} method=flow", "seeds": {0: {**paper, "step": 2}, 1: paper}}, **{
        name: {"config": " ".join([config, *ONE_DEMO, *more]), "seeds": {0: paper, 1: few}}
        for name, more in (("state/bfp", []), ("state/concat", ["method=concat", "+anchors.frozen=true", "scorer_from="
                                                                "checkpoints/push_cube_d1/state/bfp_s${seed}.safetensors"]))}}
    settings["state/flow_weak"] = {"policy": "state/flow", "test": {"task": {"environment": {"strength": 0}}},
                                   "seeds": {0: paper}}
    settings["state/flow_half_trained"] = {"config": f"{config} method=flow", "seeds": {0: {"step": 2}}}
    monkeypatch.setattr("bfp.reproduce.load_experiments", lambda: {
        "small": {"title": "Small", "runs": {"push_cube_d1": ["state/flow", "state/concat"]}},
        "changed": {"title": "Other tests", "runs": {"push_cube_d1": ["state/flow", "state/flow_weak"]}},
        "measured": {"title": "No rollouts", "measure": "extrapolation", "paper": {"flow": [0.5] * 5}, "runs": {
            "push_cube_d1": ["state/flow_half_trained", "state/flow"]}}})
    monkeypatch.setattr("bfp.reproduce.load_runs", lambda task: settings)
    monkeypatch.chdir(tmp_path)

    def start(*words, name="small"):
        monkeypatch.setattr(sys, "argv", ["bfp-reproduce", name, "--device", "cpu", *words])
        main()
    return start


def test_measurements_include_checkpoints_without_a_success_rate(small_experiment, monkeypatch, capsys):
    measured = []

    def measure(checkpoint, unseen, device):
        measured.append((checkpoint.as_posix(), unseen))
        return {"in_dist": {"flow_error": [len(measured)]}, "ood": {"flow_error": [len(measured)]}}
    monkeypatch.setattr("bfp.reproduce.diagnostics_of", measure)
    small_experiment(name="measured")
    names = ["flow_half_trained_s0", "flow_s0", "flow_s1"]
    assert measured == [(f"checkpoints/push_cube_d1/state/{name}.safetensors", True) for name in names]
    assert "flow, by the held-out flow error" in capsys.readouterr().out


def test_reproduce_with_new_training(small_experiment, tmp_path, capsys):
    own = tmp_path / "runs/push_cube_d1/state/flow_s0/step_4.safetensors"  # of bfp-train, not of this command
    own.parent.mkdir(parents=True)
    own.write_text("mine")
    small_experiment("--train")
    assert own.read_text() == "mine"
    folder = tmp_path / "runs/reproduce/push_cube_d1/state"
    assert {file.stem: load_checkpoint(file)["step"] for file in folder.glob("*.safetensors")} == {
        "flow_s0": 2, "flow_s1": 4, "concat_s0": 4, "concat_s1": 4, "bfp_s0": 4, "bfp_s1": 4}
    for seed in (0, 1):
        used, own = (load_checkpoint(folder / f"{name}_s{seed}.safetensors")["anchors"] for name in ("concat", "bfp"))
        assert all(torch.equal(used[name], x) for name, x in own.items() if name.startswith("scorer."))
    lines = [line.split() for line in capsys.readouterr().out.splitlines()[-4:]]
    assert [line[:3] for line in lines] == [["push_cube_d1/state/flow", "in_dist", "70"], [
        "push_cube_d1/state/flow", "ood", "20"], ["push_cube_d1/state/concat", "in_dist", "70"], [
        "push_cube_d1/state/concat", "ood", "20"]]
    assert [len(line) for line in lines] == [10, 10, 8, 10]  # one result of concat_s1 is not in the paper
    results = json.loads((folder / "concat_s1.json").read_text())["results"]
    assert list(results) == ["ood"] and results["ood"]["num_episodes"] == 2


def test_a_new_training_is_used_again_only_with_the_same_settings(small_experiment, monkeypatch, capsys):
    small_experiment("--train", "--only", "flow_s1")
    small_experiment("--train", "--only", "flow_s1")
    assert capsys.readouterr().out.count("training push_cube_d1/state/flow_s1") == 1
    original = compose_config
    monkeypatch.setattr("bfp.reproduce.compose_config", lambda changes: original([*changes, "training.lr=0.5"]))
    with pytest.raises(SystemExit, match="1 of 1 runs failed"):
        small_experiment("--train", "--only", "flow_s1")
    assert "flow_s1.safetensors was trained with other settings of training" in capsys.readouterr().err


@pytest.mark.parametrize("package, code, text", [("mani_skill", 1, "1 of 1 runs were left out"),
                                                 ("bfp.missing", "1 of 1 runs failed", "FAILED")])
def test_a_missing_simulator_is_not_a_success(package, code, text, small_experiment, monkeypatch, capsys):
    def missing(*args, **options):
        raise ModuleNotFoundError(f"No module named {package!r}", name=package)
    monkeypatch.setattr("bfp.reproduce.run_evaluation", missing)
    with pytest.raises(SystemExit) as error:
        small_experiment("--only", "flow_s1")
    assert str(error.value.code).startswith(str(code)) and text in capsys.readouterr().out


def test_reproduce_tests_released_checkpoints(small_experiment, small_task, tmp_path, monkeypatch, capsys):
    released = tmp_path / "checkpoints/push_cube_d1/state/flow_s1.safetensors"
    released.parent.mkdir(parents=True)
    trained([*small_task, "method=flow", "seed=1"]).replace(released)
    tests = []
    monkeypatch.setattr("bfp.reproduce.run_evaluation",
                        lambda *a, **k: tests.append(a) or run_evaluation(*a, **k))

    def again():
        small_experiment("--only", "flow_s1")
        return len(tests), capsys.readouterr().out.splitlines()[-1]
    n, line = again()
    assert n == 1 and again() == (1, line)  # it reads the stored result
    file = released.with_suffix(".json")
    run_evaluation(released, device="cpu", num_episodes=1)
    assert again() == (2, line)  # not a result of a part of the episodes
    stored = json.loads(file.read_text())
    stored["settings"]["overrides"] = {"evaluation": {"exec_horizon": 1}}
    file.write_text(json.dumps(stored))
    assert again() == (3, line)
    os.utime(file, (1, 1))
    assert again() == (4, line)  # not a result of an older checkpoint
    with pytest.raises(SystemExit, match="1 of 2 runs failed.*flow_s0"):
        small_experiment("--only", "flow")
    out = capsys.readouterr().out
    assert "FAILED push_cube_d1/state/flow_s0" in out and out.splitlines()[-1] == line


def test_reproduce_another_test_of_the_same_policy(small_experiment, tmp_path, capsys):
    small_experiment("--train", "--only", "s0", name="changed")
    folder = tmp_path / "runs/reproduce/push_cube_d1/state"
    assert [file.name for file in folder.glob("*.safetensors")] == ["flow_s0.safetensors"]
    returns = [json.loads((folder / f"{name}.json").read_text())["results"]["ood"]["return"]
               for name in ("flow_s0", "flow_weak_s0")]
    assert returns[1] == [0, -5, -10] != returns[0]  # it stays at 0, the goals are 0, 1 and 2, the horizon is 5
    assert "push_cube_d1/state/flow_weak" in capsys.readouterr().out.splitlines()[-1]
    small_experiment("--show", name="changed")
    assert len(capsys.readouterr().out.splitlines()) == 2  # flow_s0 and flow_s1


@pytest.mark.parametrize("words, message", [
    (["nonsense"], "unknown experiment"), (["main", "--only", "nonsense"], "no run of this experiment")])
def test_requests_that_make_no_sense(words, message, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["bfp-reproduce", *words])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and message in capsys.readouterr().err


def test_shown_commands_are_the_paper_runs(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["bfp-reproduce", "matched_head", "--show", "--only", "push_cube_d0/state/concat"])
    main()
    lines = [shlex.split(line) for line in capsys.readouterr().out.splitlines()]
    assert [line[-1] for line in lines] == [f"output=runs/push_cube_d0/state/concat_s{seed}" for seed in range(3)]
    config = compose_config(lines[1][1:])
    assert config["seed"] == 1 and config["scorer_from"] == "checkpoints/push_cube_d0/state/bfp_s1.safetensors"


def test_table_of_results():
    paper = {f"push_cube_d0/state/flow_s{i}": {"in_dist": [90 + i, 7.285149372194466], "ood": [10, 1.0]}
             for i in range(2)}
    now = {name: {split: {"success_rate": 0.5, "mean_return": 855.1616160288957} for split in ("in_dist", "ood")}
           for name in paper}
    lines = table(now, paper).splitlines()
    assert len(lines) == 4 and lines[0].split()[:2] == ["success", "reward"] and lines[2].split() == [
        "push_cube_d0/state/flow", "in_dist", "90.5", "50", "0", "100", "90,", "50", "91,", "50"]
    unknown = table(now, {name: {"ood": [10, None]} for name in paper}).splitlines()
    assert unknown[2].split()[2:6] == ["10", "50", "-", "100"]  # the paper has no reward of this test
    new = table(now, {name: {"ood": [None, None]} for name in paper}).splitlines()
    assert new[2].split()[2:] == ["-", "50", "-", "100", "-,", "50", "-,", "50"]  # and not this test at all
    toy = table({"toy/a/flow_s0": {"ood": {"nw2": 0.25, "balance": 0.5}}}, {"toy/a/flow_s0": {"ood": [0.2, 0.4]}})
    assert toy.splitlines()[2].split() == ["toy/a/flow", "ood", "0.2", "0.25", "0.4", "0.5", "0.2,", "0.25"]
