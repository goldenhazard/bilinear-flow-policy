"""Phases from estimators that see the images."""
import importlib
import itertools

import numpy as np
import pytest
import torch

pytest.importorskip("safetensors")
from bfp.anchors import SARM, CodeAsReward, EstimatedPhases, RulePhases, sarm  # noqa: E402
from bfp.anchors.estimators import isotonic, without_steps_back  # noqa: E402
from bfp.data import Demonstrations  # noqa: E402
from domains.mujoco_based_sim import phases as mujoco_rules  # noqa: E402


def test_labels_without_steps_back():
    never_back = list(itertools.combinations_with_replacement(range(3), 6))
    random = np.random.default_rng(0)
    for _ in range(200):
        labels = random.integers(0, 3, 6)
        result = without_steps_back(labels, 3)
        assert tuple(result) in never_back
        assert (result != labels).sum() == min((np.array(x) != labels).sum() for x in never_back)
    assert without_steps_back([0, 0, 1, 0, 2, 2], 3).tolist() == [0, 0, 0, 0, 2, 2]


def test_isotonic():
    assert isotonic([1, 3, 2, 4]).tolist() == [1, 2.5, 2.5, 4]
    assert isotonic([3, 2, 1]).tolist() == [2, 2, 2] and isotonic([0, 1]).tolist() == [0, 1]
    values = np.random.default_rng(0).normal(size=50)
    result = isotonic(values)
    assert (np.diff(result) >= 0).all() and result.mean() == pytest.approx(values.mean())


class Fixed:
    def label(self, obs):
        return np.array([0, 1, 0, 1, 1]), np.array([0.5, 0.4, 0.8, 2.0, 0.1], np.float32)


def test_file_with_the_estimates(tmp_path):
    demos = Demonstrations([5, 5], np.zeros((10, 1)), {"x": np.zeros((10, 1))})
    phases = EstimatedPhases(tmp_path / "new" / "phases.npz", Fixed())
    with pytest.raises(FileNotFoundError, match="bfp-phases"):
        phases.label_demos(demos)
    phases.estimate(demos, 2)
    labels, progress = phases.label_demos(demos)
    assert phases.num_phases == 2 and labels[1].tolist() == [0, 0, 0, 1, 1]
    assert progress[1] == pytest.approx([0.45, 0.45, 0.8, 0.55, 0.55])  # never decreases within a phase, 0 to 1
    changed = demos.actions.copy()
    changed[7] = 0.1  # another recording with the same lengths and first actions
    with pytest.raises(ValueError, match="belongs to other demonstrations"):
        phases.label_demos(Demonstrations([5, 5], changed, demos.obs))
    with pytest.raises(ValueError, match="belongs to other demonstrations"):
        phases.label_demos(Demonstrations([4, 6], demos.actions, demos.obs))
    assert len(phases.label_demos(demos.subset([0]))[0]) == 1
    by_time = EstimatedPhases(tmp_path / "phases.npz", Fixed(), use_progress=False)
    by_time.estimate(demos, 2)
    assert by_time.label_demos(demos)[1] is None
    with np.load(by_time.file) as data:
        assert data["prog_0"] == pytest.approx([0, 1 / 3, 2 / 3, 0, 1 / 2])


# --- SARM -------------------------------------------------------------------------------------------------------

def test_frames_that_sarm_sees():
    assert sarm.window(30).tolist() == [0, 2, 6, 10, 14, 18, 22, 26, 30]
    assert sarm.window(5).tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 5]
    assert sarm.rewound_window(30, 2).tolist() == [0, 10, 14, 18, 22, 26, 30, 26, 22]
    assert sarm.progress_within(np.array([0, 0, 1, 1, 1, 1])).tolist() == [0, 0.5, 0, 0.25, 0.5, 0.75]


class Color(torch.nn.Module):
    """Replaces CLIP: the mean color, repeated."""

    def forward(self, images):
        return (images.float().mean((1, 2)) / 255).repeat(1, 171)[:, :512]


class GetsBrighter:
    names, inputs = ("dark", "bright"), ("proprio",)

    def __call__(self, obs):
        return (obs["proprio"][:, 0] > 0.5).astype(int)


def test_sarm_learns_the_labels_of_a_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(sarm, "Clip", Color)
    monkeypatch.setattr(sarm.Network.__init__, "__defaults__", (3, 512, 32, 1, 2))
    monkeypatch.setattr(sarm.torch.optim, "AdamW", lambda x, **options: torch.optim.Adam(x, lr=3e-3))
    light = np.concatenate([np.linspace(0, end, 20) for end in (0.9, 1.0, 0.8, 1.0)])
    demos = Demonstrations([20] * 4, np.zeros((80, 1)), {
        "proprio": light[:, None].astype(np.float32), "goal": np.zeros((80, 3), np.float32),
        "camera": np.broadcast_to((255 * light).astype(np.uint8)[:, None, None, None], (80, 4, 4, 3))})
    rule, estimator = RulePhases(GetsBrighter()), SARM(tmp_path / "new" / "sarm.safetensors", "camera", "cpu")
    estimator.train(demos, rule, num_epochs=40)
    again = SARM(estimator.file, "camera", "cpu")  # from the file
    obs = demos.obs_of(1)
    labels, progress = again.label(obs)
    assert (labels == rule.label(obs)).mean() >= 0.9 and progress[9] > progress[1] + 0.2
    for _ in range(2):  # step by step gives the same, also in a second episode
        again.reset()
        steps = [again.step({name: x[t] for name, x in obs.items()}) for t in range(20)]
        assert [label for label, _ in steps] == labels.tolist()
        assert [x for _, x in steps] == pytest.approx(progress, abs=1e-5)


# --- Code as Reward ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("module, names, size", [
    ("mujoco_based_sim.car.push_cube_d1", mujoco_rules.PushCube.names, 4),
    ("mujoco_based_sim.car.relocate_d1", mujoco_rules.Relocate.names, 30),
    ("maniskill.car.pick_cube", None, 8), ("maniskill.car.stack_cube", None, 8)])
def test_written_rules(module, names, size):
    """They label every frame, and later frames do not change the labels."""
    pytest.importorskip("cv2")
    random = np.random.default_rng(0)
    obs = {"camera": random.integers(0, 256, (6, 224, 224, 3), np.uint8), "proprio": random.normal(size=(6, size)),
           "goal": np.tile(random.normal(size=3), (6, 1))}
    rule = CodeAsReward(f"domains.{module}", "camera")
    stages = importlib.import_module(rule.module).stage_names
    labels, _ = rule.label(obs)
    assert len(labels) == 6 and labels.min() >= 0 and labels.max() < len(stages) and names in (None, stages)
    obs = {name: x.astype(np.float32) if name != "camera" else x for name, x in obs.items()}
    assert [rule.step({name: x[t] for name, x in obs.items()})[0] for t in range(6)] == rule.label(obs)[0].tolist()


def test_other_modules_are_refused():
    with pytest.raises(ValueError, match="not a module"):
        CodeAsReward("os", "camera")
    with pytest.raises(ValueError, match="no phase rule of a language model"):
        CodeAsReward(None, "camera")
