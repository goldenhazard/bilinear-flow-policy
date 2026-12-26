"""The toy problems: their answers, their data and their scores."""
import numpy as np
import pytest
import torch

pytest.importorskip("scipy")
from bfp.data import Demonstrations  # noqa: E402
from bfp.policies.base import AnchoredPolicy  # noqa: E402
from domains.toy_problem import problems  # noqa: E402
from domains.toy_problem.problems import PROBLEMS, ToyProblem, wasserstein  # noqa: E402


def test_answers():
    end = np.sin(10)  # of the sine, where the line begins
    assert ToyProblem("mm_widen").answers([20.25, 21.25]).T == pytest.approx(
        np.array([[13.0, 18 + end + 1 + 0.0625], [16.0, 21 + np.sin(2.5)]]))
    assert ToyProblem("mm_pg_sm").answers([22.5])[:, 0] == pytest.approx([7 * (end + 0.5), 21 + end + 0.5])
    assert ToyProblem("mm_pg_pm").answers([28.0])[:, 0] == pytest.approx(sorted([9 * end, 3 * end]))
    for name in PROBLEMS:
        low, high = ToyProblem(name).answers(np.linspace(20, 35, 400))
        assert (low <= high).all()


def test_data():
    data, points = problems.training_data("mm_pg_pm"), problems.test_points()
    x, y = data.obs["x"][:, 0], data.actions[:, 0]
    assert len(data) == 20000 and (np.diff(x) >= 0).all() and len(np.unique(x)) == 2000 and 20 <= x[0] < x[-1] <= 29
    answers = ToyProblem("mm_pg_pm").answers(x)
    noise = y - answers[np.abs(y - answers).argmin(axis=0), np.arange(len(y))]
    assert np.abs(noise).max() < 5 and 0.6 < noise.std() < 1.05  # noise 1, less where the answers are close together
    assert {split: (len(v), v.min() >= low, v.max() <= high) for (split, v), low, high in zip(
        points.items(), (20, 29), (29, 35))} == {"in_dist": (100, True, True), "ood": (100, True, True)}


def test_scores():
    task, x, random = ToyProblem("mm_widen"), np.linspace(29, 35, 20), np.random.default_rng(0)
    low, high = task.answers(x)
    oracle = task.score(x, task.draw(np.repeat(x[:, None], 500, axis=1), np.random.RandomState(0)))
    assert oracle["nw2"] < 0.12 and oracle["balance"] < 0.04
    one = task.score(x, low[:, None] + random.normal(size=(20, 500)))
    assert one["balance"] == pytest.approx(0.5, abs=0.02) and 0.6 < one["nw2"] < 0.8  # half of the mass is far away
    middle = task.score(x, np.repeat((low + high)[:, None] / 2, 500, axis=1))
    assert middle["balance"] == 0.5 and middle["nw2"] > 0.4
    assert wasserstein(np.full(500, 3.0), 3.0, 3.0) == pytest.approx(1, abs=0.01)  # a point and N(3, 1)


class Echo(AnchoredPolicy):
    """Answers with the input and the anchor."""
    device, normalizer = "cpu", {"action": type("Same", (), {"unnormalize": staticmethod(lambda y: y)})}

    def __init__(self):
        torch.nn.Module.__init__(self)

    def sample(self, obs, anchor):
        assert obs["x"].shape == anchor["x"].shape == (500, 1)
        return (100 * obs["x"] + anchor["x"])[:, None]


def test_a_policy_gets_the_nearest_training_input_as_anchor():
    demos = Demonstrations(np.ones(3, int), np.zeros((3, 1)), {"x": np.array([[1.0], [2.0], [4.0]], np.float32)})
    task = ToyProblem("mm_widen")
    assert set(task.ask(Echo(), demos, 2.75)) == {277.0} and set(task.ask(Echo(), demos, 9.0)) == {904.0}
    result = task.test(Echo(), demos, [{"x": np.array([30.0], np.float32)}])
    assert result.keys() == {"nw2", "balance"} and result["balance"] == 0.5
