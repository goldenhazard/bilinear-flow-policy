"""A policy in another program gets the same episodes, and its results have the distances of the goals."""
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from test_commands import Reach, small_task  # noqa: F401

from bfp import benchmark
from bfp.data import Demonstrations
from bfp.rollout import evaluate

sys.path.append(str(Path(__file__).resolve().parents[2] / "benchmark"))
from policy_server import make_server  # noqa: E402


@pytest.fixture
def serve():
    servers = []

    def start(act, observations=("proprio", "goal")):
        servers.append(make_server(act, observations, "example", port=0))
        threading.Thread(target=servers[-1].serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{servers[-1].server_address[1]}"
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_all_actions_of_a_plan_are_executed_before_the_next_question(serve):
    asked = []

    def act(obs, first):
        asked.append((first, obs["proprio"][0], sorted(obs), obs["corner"].shape))
        return np.full((2 if first else 3, 4), 0.5 if first else 1.0)

    policy = benchmark.RemotePolicy(serve(act, ("proprio", "corner")), action_size=4)
    goals = [{"goal": np.full(3, 4.0)}, {"goal": np.full(3, 1.0)}]
    episodes = evaluate(Reach(), policy, {"ood": goals})["ood"]
    assert [episode["action"][:, 0].tolist() for episode in episodes] == [[0.5, 0.5, 1, 1, 1]] * 2
    assert [episode["success"][-1] for episode in episodes] == [True, False]
    names = ["corner", "proprio"]
    assert asked == [(True, 0, names, (8, 8, 3)), (False, 1, names, (8, 8, 3))] * 2


def test_wrong_answers_are_refused(serve):
    for wrong in (4, (2, 1), (0, 4)):
        policy = benchmark.RemotePolicy(serve(lambda obs, first, shape=wrong: np.zeros(shape)), action_size=4)
        with pytest.raises(ValueError, match="shape"):
            policy.predict_action(Reach().reset({"goal": np.zeros(3)}))
    with pytest.raises(ValueError, match="should look like"):
        benchmark.RemotePolicy("localhost:8000", action_size=4)


def test_only_the_goal_at_the_start_of_a_demonstration_counts(tmp_path):
    demos = [{"obs": {"goal": np.array([[i, 0.0], [i, 9.0]])}, "action": np.zeros((2, 1))} for i in range(3)]
    Demonstrations.from_list(demos).save(tmp_path / "demos.npz")
    assert benchmark.demonstrated_goals(tmp_path / "demos.npz").tolist() == [[0, 0], [1, 0], [2, 0]]


def test_success_by_distance():
    distances = benchmark.goal_distances([{"obs": {"goal": np.array([[x, 0.0]] * 2)}} for x in (5, 1, 3, 2, 4, 6)],
                                         np.array([[0.0, 0.0], [-1.0, 0.0]]))
    assert distances.tolist() == [5, 1, 3, 2, 4, 6]
    assert benchmark.by_distance([False, True, False, True, True, False], distances) == {
        "near": {"distance": [1, 2], "success_rate": 1}, "middle": {"distance": [3, 4], "success_rate": 0.5},
        "far": {"distance": [5, 6], "success_rate": 0}}


def test_the_command(small_task, serve, tmp_path, monkeypatch, capsys):  # noqa: F811
    changes = [change for change in small_task if not change.startswith(("task=", "obs=", "method="))]
    compose = benchmark.compose_config
    monkeypatch.setattr(benchmark, "compose_config", lambda config: compose([*config, *changes]))
    monkeypatch.setattr(benchmark, "build", lambda block: Reach())
    monkeypatch.chdir(tmp_path)
    address = serve(lambda obs, first: np.append(obs["goal"] - obs["proprio"][:3], 0)[None])
    monkeypatch.setattr(sys, "argv", ["bfp-benchmark", "push_cube_d1", "--policy", address])
    benchmark.main()
    saved = json.loads((tmp_path / "benchmark_results/example/push_cube_d1.json").read_text())
    assert saved["observations"] == ["proprio", "goal"] and saved["results"]["ood"]["success_rate"] == 1
    ood = saved["results"]["ood"]
    assert ood["reward"] == pytest.approx(100 * (ood["mean_return"] - 0.5334024666) / (883.013032998 - 0.5334024666))
    assert list(ood["by_distance"]) == ["near", "middle", "far"]
    printed = capsys.readouterr().out
    assert "ood: success 100%, reward" in printed and "far, goals" in printed
