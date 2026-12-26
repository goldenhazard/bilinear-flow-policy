"""The statistical test decides as the code that was used for the paper (https://github.com/dasnyder5/nscore)."""
import json
import sys

import numpy as np
import pytest

from bfp import compare
from bfp.reproduce import scaled_reward

SUCCESS = [0, -1, 1, 1, -1, 0, 1, 1, 0, 1, 1, 0, 1, -1, 1, 1, -1, 1, -1, -1, 0, -1, -1, -1]
REWARD = [0, 0, 0, -1, 0, -1]


@pytest.mark.parametrize("levels, episodes, decisions", [(2, 200, SUCCESS), (21, 30, REWARD)])
def test_same_decisions_as_for_the_paper(levels, episodes, decisions):
    random = np.random.default_rng(levels)
    for decision in decisions:
        a, b = random.random(2)
        x, y = random.random(episodes), random.random(episodes)
        x, y = (x < a, y < b) if levels == 2 else (x * a, y * b)
        assert compare.n_score(x, y, 0.01, levels) == decision
        assert compare.n_score(y, x, 0.01, levels) == -decision


def test_large_products_are_right():  # NumPy 1.23 with OpenBLAS computes them wrongly on Sapphire Rapids processors
    random = np.random.default_rng(0)
    low, high = random.random((2, 2100, 21))
    gain = random.random((100, 21, 21))
    growth = compare.mean_growth(low, gain, high)
    for t, b in random.integers(0, 100, (50, 2)):
        assert growth[21 * t, b] == pytest.approx((low[21 * t][:, None] * gain[b] * high[21 * t]).sum(), rel=1e-12)


def test_policies_need_the_same_number_of_seeds(tmp_path):
    file = tmp_path / "x.json"
    file.write_text(json.dumps({"results": {"ood": {"success": [True] * 9, "return": [1.0] * 9}}}))
    with pytest.raises(ValueError, match="same number of seeds"):
        compare.compare_files("push_cube_d1", {"a": [file] * 3, "b": [file] * 5})


def test_letters():
    order = ["best", "second", "third", "last"]
    assert compare.letters([], order) == dict.fromkeys(order, "a")
    different = [("best", "third"), ("best", "last"), ("last", "second"), ("third", "last")]
    assert compare.letters(different, order) == {"best": "a", "second": "ab", "third": "b", "last": "c"}


def test_an_added_policy_does_not_change_the_order_of_the_episodes(monkeypatch):
    streams = {}
    monkeypatch.setattr(compare, "n_score", lambda x, y, alpha, _: streams.setdefault(alpha, []).append((x, y)) or 0)
    results = {name: np.random.default_rng(i).integers(0, 2, (3, 20)) for i, name in enumerate("abc")}
    compare.compare({name: results[name] for name in "ab"}, 2, shuffle=True)
    compare.compare(results, 2, shuffle=True)
    (two,), three = streams[0.05], streams[0.05 / 3]
    assert np.array_equal(two, three[0]) and len(three) == 3


def test_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name, successes in (("good", 90), ("bad", 20)):
        for seed in range(3):
            values = [i < successes + seed for i in range(100)]
            result = {"success": values, "return": [800.0 * x + 10 for x in values]}
            (tmp_path / f"{name}_s{seed}.json").write_text(json.dumps({"results": {"ood": result}}))
    files = {name: [f"{name}_s{i}.json" for i in range(3)] for name in ("bad", "good")}
    table = compare.compare_files("push_cube_d1", files)
    assert list(table) == ["good", "bad"]
    mean, error, group = table["good"]["success"]
    assert (mean, error, group) == (pytest.approx(91), pytest.approx(1 / 3**0.5), "a")
    assert table["bad"]["success"][2] == "b"
    assert table["good"]["reward"][0] == pytest.approx(scaled_reward("push_cube_d1", 800 * 0.91 + 10))
    monkeypatch.setattr(sys, "argv", ["bfp-compare", "push_cube_d1", "good=good_s*.json", "bad=bad_s*.json"])
    compare.main()
    assert "91.0 ±  0.6 a" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["bfp-compare", "push_cube_d1", "good=good_s*.json", "x=missing*.json"])
    with pytest.raises(SystemExit):
        compare.main()
