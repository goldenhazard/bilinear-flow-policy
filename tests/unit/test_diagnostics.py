"""Measurements without a rollout: the flow error, the anchors along a demonstration, and familiar residuals."""
import numpy as np
import pytest
import torch
from test_anchors import N, demos, learned, make_policy

from bfp.anchors import SyncAnchorPolicy
from bfp.diagnostics import NOISE_SEED, diagnose, flow_errors, follow, realism, training_residuals
from bfp.reproduce import extrapolation_table, percentile_ranks, ranks_by_quintile


def test_flow_errors():
    """By hand: follow the velocities of the policy, and compare each with noise - action."""
    policy, dataset = make_policy(), demos()
    query, near = dataset.fetch_obs([0, 1, 2], [3, 4, 5]), dataset.fetch_obs([3, 3, 4], [3, 4, 5])
    action = torch.randn(3, 1, 6)
    noises = torch.randn(2, 1, 6)
    got = flow_errors(policy, noises, action, query, near)
    clean, steps = policy.normalizer["action"].normalize(action), policy.num_inference_steps
    expected = torch.zeros(3, steps)
    with torch.no_grad():
        condition = policy.encode_pair(query, near)
        for noise in noises:
            x = noise.repeat(3, 1, 1)
            correct = x - clean
            for i in range(steps):
                t = torch.full((3,), 1 - i / steps)
                velocity = policy.to_velocity(policy.net(x, t, *condition), x, t)
                expected[:, i] += ((velocity - correct) ** 2).mean(dim=(1, 2)) / 2
                x = x - velocity / steps
    assert got.shape == (3, steps) and torch.allclose(got, expected, atol=1e-5)


def test_anchors_along_demonstrations():
    dataset = demos()
    anchors = SyncAnchorPolicy(dataset, make_policy())
    demo, step, anchor_demo, anchor_step = follow(dataset, [2, 5], anchors, every=4)
    expected = [(d, t) for d in (2, 5) for t in range(0, dataset.lengths[d], 4)]
    assert list(zip(demo, step)) == expected
    best = {d: np.argmin(anchors.retrieval.scores(dataset.obs_of(d)["goal"][0])) for d in (2, 5)}
    assert best[2] != best[5] and anchor_demo.tolist() == [best[d] for d in demo]
    assert np.array_equal(anchor_step, np.minimum(step, dataset.lengths[anchor_demo] - 1))
    assert follow(dataset, [0])[2:] == (None, None)


def test_anchors_do_not_depend_on_how_many_steps_are_kept():
    """The anchor policy sees every step, also the ones that are left out."""
    anchors = learned(make_policy())
    every, some = follow(anchors.dataset, [1], anchors), follow(anchors.dataset, [1], anchors, every=3)
    assert [x[::3].tolist() for x in every] == [x.tolist() for x in some]


def test_residuals_of_training():
    policy = make_policy()
    anchors = learned(policy)
    residuals = training_residuals(policy, anchors, n=50, batch_size=16)
    size = policy.encode_pair(*[anchors.dataset.fetch_obs([d], [0]) for d in (0, 1)])[1].shape[1]
    assert residuals.shape == (50, size) and torch.isfinite(residuals).all() and len(residuals.unique(dim=0)) > N
    assert anchors.trust == anchors.max_trust == 0.5  # as at the end of the training, not as after loading
    training_residuals(policy, anchors, n=1, trust=0.0)
    assert anchors.trust == 0


def test_realism():
    """Points 0, 1, ..., 9 on a line, and one far away. With k = 1, the balls have radius 1."""
    reference = torch.tensor([*range(10), 100.0])[:, None]
    got = realism(reference, torch.tensor([[4.5], [11.0], [13.0], [100.5]]), k=1, chunk=2)
    assert got.tolist() == pytest.approx([2, 1 / 2, 1 / 4, 1 / 91.5])  # the ball of the lonely point does not count


# --- bfp-diagnose -----------------------------------------------------------------------------------------------

class Loaded:
    """What `diagnose` needs of a run."""

    def __init__(self, with_anchors):
        self.policy, self.train_set, self.val_set, self.device = make_policy(), demos(), demos().subset([1, 3]), "cpu"
        self.anchors = learned(self.policy) if with_anchors else None


def test_diagnose_measures_every_step():
    run, unseen = Loaded(True), demos().subset([0])
    result = diagnose(run, unseen, num_noises=2, num_reference=40, batch_size=7)
    for split, dataset in (("in_dist", run.val_set), ("ood", unseen)):
        demo, step, anchor_demo, anchor_step = follow(dataset, range(len(dataset)), run.anchors)
        assert result[split]["demo"] == demo.tolist() and result[split]["step"] == step.tolist()
        noises = np.random.default_rng(NOISE_SEED).standard_normal((2, 6)).astype(np.float32)
        expected = flow_errors(run.policy, torch.from_numpy(noises).view(2, 1, 6), dataset.fetch_action(demo, step),
                               dataset.fetch_obs(demo, step), run.train_set.fetch_obs(anchor_demo, anchor_step))
        assert result[split]["flow_error"] == pytest.approx(expected.mean(dim=1).tolist(), rel=1e-4)
    assert len(result["ood"]["coverage"]) == dataset.lengths[0] and "coverage" not in result["in_dist"]
    assert set(diagnose(run, num_noises=1)) == {"in_dist"}


def test_ranks_by_quintile():
    assert percentile_ranks([3, 1, 2, 2]).tolist() == [1, 0.25, 0.625, 0.625]
    x = np.arange(9)  # one value in the first fifth, and two in each of the others
    assert ranks_by_quintile([(x, x)]) == pytest.approx([1 / 9, 2.5 / 9, 4.5 / 9, 6.5 / 9, 8.5 / 9])
    # The ranks are taken within each group, so an offset between the groups has no effect.
    assert ranks_by_quintile([(x, -x), (x + 100, -x + 50)]) == pytest.approx([1, 7.5 / 9, 5.5 / 9, 3.5 / 9, 1.5 / 9])


def test_extrapolation_table():
    def result(held_out, unseen, **more):
        return {"in_dist": {"flow_error": [held_out]}, "ood": {"flow_error": unseen, **more}}

    steps, final = list(range(1, 10)), {}
    for i in (1, 2):
        final[f"reach/state/bfp_s{i}"] = result(i, [i / 100 * x for x in steps], coverage=[-x for x in steps])
        final[f"reach/state/flow_s{i}"] = result(i, [-i])
    early = {f"reach/state/{method}_half_trained_s{i}": result(i + 2, [sign * (i + 2)], coverage=[0])
             for method, sign in (("bfp", 1), ("flow", -1)) for i in (1, 2, 3)}
    paper = {"bfp": [0.1] * 5, "flow": [0.2] * 5, "coverage": [0.3] * 5}

    def lines(results):
        return [line.split() for line in extrapolation_table(results, paper).splitlines()[1:-1]]
    before, bfp, _, flow, _, coverage = lines({**final, **early})
    assert before[-6:] == ["paper"] + ["0.10"] * 5 and bfp[0] == "bfp," and flow[0] == "flow,"
    assert float(bfp[-1]) == 0.9 and float(flow[-1]) == 0.3  # the two largest of five
    assert [float(x) for x in coverage[-5:]] == [1, 0.83, 0.61, 0.39, 0.17]  # only the final policies
    assert [line[-1] for line in lines(final)] == ["0.30", "0.17"]  # held-out errors only for several stages
