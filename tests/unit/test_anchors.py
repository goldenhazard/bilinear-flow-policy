"""Uniform, sync, nearest-frame (DARP) and learned anchor policies on made-up demonstrations."""
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from bfp.anchors import (GoalRetrieval, LearnedAnchorPolicy, PhaseNoise, RulePhases, SyncAnchorPolicy,
                         UniformAnchorPolicy)
from bfp.anchors.learned import isolated_random, nearest_goal_order, row_median, standardize
from bfp.baselines.darp import NearestFrames
from bfp.data import Demonstrations
from bfp.encoders import ObsEncoder
from bfp.policies import BilinearFlowPolicy

N, OBS, D = 12, 6, 6


def demos(n=N, **options):
    """The first observation column counts the steps, the last two are the goal. The policies see only `state`."""
    random, out = np.random.default_rng(0), []
    for j in range(n):
        T = 20 + j % 5
        goal = np.tile(random.uniform(-1, 1, 2), (T, 1))
        state = np.hstack([np.arange(T)[:, None] / 10, random.normal(size=(T, 3)).cumsum(0) / 5, goal])
        out.append({"obs": {"state": state.astype(np.float32), "goal": goal.astype(np.float32)},
                    "action": random.normal(size=(T, D)).astype(np.float32)})
    return Demonstrations.from_list(out, parts=["state"], **options)


class Encoder(ObsEncoder):
    """Multiplies the state by weights that can be trained."""

    def __init__(self, trainable=False):
        super().__init__({"state": OBS}, frozen=not trainable)
        self.gain = nn.Parameter(torch.ones(OBS), requires_grad=trainable)
        self.rows = []  # size of every batch, to see how often frames are encoded

    def forward(self, obs):
        self.rows.append(len(obs["state"]))
        return obs["state"] * self.gain


class Scale:
    def normalize(self, x):
        return (x - 1.0) / 2.0

    def unnormalize(self, x):
        return x * 2.0 + 1.0


class ThreePhases:
    """Steps 0-5, 6-11 and the rest."""
    names = ("a", "b", "c")
    inputs = ("state",)

    def __call__(self, obs):
        step = np.round(obs["state"][:, 0] * 10)
        return (step >= 6).astype(int) + (step >= 12)


def make_policy(trainable=False, horizon=1):
    torch.manual_seed(0)
    policy = BilinearFlowPolicy(D, Encoder(trainable), horizon, rank=4, hidden_dim=16, hidden_depth=2)
    policy.normalizer = {"obs.state": Scale(), "action": Scale()}
    return policy


def learned(policy=None, phases=True, **options):
    policy = policy or make_policy()
    np.random.seed(0)
    torch.manual_seed(0)
    return LearnedAnchorPolicy(demos(action_horizon=policy.action_horizon), policy,
                               phases=RulePhases(ThreePhases()) if phases else None, **options)


def step_obs(dataset, demo, step):
    """One step of a rollout that repeats a demonstration."""
    return {k: v[step] for k, v in dataset.obs_of(demo).items()}


# --- Shared -----------------------------------------------------------------------------------------------------

def test_other_demos():
    anchors = UniformAnchorPolicy(demos(), make_policy())
    demo = np.repeat(np.arange(N), 200)
    other = anchors.other_demos(demo)
    assert (other != demo).all() and set(other) == set(range(N))
    anchors.query_demos = np.array([2, 5, 7])
    other = anchors.other_demos(demo)
    assert (other != demo).all() and set(other) == {2, 5, 7}
    assert set(anchors.sample(100)["demo"]) == {2, 5, 7}


def test_frames_are_the_ones_named():
    dataset = demos(action_horizon=2)
    out = UniformAnchorPolicy(dataset, make_policy()).sample_anchors(dataset.sample(50))
    for i, (j, t) in enumerate(zip(out["demo"], out["step"])):
        row, last = dataset.first_action[j] + t, dataset.first_action[j] + dataset.lengths[j] - 1
        assert np.array_equal(out["obs"]["state"][i], dataset.obs_of(j)["state"][t])
        assert np.array_equal(out["action"][i], dataset.actions[[row, min(row + 1, last)]])
    assert out["weight"].shape == (50, 1) and (out["weight"] == 1).all()


def test_training_examples_come_with_anchors_from_other_demos():
    np.random.seed(0)
    for anchors in (UniformAnchorPolicy(demos(), make_policy()), SyncAnchorPolicy(demos(), make_policy()), learned()):
        anchors.query_demos = np.array([2, 5, 7])
        batch, K = anchors.sample(300), anchors.candidates_per_query
        assert set(batch["demo"]) == {2, 5, 7} and len(batch["anchor"]["demo"]) == 300 * K
        assert (np.repeat(batch["demo"], K) != batch["anchor"]["demo"]).all()
        assert batch["obs"]["state"].shape == (300, OBS) and batch["action"].shape == (300, 1, D)


def test_goals_of_the_demos_with_an_observation_after_the_last_action():
    arrays = demos()
    longer = [{"obs": {k: np.concatenate([x, x[-1:] + 9]) for k, x in arrays.obs_of(j).items()},
               "action": np.zeros((n, D))} for j, n in enumerate(arrays.lengths)]
    anchors = SyncAnchorPolicy(Demonstrations.from_list(longer), make_policy())
    assert np.array_equal(anchors.retrieval.goals, [demo["obs"]["goal"][0] for demo in longer])


# --- Goal retrieval ---------------------------------------------------------------------------------------------

def test_goal_retrieval():
    goals = np.random.default_rng(1).normal(size=(9, 2)).astype(np.float32)
    retrieval, query = GoalRetrieval(goals), np.array([[0.1, -0.4], [2.0, 1.0]], dtype=np.float32)
    assert len(retrieval.changes) == 45
    assert all(any(np.allclose(c, a - b) for a in goals for b in goals) for c in retrieval.changes)
    expected = [[min(np.linalg.norm((q - g) - c) for c in retrieval.changes) for g in goals] for q in query]
    assert np.allclose(retrieval.scores(query[0]), expected[0]) and np.allclose(retrieval.scores(query[1]), expected[1])
    for chunk in (1, 100, 10 ** 6):
        assert np.allclose(retrieval.scores_32bit(query, chunk=chunk), expected, atol=1e-6)
    assert np.array_equal(GoalRetrieval(goals).changes, retrieval.changes)  # always the same pairs


def test_nearest_goal_order():
    scores, distance = np.array([0.2, 0.1, 0.1 + 1e-9, 0.3]), np.array([0.0, 5.0, 1.0, 0.0])
    assert nearest_goal_order(scores, distance).tolist() == [2, 1, 0, 3]
    first = {nearest_goal_order(np.zeros(3), np.array([1.0, 1.0, 2.0]))[0] for _ in range(50)}
    assert first == {0, 1}  # equal in both: at random


# --- Uniform and sync -------------------------------------------------------------------------------------------

def test_uniform_rollout():
    anchors = UniformAnchorPolicy(demos(), make_policy())
    picks = [anchors.select(None, 3) for _ in range(300)]
    assert {int(p["demo"][0]) for p in picks} == set(range(N))
    assert {int(p["step"][0]) for p in picks} >= set(range(20))


def test_sync_training():
    dataset = demos()
    anchors, query = SyncAnchorPolicy(dataset, make_policy()), dataset.sample(500)
    out = anchors.sample_anchors(query)
    assert (out["demo"] != query["demo"]).all()
    assert np.array_equal(out["step"], np.minimum(query["step"], anchors.lengths[out["demo"]] - 1))
    assert (out["step"] < query["step"]).any()


def test_sync_rollout_keeps_one_demo():
    anchors = SyncAnchorPolicy(demos(), make_policy())
    a, b = step_obs(anchors.dataset, 0, 0), step_obs(anchors.dataset, 1, 0)
    best = [int(np.argmin(anchors.retrieval.scores(x["goal"]))) for x in (a, b)]
    assert best[0] != best[1]
    out = [anchors.select(a, 0), anchors.select(b, 7), anchors.select(b, 99)]
    assert [int(x["demo"][0]) for x in out] == [best[0]] * 3
    assert [int(x["step"][0]) for x in out] == [0, 7, anchors.lengths[best[0]] - 1]
    anchors.reset()
    assert anchors.select(b, 0)["demo"][0] == best[1]


def test_sync_with_features_of_goal_images():
    dataset = demos()
    dataset.obs["goal_repr"] = np.repeat(np.eye(N, dtype=np.float32), dataset.lengths, axis=0)
    anchors = SyncAnchorPolicy(dataset, make_policy(), goal_feature="goal_repr")
    assert anchors.select({"goal_repr": np.eye(N)[4] * 0.9}, 2)["demo"][0] == 4
    assert anchors.select({"goal_repr": np.eye(N)[5]}, 2)["demo"][0] == 4  # kept for the whole episode
    anchors.reset()
    assert anchors.select({"goal_repr": np.eye(N)[5]}, 2)["demo"][0] == 5


@pytest.mark.parametrize("cls", [UniformAnchorPolicy, SyncAnchorPolicy])
def test_excluded_pairs(cls):
    dataset = demos(3)
    anchors = cls(dataset, make_policy())
    pairs = [(0, t, 1, s) for t in range(30) for s in range(30)]
    anchors.exclude_pairs(pairs)
    query = dataset.sample(600)
    out = anchors.sample_anchors(query)
    assert (out["demo"][query["demo"] == 0] == 2).all()
    assert set(out["demo"][query["demo"] == 1]) == {0, 2}


@pytest.mark.parametrize("cls", [SyncAnchorPolicy, UniformAnchorPolicy])
def test_anchors_that_replace_excluded_ones_are_inside_their_demonstration(cls):
    anchors = cls(demos(3), make_policy())  # 20, 21 and 22 steps
    anchors.exclude_pairs([(0, t, 2, s) for t in range(22) for s in range(22)])
    out = anchors.sample_anchors(anchors.dataset.sample(3000))
    assert (out["step"] < anchors.lengths[out["demo"]]).all()


# --- DARP's neighbours ------------------------------------------------------------------------------------------

OPTIONS = dict(num_near=15, keep_share=0.4, lookback=4, decay=-0.5)


def slow_neighbours(anchors, past, own=None):
    """The same by the definition: `past` (T, OBS) is the encoded and normalised past of one query, newest last."""
    encoded = [(torch.as_tensor(anchors.dataset.obs_of(j)["state"]) - 1) / 2 for j in range(N)]
    frames = [(j, t) for j, x in enumerate(encoded) for t in range(len(x)) if (j, t) != own]
    now = sorted(frames, key=lambda f: float((encoded[f[0]][f[1]] - past[-1]).norm()))[:OPTIONS["num_near"]]

    def distance(frame):
        j, t = frame
        return sum(float((encoded[j][t - s] - past[-1 - s]).norm()) * (s + 1) ** OPTIONS["decay"]
                   for s in range(min(t + 1, len(past), OPTIONS["lookback"])))
    return sorted(now, key=distance)[:6]


def test_nearest_frames_in_training():
    dataset = demos()
    anchors = NearestFrames(dataset, make_policy(), **OPTIONS)
    assert anchors.candidates_per_query == 6
    query = {"demo": np.array([0, 4, 7, 7]), "step": np.array([0, 2, 11, 19])}
    out = anchors.sample_anchors(query)
    found = list(zip(out["demo"].tolist(), out["step"].tolist()))
    for i, (j, t) in enumerate(zip(query["demo"], query["step"])):
        past = (torch.as_tensor(dataset.obs_of(j)["state"][:t + 1]) - 1) / 2
        assert found[6 * i:6 * i + 6] == slow_neighbours(anchors, past, own=(j, t))


@pytest.mark.parametrize("lookback", [1, 4])
def test_nearest_frames_in_a_rollout(lookback):
    anchors = NearestFrames(demos(), make_policy(), **{**OPTIONS, "lookback": lookback})
    states = np.random.default_rng(3).normal(size=(7, OBS)).astype(np.float32)
    for _ in range(2):
        for t, state in enumerate(states):
            anchors.observe({"state": state})
            out = anchors.select(None, t)
            expected = slow_neighbours(anchors, (torch.as_tensor(states[max(0, t + 1 - lookback):t + 1]) - 1) / 2)
            assert list(zip(out["demo"].tolist(), out["step"].tolist())) == expected
        anchors.reset()


# --- Learned: candidates ----------------------------------------------------------------------------------------

def test_scorer_and_policy_use_different_demos():
    anchors = learned()
    assert len(anchors.scorer_demos) == 2 and not set(anchors.scorer_demos) & set(anchors.query_demos)
    assert sorted([*anchors.scorer_demos, *anchors.query_demos]) == list(range(N))
    assert set(anchors.sample(300)["demo"]) == set(anchors.query_demos)
    assert list(learned(seed=1).scorer_demos) != list(anchors.scorer_demos)


def test_candidates_match_the_phase_and_the_window():
    anchors = learned(window=0.2)
    demo, step = (x.reshape(-1) for x in np.meshgrid(np.arange(N), np.arange(20)))
    a_demo, a_step = anchors.candidates(demo, step)
    assert a_demo.shape == a_step.shape == (len(demo), 4, 4)
    assert (a_demo == a_demo[:, :, :1]).all() and (a_demo != demo[:, None, None]).all()
    start = np.array([0, 6, 12])
    phase = (step >= 6).astype(int) + (step >= 12)
    length = np.where(phase == 2, anchors.lengths[a_demo[..., 0]].T - 12, 6).T
    centre = start[phase][:, None] + np.minimum((step - start[phase])[:, None], length - 1)
    half = np.floor(0.2 * (length - 1))
    assert (np.abs(a_step - centre[..., None]) <= half[..., None]).all()
    assert (a_step >= start[phase][:, None, None]).all()
    reached = np.abs(a_step - centre[..., None]).max(axis=2) == half
    assert reached.mean() > 0.8  # the whole window is used, not just its centre


def test_candidates_without_phases_cover_the_demo():
    anchors = learned(phases=False, demos_per_query=2, frames_per_demo=5)
    demo = np.repeat(np.arange(N), 40)
    a_demo, a_step = anchors.candidates(demo, np.zeros_like(demo))
    assert (a_demo != demo[:, None, None]).all()
    part = a_step * 5 / anchors.lengths[a_demo]
    assert (part >= np.arange(5) - 0.26).all() and (part < np.arange(1, 6)).all()  # one in each fifth


@pytest.mark.parametrize("phases", [True, False])
@pytest.mark.parametrize("share", [0.0, 1.0])
def test_where_candidate_demos_come_from(phases, share):
    anchors = learned(phases=phases, random_share=share, num_retrieved=3)
    scores = np.array([anchors.retrieval.scores(g) for g in anchors.retrieval.goals])
    np.fill_diagonal(scores, np.inf)
    demo = np.repeat(np.arange(N), 60)
    found = anchors.candidates(demo, np.zeros_like(demo))[0]
    for j in range(N):
        used = set(found[demo == j].reshape(-1))
        if share == 1:
            assert used == set(range(N)) - {j}
        else:
            assert len(used) == 3 and np.allclose(sorted(scores[j][list(used)]), np.sort(scores[j])[:3], atol=1e-6)


def test_demos_without_the_phase_are_not_used():
    anchors = learned()
    anchors.table.length[3:, 2] = 0
    found = anchors.candidates(np.repeat(np.arange(3), 50), np.full(150, 15))[0]
    assert set(found.reshape(-1)) == {0, 1, 2}
    anchors.table.length[:, 2] = 0  # none is left: any other demonstration, any frame
    demo, step = anchors.candidates(np.zeros(200, dtype=int), np.full(200, 15))
    assert set(demo.reshape(-1)) == set(range(1, N)) and step.min() == 0 and step.max() >= 20


def test_noise_moves_candidates_to_a_neighbouring_phase():
    anchors = learned(phase_noise=PhaseNoise(0.0, 1.0))
    step = anchors.candidates(np.zeros(200, dtype=int), np.full(200, 1))[1]
    phase = (step >= 6).astype(int)
    assert (phase == phase[:, :1, :1]).all() and 0.3 < phase[:, 0, 0].mean() < 0.7 and step.max() < 12


# --- Learned: training ------------------------------------------------------------------------------------------

def test_trust_grows_from_zero():
    anchors = learned(max_trust=0.6, trust_ramp=(0.1, 0.3))
    for step, expected in ((0, 0), (10, 0), (20, 0.3), (30, 0.6), (100, 0.6)):
        anchors.before_step(step, 100)
        assert anchors.trust == pytest.approx(expected)
    anchors.trust_ramp = (0.0, 0.0)
    anchors.before_step(0, 100)
    assert anchors.trust == 0.6


@pytest.mark.parametrize("J, M", [(4, 4), (1, 8)])
def test_weights(J, M):
    anchors = learned(demos_per_query=J, frames_per_demo=M)
    query, K = anchors.sample(5), J * M
    out = anchors.sample_anchors(query)
    assert (out["weight"] == 1).all() and len(out["demo"]) == 5 * K
    anchors.trust = 0.5
    out = anchors.sample_anchors(query)
    weight = out["weight"].view(5, K)
    assert torch.allclose(weight.mean(1), torch.ones(5)) and weight.std() > 0 and weight.min() >= 0.5
    same = lambda x: (x - 1) / 2
    q = same(query["obs"]["state"]).repeat_interleave(K, 0)
    p = anchors.scorer(q, same(out["obs"]["state"]), torch.full((1, OBS), 0.5)).view(5, K).softmax(1)
    assert torch.allclose(weight, 0.5 + 0.5 * K * p, atol=1e-5) and not weight.requires_grad


def test_scorer_input():
    scorer = learned().scorer
    query, anchor, seen = torch.randn(4, OBS), torch.randn(4, OBS), []
    scorer.trunk.register_forward_pre_hook(lambda _, x: seen.append(torch.cat(x, dim=-1)))
    scale = torch.arange(1.0, OBS + 1)[None]
    plain = scorer(query, anchor, scale)
    d, n = query - anchor, (query - anchor).norm(dim=1, keepdim=True)
    assert torch.allclose(seen[0], torch.cat([d / scale, d / n, n.log(), anchor], 1), atol=1e-4)
    with torch.no_grad():
        scorer.temperature.fill_(0.5)
        assert torch.allclose(scorer(query, anchor, scale), 2 * plain)
        scorer.temperature.fill_(-1)
        assert torch.allclose(scorer(query, anchor, scale), 100 * plain)


def test_restart_depends_only_on_the_seed():
    a, b = learned(scorer_seed=3).scorer, learned().scorer
    b.temperature.data.fill_(2.0)
    torch.manual_seed(5)
    b.restart(3)
    after = torch.rand(1)
    torch.manual_seed(5)
    assert after == torch.rand(1)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    b.restart(4)
    assert not torch.equal(a.trunk[0].weight if hasattr(a.trunk, "__getitem__") else next(a.parameters()),
                           b.trunk[0].weight if hasattr(b.trunk, "__getitem__") else next(b.parameters()))


def test_update_teaches_the_scorer_and_touches_nothing_else():
    policy = make_policy()
    anchors = learned(policy, lr=1e-2)
    errors = {}

    def by_step(policy, demo, step, query, anchor):  # frames later in the demonstration are worse
        errors["seen"] = set(demo)
        return torch.as_tensor(anchor[1], dtype=torch.float32).view(len(demo), -1)

    anchors.policy_errors = by_step
    before = [p.clone() for p in policy.parameters()]
    np.random.seed(1)
    torch.manual_seed(1)
    losses = []
    for step in range(60):
        anchors.update(policy, step)
        losses.append(anchors.last_loss)
    draws = np.random.rand(), torch.rand(1)
    np.random.seed(1)
    torch.manual_seed(1)
    assert draws == (np.random.rand(), torch.rand(1))
    assert np.mean(losses[-10:]) < np.mean(losses[:10]) - 0.2
    assert errors["seen"] <= set(anchors.scorer_demos)
    assert all(torch.equal(a, b) and b.grad is None for a, b in zip(before, policy.parameters()))


def test_update_keeps_some_entropy():
    def entropy(min_entropy, updates, sharper=4):
        anchors = learned(min_entropy=min_entropy, lr=1e-2)
        anchors.policy_errors = lambda *_: torch.zeros(32, 16)  # nothing to learn, so only the entropy matters
        with torch.no_grad():
            [p.mul_(sharper) for p in anchors.scorer.trunk.parameters() if p.dim() == 2]
        for i in range(updates):
            anchors.update(anchors.policy, i)
        anchors.trust = 1.0
        p = anchors.sample(200)["anchor"]["weight"].view(200, -1) / 16
        return -(p * p.clamp(min=1e-12).log()).sum(1).mean().item() / math.log(16)
    before = entropy(0.6, 0)
    assert before < 0.5 and entropy(0.0, 50) == before and entropy(0.6, 100) > before + 0.2
    assert entropy(0.6, 50, sharper=1) == entropy(0.6, 0, sharper=1) > 0.9  # enough entropy: no penalty


def test_when_the_scorer_learns():
    policy, average, seen = make_policy(), make_policy(), []
    for frozen, expected in ((False, [0, 3, 6]), (True, [])):
        anchors = learned(policy, update_every=3, frozen=frozen)
        anchors.update = lambda used, step: seen.append((used is average, step))
        [anchors.after_step(step, average) for step in range(8)]
        assert seen == [(True, step) for step in expected]
        seen.clear()


def test_updates_depend_on_the_seed_of_the_scorer_and_the_step():
    def weights(scorer_seed, step):
        anchors = learned(scorer_seed=scorer_seed)
        anchors.scorer.restart(0)
        anchors.update(anchors.policy, step)
        return torch.cat([p.detach().flatten() for p in anchors.scorer.parameters()])
    assert torch.equal(weights(1, 5), weights(1, 5))
    assert not torch.equal(weights(1, 5), weights(2, 5)) and not torch.equal(weights(1, 5), weights(1, 6))


def test_logs():
    anchors = learned()
    assert math.isnan(anchors.logs()["scorer_loss"]) and anchors.logs()["trust"] == 0
    anchors.before_step(100, 100)
    anchors.after_step(0, anchors.policy)
    assert anchors.logs() == {"scorer_loss": anchors.last_loss, "trust": 0.5} and math.isfinite(anchors.last_loss)


def test_policy_errors():
    H = 2
    anchors = learned(make_policy(horizon=H), demos_per_query=1, frames_per_demo=3, num_noises=2)
    policy, dataset = anchors.policy, anchors.dataset
    demo, step = np.array([0, 5]), np.array([3, 8])
    query, anchor = (np.repeat(demo, 3), np.repeat(step, 3)), (np.array([1, 2, 3, 4, 6, 7]), np.arange(6))
    torch.manual_seed(0)
    got = anchors.policy_errors(policy, demo, step, query, anchor)
    torch.manual_seed(0)
    expected = torch.zeros(2, 3)
    clean = Scale().normalize(dataset.fetch_action(demo, step))
    for _ in range(2):
        noise, t = torch.randn(2, H, D), torch.rand(2)
        for b in range(2):
            for k in range(3):
                one = slice(3 * b + k, 3 * b + k + 1)
                x, y, s = clean[b:b + 1], noise[b:b + 1], t[b:b + 1]
                pair = policy.encode_pair(dataset.fetch_obs(demo[b:b + 1], step[b:b + 1]),
                                          dataset.fetch_obs(anchor[0][one], anchor[1][one]))
                out = policy.net(policy.interpolate(x, y, s), s, *pair)
                expected[b, k] += (out - policy.target(x, y)).square().mean() / 2
    assert torch.allclose(got, expected, atol=1e-5)


def test_standardize():
    x = torch.tensor([[1.0, 2.0, 3.0, 10.0], [4.0, 4.0, 4.0, 5.0]])
    assert row_median(x).flatten().tolist() == [2.5, 4.0]
    assert torch.allclose(standardize(x)[0], torch.tensor([-1.5, -0.5, 0.5, 7.5]))


def test_isolated_random():
    np.random.seed(0)
    torch.manual_seed(0)
    draws = []
    for key in (["a", 1], ["a", 1], ["a", 2]):
        with isolated_random(key, "cpu"):
            draws.append((np.random.rand(), torch.rand(1).item()))
    assert draws[0] == draws[1] != draws[2]
    now = np.random.rand(), torch.rand(1)
    np.random.seed(0)
    torch.manual_seed(0)
    assert now == (np.random.rand(), torch.rand(1))


def test_encodings_of_a_trained_encoder_carry_gradients():
    policy = make_policy(trainable=True)
    query = learned(policy).sample(4)
    assert "encoded" not in learned().sample_anchors(query)  # a frozen encoder needs no gradients
    out = learned(policy).sample_anchors(query)
    assert torch.equal(out["query_encoded"][::16], policy.obs_encoder(query["obs"]))
    assert torch.equal(out["encoded"], policy.obs_encoder(out["obs"]))
    (out["query_encoded"].sum() + out["encoded"].sum()).backward()
    assert policy.obs_encoder.gain.grad.abs().sum() > 0


# --- Learned: rollout -------------------------------------------------------------------------------------------

def test_rollout_uses_the_phase_of_the_episode():
    anchors = learned(window=0.0)
    demo = 3
    for _ in range(2):
        for t in range(20):
            obs = step_obs(anchors.dataset, demo, t)
            anchors.observe(obs)
            out = anchors.select(obs, t)
            phase = int(t >= 8) + int(t >= 14)  # two steps later than the rule, because of the three votes
            start = [0, 6, 12][phase]
            last = np.where(phase == 2, anchors.lengths[anchors.choice["demo"]] - 1, start + 5)
            assert anchors.choice["phase"] == phase
            assert np.array_equal(anchors.choice["step"], np.minimum(t, last))
            assert len(set(anchors.choice["demo"])) == len(anchors.choice["demo"]) == 4
            best = anchors.choice["best"]
            assert (out["demo"][0], out["step"][0]) == (anchors.choice["demo"][best], anchors.choice["step"][best])
        anchors.reset()
        assert anchors.tracker.phase == 0


@pytest.mark.parametrize("J, M", [(4, 4), (1, 16)])
def test_rollout_picks_the_best_score(J, M):
    anchors = learned(phases=False, demos_per_query=J, frames_per_demo=M, num_retrieved=5)
    obs = step_obs(anchors.dataset, 2, 4)
    goal_scores = anchors.retrieval.scores_32bit(obs["goal"][None])[0].numpy()
    best = np.argsort(goal_scores)[:4 if J > 1 else 5]  # as many as in training, or all that are retrieved
    prior = np.exp(-(goal_scores[best] - goal_scores[best[0]]) / 0.05)
    prior /= prior.sum()
    anchors.select(obs, 4)
    c = anchors.choice
    assert list(dict.fromkeys(c["demo"])) == list(best) and len(c["demo"]) == anchors.lengths[best].sum()
    query = torch.as_tensor(obs["state"])[None].expand(len(c["demo"]), -1)
    scores = anchors.score(query, anchors.encode(c["demo"], c["step"])).detach()
    w = torch.as_tensor(prior[[list(best).index(j) for j in c["demo"]]], dtype=torch.float32)
    if J > 1:
        expected = (scores + w.log()).softmax(0)
    else:
        expected = torch.cat([w[c["demo"] == j] * scores[c["demo"] == j].softmax(0) for j in best])
        for j in best:  # only the four best frames of each demonstration count
            part = expected[c["demo"] == j]
            expected[c["demo"] == j] = part * (part >= part.sort().values[-4])
        expected /= expected.sum()
    assert torch.allclose(c["weight"], expected, atol=1e-5) and c["best"] == int(expected.argmax())


@pytest.mark.parametrize("phases", [True, False])
def test_rollout_as_in_algorithm_2(phases):
    anchors = learned(phases=phases, window=0.5, draw_frame=True)
    with torch.no_grad():
        [p.mul_(3) for p in anchors.scorer.parameters() if p.dim() == 2]
    obs = step_obs(anchors.dataset, 2, 0)
    anchors.observe(obs)
    frames, count = [], 2000
    for _ in range(count):
        out = anchors.select(obs, 0)
        frames.append(int(out["step"][0]))
        assert out["demo"][0] == anchors.retrieve(obs)[0][0]
    p = anchors.score(torch.as_tensor(obs["state"])[None].expand(len(anchors.choice["step"]), -1),
                      anchors.encode(anchors.choice["demo"], anchors.choice["step"])).softmax(0).detach()
    assert np.array_equal(anchors.choice["step"], np.arange(3 if phases else anchors.lengths[out["demo"][0]]))
    drawn = np.bincount(frames, minlength=len(p)) / count
    assert np.abs(drawn - p.numpy()).max() < 0.04 and (drawn > 0).sum() > 1


def test_rollout_replaces_demos_that_never_reach_the_phase():
    anchors = learned(num_retrieved=4)
    obs = step_obs(anchors.dataset, 2, 0)
    order = anchors.retrieve(obs)[0]
    anchors.table.length[order[1], 0] = 0
    anchors.observe(obs)
    anchors.select(obs, 0)
    assert list(dict.fromkeys(anchors.choice["demo"])) == [order[0], order[4], order[2], order[3]]


def test_rollout_follows_a_goal_that_moves():
    anchors = learned(phases=False)
    a, b = (step_obs(anchors.dataset, j, 0) for j in (0, 1))
    first = anchors.retrieve(a)[0].copy()
    assert anchors.retrieve(a)[0] is anchors.order and not np.array_equal(anchors.retrieve(b)[0], first)


def test_progress_belongs_to_the_label():
    class Phases:
        num_phases = 3

        def label_demos(self, dataset):
            steps = [np.arange(n) for n in dataset.lengths]
            return [(t >= 6).astype(int) + (t >= 12) for t in steps], [np.minimum(t % 6 / 5, 1) for t in steps]

        def reset(self):
            pass

        def update(self, obs):
            return obs
    anchors = LearnedAnchorPolicy(demos(), make_policy(), phases=Phases(), window=0.0)
    seen = []
    for obs in ((0, 0.4), (1, 0.1), (1, 0.2), (1, 0.3), (0, 0.9)):
        anchors.observe(obs)
        seen.append(anchors.progress)
    assert seen == [0.4, 1.0, 1.0, 0.3, 0.0]
    anchors.progress = 0.4
    anchors.select(step_obs(anchors.dataset, 0, 0), 9)
    assert (anchors.choice["step"] == 8).all()  # phase 1 begins at 6, and 0.4 of it is two steps later


def test_large_trainable_encoders_get_small_batches():
    policy = make_policy(trainable=True)
    anchors = learned(policy, phases=False)
    policy.obs_encoder.rows.clear()
    demo = np.repeat(np.arange(N), 20)
    parts = anchors.encode_in_chunks(demo, np.tile(np.arange(20), N))
    assert policy.obs_encoder.rows == [128, 112]
    assert torch.equal(parts, anchors.encode(demo, np.tile(np.arange(20), N)))


# --- Weights -----------------------------------------------------------------------------------------------------

def test_only_the_scorer_is_saved():
    anchors = learned()
    assert all(k.startswith("scorer.") for k in anchors.state_dict())
    assert not UniformAnchorPolicy(demos(), make_policy()).state_dict()


def test_anchors_need_another_demonstration():
    with pytest.raises(ValueError, match="at least two"):
        SyncAnchorPolicy(demos(1), make_policy())


def test_rollouts_use_as_many_demonstrations_as_training_also_without_phases():
    anchors = learned(phases=False, demos_per_query=2)
    anchors.reset()
    obs = step_obs(anchors.dataset, 0, 3)
    anchors.observe(obs)
    anchors.select(obs, 3)
    assert len(set(anchors.choice["demo"])) == 2


def test_darp_needs_a_frozen_encoder_and_enough_frames():
    with pytest.raises(ValueError, match="frozen"):
        NearestFrames(demos(), make_policy(trainable=True), num_near=5)
    with pytest.raises(ValueError, match="number of frames"):
        NearestFrames(demos(2), make_policy(), num_near=1000)
