"""The training loop, the average of the weights, and seeds."""
import random

import numpy as np
import pytest
import torch
import torch.nn as nn
from test_anchors import demos, learned, make_policy

from bfp.anchors import AnchorPolicy
from bfp.data import Demonstrations
from bfp.encoders import ObsEncoder
from bfp.policies import FlowPolicy
from bfp.policies.base import Policy
from bfp.seed import set_seed
from bfp.training import Average, train

DECAY = [0, 0, 1 - 2 ** -0.75, 1 - 3 ** -0.75, 1 - 4 ** -0.75]  # of the average at each step


class Slope(Policy):
    """One weight with the loss `slope * weight`. It writes down its gradient and weight after every step."""

    def __init__(self, slope=lambda step: 1.0, start=0.0):
        super().__init__(1)
        self.weight = nn.Parameter(torch.full((1,), start))
        self.slope, self.grads, self.values, self.batches = slope, [], [], []

    def loss(self, batch):
        self.batches.append(batch)
        return (self.weight * self.slope(len(self.grads))).sum()

    def after_step(self):
        self.grads.append(self.weight.grad.item())
        self.values.append(self.weight.item())


class Batches:
    action_horizon = 1

    def sample(self, batch_size):
        return batch_size


def average(values):
    out = 0.0
    for decay, value in zip(DECAY, values):
        out = decay * out + (1 - decay) * value
    return out


# --- Average ----------------------------------------------------------------------------------------------------

def test_average_of_the_weights():
    policy = Slope(start=7.0)
    averaged, values = Average(policy), [1.0, 3.0, -2.0, 5.0, 8.0]
    for n, value in enumerate(values, 1):
        policy.weight.data.fill_(value)
        averaged.update(policy)
        assert averaged.weights(policy)["weight"].item() == pytest.approx(average(values[:n]), rel=1e-5)
    assert policy.weight.item() == 8 and not averaged.policy.training


def test_the_decay_has_a_limit():
    policy = Slope()
    averaged = Average(policy, max_decay=0.5)
    averaged.num_updates = 10 ** 6
    policy.weight.data.fill_(1.0)
    averaged.update(policy)
    assert averaged.policy.weight.item() == 0.5


class Image(nn.Module):
    """An image network with batch normalisation."""
    output_dim = 3

    def __init__(self):
        super().__init__()
        self.layer, self.norm = nn.Linear(3, 3), nn.BatchNorm1d(3)

    def forward(self, images):
        return self.norm(self.layer(images.float().mean(dim=(1, 2)) / 255))


def image_policy(frozen):
    dataset = Demonstrations([6, 6], np.random.rand(12, 2), {
        "x": np.random.rand(12, 1), "front": np.random.randint(0, 255, (12, 4, 4, 3), dtype=np.uint8)})
    encoder = ObsEncoder({"x": 1}, ["front"], Image, frozen=frozen)
    policy = FlowPolicy(2, encoder, hidden_dim=8, hidden_depth=1)
    policy.normalizer = dataset.fit_normalizer({"obs.x": "std", "obs.front": "identity", "action": "std"})
    return policy, dataset


def test_a_trained_image_network_keeps_its_last_weights():
    policy, _ = image_policy(frozen=False)
    averaged = Average(policy)
    for _ in range(4):
        with torch.no_grad():
            [x.add_(torch.randn_like(x)) for x in policy.parameters()]
            policy.obs_encoder.image_models["front"].norm.running_mean.add_(1)
        averaged.update(policy)
    now, got = policy.state_dict(), averaged.weights(policy)
    assert got.keys() == now.keys()
    for name in now:
        assert torch.equal(got[name], now[name]) == name.startswith(("obs_encoder.", "normalizer.")), name
    # The scorer learns from the averaged policy, whose image network is averaged too, but not its batch normalisation.
    own, last = (p.obs_encoder.image_models["front"] for p in (averaged.policy, policy))
    assert not torch.equal(own.layer.weight, last.layer.weight)
    for name in ("weight", "bias", "running_mean"):
        assert torch.equal(getattr(own.norm, name), getattr(last.norm, name))


def test_weights_leave_out_a_frozen_image_network():
    policy, _ = image_policy(frozen=True)
    assert Average(policy).weights(policy).keys() == policy.weights().keys()
    assert not any("image_models" in name for name in policy.weights())


# --- Training loop ----------------------------------------------------------------------------------------------

def test_training_ends_with_the_averaged_weights():
    policy = Slope()
    train(policy, Batches(), num_steps=5, batch_size=3, lr=0.1)
    assert policy.values == pytest.approx([-0.1, -0.2, -0.3, -0.4, -0.5], abs=1e-5) and policy.batches == [3] * 5
    assert policy.weight.item() == pytest.approx(average(policy.values), rel=1e-5) != policy.values[-1]
    policy = Slope()
    train(policy, Batches(), num_steps=5, lr=0.1, average=False)
    assert policy.weight.item() == policy.values[-1]


@pytest.mark.parametrize("averaged", [True, False])
def test_when_checkpoints_are_saved(averaged):
    policy, saved, logged = Slope(), [], []
    train(policy, Batches(), num_steps=5, lr=0.1, average=averaged, save_steps=(2, 4),
          save=lambda step, weights: saved.append((step, weights["weight"].item())),
          log=lambda step, values: logged.append((step, values)))
    assert [step for step, _ in saved] == [2, 4, 5]
    expected = [average(policy.values[:n]) if averaged else policy.values[n - 1] for n in (2, 4, 5)]
    assert [weight for _, weight in saved] == pytest.approx(expected, rel=1e-5)
    assert [step for step, _ in logged] == [0, 1, 2, 3, 4]
    assert logged[2][1] == {"loss": pytest.approx(policy.values[1])}  # of the weights before the step


def test_a_checkpoint_at_the_last_step_is_saved_once():
    steps = []
    train(Slope(), Batches(), num_steps=2, save_steps=(1, 2), save=lambda step, _: steps.append(step))
    assert steps == [1, 2]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("max_norm", [1.0, None])
def test_training_stops_at_a_gradient_that_is_not_finite(bad, max_norm):
    policy = Slope(slope=lambda step: bad if step == 2 else 1.0)
    with pytest.raises(RuntimeError, match="non-finite"):
        train(policy, Batches(), num_steps=5, max_norm=max_norm)
    assert len(policy.grads) == 2 and policy.weight.isfinite().all()


def test_long_gradients_are_cut():
    for max_norm, expected in ((2.0, [1, 2, 2]), (None, [1, 5, 50])):
        policy = Slope(slope=lambda step: [1.0, 5.0, 50.0][step])
        train(policy, Batches(), num_steps=3, max_norm=max_norm)
        assert policy.grads == pytest.approx(expected, rel=1e-4)


def test_warm_up_and_cosine():
    policy = Slope()
    train(policy, Batches(), num_steps=8, lr=1.0, warmup_steps=4)
    steps = -np.diff([0.0, *policy.values])
    assert steps == pytest.approx([0, 0.25, 0.5, 0.75, 1, 0.5 + 0.5 ** 1.5, 0.5, 0.5 - 0.5 ** 1.5], abs=1e-4)


def test_options_of_the_optimizer():
    policy = Slope(slope=lambda step: 0.0, start=1.0)
    train(policy, Batches(), num_steps=1, lr=0.1, optimizer="AdamW", weight_decay=0.5, average=False)
    assert policy.weight.item() == pytest.approx(1 - 0.1 * 0.5)
    slope = [1.0, -1.0]
    # Without a memory, only the last gradient decides.
    for betas, moved in (((0.0, 0.0), 0.1), ((0.9, 0.9), 0.1 * 0.1 / 1.9)):
        policy = Slope(slope=lambda step: slope[step])
        train(policy, Batches(), num_steps=2, lr=0.1, betas=betas, average=False)
        assert policy.values[1] - policy.values[0] == pytest.approx(moved, rel=1e-3)


def test_frozen_weights_are_not_trained():
    policy, dataset = image_policy(frozen=True)
    before = {k: x.clone() for k, x in policy.state_dict().items()}
    train(policy, dataset, num_steps=3, batch_size=4, lr=0.01, weight_decay=0.1)
    changed = {k for k, x in policy.state_dict().items() if not torch.equal(x, before[k])}
    assert changed == {k for k in before if k.startswith("net.")}


def test_the_anchor_policy_is_told_about_every_step():
    calls = []

    class Anchors(AnchorPolicy):
        def sample(self, batch_size):
            calls.append("sample")

        def before_step(self, step, num_steps):
            calls.append(("before", step, num_steps))

        def after_step(self, step, averaged_policy):
            calls.append(("after", step, averaged_policy.weight.item()))

        def logs(self):
            return {"extra": 5}

    policy, logged = Slope(), []
    anchors = Anchors(demos(), policy)
    train(policy, anchors, num_steps=3, lr=0.1, log=lambda step, values: logged.append(values))
    assert calls == [x for step in range(3) for x in (("before", step, 3), "sample", (
        "after", step, pytest.approx(average(policy.values[:step + 1]), rel=1e-5)))]
    assert logged[1] == {"loss": pytest.approx(-0.1), "extra": 5}


@pytest.mark.parametrize("trainable", [False, True])
def test_training_with_learned_anchors(trainable):
    policy = make_policy(trainable)
    anchors, losses = learned(policy, update_every=2, lr=1e-2), []
    scorer = [p.clone() for p in anchors.scorer.parameters()]
    train(policy, anchors, num_steps=150, batch_size=16, lr=3e-3,
          log=lambda step, values: losses.append(values["loss"]))
    assert np.mean(losses[-20:]) < 0.8 * np.mean(losses[:20]) and anchors.trust == 0.5
    assert not all(torch.equal(a, b) for a, b in zip(scorer, anchors.scorer.parameters()))
    assert torch.equal(policy.obs_encoder.gain, torch.ones(6)) == (not trainable)


# --- Seeds ------------------------------------------------------------------------------------------------------

def test_seeds():
    try:
        draws = []
        for seed in (3, 3, 4):
            set_seed(seed)
            draws.append((random.random(), np.random.rand(), torch.rand(1).item()))
        assert draws[0] == draws[1] and all(a != b for a, b in zip(draws[0], draws[2]))
        assert torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.benchmark
        set_seed(3, deterministic=False)
        assert not torch.are_deterministic_algorithms_enabled() and torch.rand(1).item() == draws[0][2]
    finally:
        torch.use_deterministic_algorithms(False)


def test_the_data_must_have_the_horizon_of_the_policy():
    with pytest.raises(ValueError, match="predicts 1 actions"):
        train(make_policy(), demos(action_horizon=2), num_steps=1)


def test_saved_weights_do_not_change_later():
    kept = []
    train(Slope(), Batches(), num_steps=3, average=False, save_steps=(1,), save=lambda _, x: kept.append(x["weight"]))
    assert kept[0].item() != kept[1].item()
