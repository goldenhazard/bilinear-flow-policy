"""BFP, Flow, BT, DARP and CTA: shapes, losses, sampling, gradients, and their weights."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from bfp.baselines.cta import CTAPolicy, HindsightSampler
from bfp.baselines.darp import DARPPolicy
from bfp.data import Demonstrations
from bfp.encoders import ObsEncoder
from bfp.encoders.images import pixels
from bfp.policies import BilinearFlowPolicy, BilinearTransduction, ConcatFlowPolicy, FlowPolicy

B, H, D, OBS = 3, 4, 2, 5
SIZES = {
    "mlp": dict(hidden_dim=16, hidden_depth=2),
    "unet": dict(base_channels=8, num_levels=1),
    "transformer": dict(embed_dim=16, depth=2, num_heads=2),
}


class Scale:
    def __init__(self, shift, scale):
        self.shift, self.scale = shift, scale

    def normalize(self, x):
        return (x - self.shift) / self.scale

    def unnormalize(self, x):
        return x * self.scale + self.shift


NORMALIZER = {"obs.state": Scale(1.0, 2.0), "action": Scale(-1.0, 3.0)}


class Brightness(nn.Module):
    """A small image network."""
    output_dim, name = 3, "brightness"

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3, 3)

    def forward(self, images):
        return self.layer(pixels(images).mean(dim=(2, 3)))


def encoder():
    return ObsEncoder({"state": OBS})


def obs(n=B):
    return {"state": torch.randn(n, OBS)}


def build(cls, backbone="mlp", obs_encoder=None, **options):
    torch.manual_seed(0)
    if cls in (BilinearFlowPolicy, BilinearTransduction):
        options.setdefault("rank", 6)
    policy = cls(D, obs_encoder or encoder(), H, backbone=backbone, **{**SIZES[backbone], **options})
    policy.normalizer = NORMALIZER
    return policy


def by_definition(policy, action, network):
    """Flow-matching errors (B, H, D) for the next random numbers of the generator."""
    clean = NORMALIZER["action"].normalize(action)
    noise, t = torch.randn_like(clean), torch.rand(len(clean))
    x = (1 - t.view(-1, 1, 1)) * clean + t.view(-1, 1, 1) * noise
    return (network(x, t) - (clean if policy.predict == "clean" else noise - clean)) ** 2


@pytest.mark.parametrize("backbone", SIZES)
@pytest.mark.parametrize("cls", [BilinearFlowPolicy, ConcatFlowPolicy])
@pytest.mark.parametrize("predict", ["velocity", "clean"])
def test_anchored_flow(cls, backbone, predict):
    policy, K, q, action = build(cls, backbone, predict=predict), 2, obs(), torch.randn(B, H, D)
    anchor = {"obs": obs(B * K), "weight": torch.rand(B * K, 1)}
    torch.manual_seed(1)
    loss = policy.loss({"obs": q, "action": action, "anchor": anchor})
    loss.backward()
    assert all(p.grad.isfinite().all() for p in policy.parameters())
    torch.manual_seed(1)
    a, r = (anchor["obs"]["state"] - 1) / 2, (q["state"].repeat_interleave(K, 0) - anchor["obs"]["state"]) / 2
    error = by_definition(policy, action.repeat_interleave(K, 0), lambda x, t: policy.net(x, t, a, r))
    assert loss.item() == pytest.approx((error.mean(dim=(1, 2)) * anchor["weight"][:, 0]).mean().item(), rel=1e-4)
    assert policy.sample(q, anchor["obs"]).shape == (B * K, H, D)
    assert policy.predict_action({"state": q["state"][0].numpy()}, anchor).shape == (H, D)


@pytest.mark.parametrize("backbone", SIZES)
def test_flow(backbone):
    policy, q, action = build(FlowPolicy, backbone), obs(), torch.randn(B, H, D)
    torch.manual_seed(1)
    loss = policy.loss({"obs": q, "action": action})
    loss.backward()
    assert all(p.grad.isfinite().all() for p in policy.parameters())
    torch.manual_seed(1)
    error = by_definition(policy, action, lambda x, t: policy.net(x, t, (q["state"] - 1) / 2))
    assert loss.item() == pytest.approx(error.mean().item(), rel=1e-4)
    assert policy.sample(q).shape == (B, H, D)
    assert policy.predict_action({"state": q["state"][0].numpy()}).shape == (H, D)


def test_encodings_of_the_anchor_policy_are_used():
    policy, q, a, action = build(BilinearFlowPolicy), obs(), obs(B * 2), torch.randn(B, H, D)
    weight, losses = torch.rand(B * 2, 1), []
    encoded = {"query_encoded": q["state"].repeat_interleave(2, 0), "encoded": a["state"]}
    for anchor in ({"obs": a}, encoded):
        torch.manual_seed(1)
        losses.append(policy.loss({"obs": q, "action": action, "anchor": {**anchor, "weight": weight}}).item())
    assert losses[0] == losses[1]


@pytest.mark.parametrize("backbone", ["mlp", "unet"])
def test_bilinear_transduction(backbone):
    policy, q, a, action = build(BilinearTransduction, backbone), obs(), obs(B * 2), torch.randn(B, H, D)
    assert policy(q, a).shape == (B * 2, H, D)
    weight, target = torch.rand(B * 2, 1), NORMALIZER["action"].normalize(action).repeat_interleave(2, 0)
    error = (policy(q, a) - target).square().mean(dim=(1, 2)) * weight[:, 0]
    loss = policy.loss({"obs": q, "action": action, "anchor": {"obs": a, "weight": weight}})
    assert loss.item() == pytest.approx(error.mean().item(), rel=1e-5)
    got = policy.predict_action({"state": q["state"][0].numpy()}, {"obs": {"state": a["state"][:2]}})
    assert torch.allclose(got, policy(q, a)[:2].mean(dim=0) * 3 - 1, atol=1e-5)  # in the units of the actions


def test_bilinear_transduction_has_no_transformer():
    with pytest.raises(ValueError, match="flow=True"):
        build(BilinearTransduction, "transformer")


@pytest.mark.parametrize("backbone", ["mlp", "unet"])
def test_darp(backbone):
    sizes = SIZES["mlp"] if backbone == "mlp" else dict(channels=(8, 16))
    policy, k = DARPPolicy(D, encoder(), H, backbone=backbone, **sizes), 3
    policy.normalizer = NORMALIZER
    near = {"obs": obs(B * k), "action": torch.randn(B * k, H, D)}
    batch = {"obs": obs(), "action": torch.randn(B, H, D), "anchor": near}
    cond = policy.condition(batch["obs"], near)
    q, a = batch["obs"]["state"].repeat_interleave(k, 0), near["obs"]["state"]
    expected = torch.cat([(a - 1) / 2, (near["action"].flatten(1) + 1) / 3, (q - a) / 2], dim=1)
    assert torch.allclose(cond, expected, atol=1e-6)
    torch.manual_seed(1)
    loss = policy.loss(batch)
    loss.backward()
    torch.manual_seed(1)
    error = by_definition(policy, batch["action"].repeat_interleave(k, 0), lambda x, t: policy.network(x, t, cond))
    assert loss.item() == pytest.approx(error.mean().item(), rel=1e-4)
    one = {"obs": obs(k), "action": torch.randn(k, H, D)}
    assert policy.predict_action({"state": torch.randn(OBS).numpy()}, one).shape == (H, D)


@pytest.mark.parametrize("cls", [FlowPolicy, BilinearFlowPolicy])
def test_actions_are_averaged_over_the_anchors_and_have_the_units_of_the_demos(cls):
    policy, plans = build(cls), torch.randn(2 if cls is BilinearFlowPolicy else 1, H, D)
    policy.integrate = lambda network, batch_size: plans[:batch_size]
    got = policy.predict_action({"state": np.zeros(OBS)}, {"obs": obs(2)})
    assert torch.allclose(got, plans.mean(dim=0) * 3 - 1, atol=1e-6)


def test_policies_get_only_the_parts_that_they_read():
    front = ObsEncoder({"state": OBS}, ["front"], Brightness)
    policy, image = build(FlowPolicy, obs_encoder=front), np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    assert policy.obs_parts == ["front", "state"]
    got = policy.prepare({"state": np.arange(OBS), "front": image[::-1], "secret": np.zeros(3)})
    assert set(got) == {"state", "front"} and got["state"].tolist() == [[0, 1, 2, 3, 4]]
    assert got["state"].dtype == torch.float32 and got["front"].dtype == torch.uint8
    assert np.array_equal(got["front"][0].numpy(), image[::-1])
    pytest.importorskip("cv2")
    policy.image_size = 2
    assert policy.prepare({"state": np.arange(OBS), "front": image})["front"].shape == (1, 2, 2, 3)


def cta_demos(**options):
    """Two demonstrations whose states count the steps, with one more observation than actions."""
    return Demonstrations.from_list([
        {"obs": {"state": np.arange(n + 1)[:, None] + np.full((n + 1, OBS), 100.0 * i)},
         "action": np.arange(n)[:, None] * np.ones(D) + 100.0 * i} for i, n in enumerate([8, 12])], **options)


@pytest.mark.parametrize("horizon", [1, H])
def test_cta(horizon):
    torch.manual_seed(0)
    np.random.seed(0)
    batch = HindsightSampler(cta_demos(action_horizon=horizon), subgoal_steps=3).sample(16)
    policy = CTAPolicy(D, encoder(), horizon, dual_dim=8, code_dim=4, latent_dim=2)
    policy.normalizer = {"obs.state": Scale(50.0, 50.0), "action": Scale(0.0, 1.0)}
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    policy.loss(batch).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in policy.parameters())
    assert all(p.grad is None for name, p in policy.named_parameters() if "target" in name)
    torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=1e-3).step()
    policy.after_step()
    after = policy.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in after if "target" in k)
    policy.set_goal({"state": np.random.rand(OBS)})
    assert policy.predict_action({"state": np.random.rand(OBS)}).shape == (horizon, D)


def test_cta_prefers_actions_with_a_high_advantage():
    """Weights exp(3 * advantage), at most 100. A perfect guess of 2 numbers has log-likelihood -log(2 pi)."""
    mean = torch.zeros(2, 2)
    loss = CTAPolicy.weighted_regression(torch.tensor([1.0, 5.0]), 3.0, mean, mean)
    assert loss.item() == pytest.approx((np.exp(3) + 100) / 2 * np.log(2 * np.pi), rel=1e-5)


def test_cta_encodes_both_ends_of_the_analogy_as_goals():
    class GoalEncoder(ObsEncoder):
        def forward(self, obs):
            return -obs["state"]

    goal_encoder = GoalEncoder({"state": OBS})
    policy, ends = CTAPolicy(D, encoder(), goal_encoder=goal_encoder, dual_dim=8, code_dim=4, latent_dim=2), []
    policy.normalizer = {"obs.state": Scale(0.0, 1.0), "action": Scale(50.0, 1.0)}
    policy.code = lambda start, goal: ends.extend([start, goal]) or torch.zeros(1, 4)
    now, goal = torch.randn(OBS), torch.randn(OBS)
    policy.set_goal({"state": goal.numpy()})
    action = policy.predict_action({"state": now.numpy()})
    assert torch.equal(ends[0][0], -now) and torch.equal(ends[1][0], -goal)
    assert (action == 1).all()  # the largest action allowed


def test_cta_goals_come_from_the_same_demonstration():
    np.random.seed(0)
    batch = HindsightSampler(cta_demos(action_horizon=H), subgoal_steps=3).sample(2000)
    now, low, high, target, after, chunk_after, goal = (batch[k]["state"][:, 0].numpy() for k in (
        "obs", "low_goal", "high_goal", "high_target", "next_obs", "chunk_next_obs", "value_goal"))
    last = np.where(now < 100, 8, 112)
    assert set(now) == {*range(8), *range(100, 112)}  # the observation after the last action is never a query
    assert (low == np.minimum(now + 3, last)).all()
    assert (after == now + 1).all() and (chunk_after == np.minimum(now + H, last)).all()
    assert (high <= last).all() and (high > now).all() and (target == np.minimum(now + 3, high)).all()
    assert (high == last).any() and (low == last).any()  # but it can be a goal
    assert np.array_equal(batch["action"][:, :, 0], np.minimum(now[:, None] + np.arange(H), last[:, None] - 1))
    elsewhere = (goal < now) | (goal > last)
    assert 0.1 < elsewhere.mean() < 0.3 and (goal[~elsewhere] == last[~elsewhere]).any()
    assert set(goal[elsewhere]) == set(now)  # a random goal can be any step that has an action
    assert (goal == now).mean() == pytest.approx(0.2 + 0.3 / 20, abs=0.04)
    assert (batch["reward"].numpy() == np.where(goal == now, 0, -1)).all()
    assert (batch["mask"].numpy() == (goal != now)).all()
    chunk = np.minimum(now[:, None] + np.arange(H), last[:, None])  # -1 per step, discounted, until the goal
    before = np.cumprod(chunk != goal[:, None], axis=1)
    assert np.allclose(batch["chunk_reward"], -(before * 0.99 ** np.arange(H)).sum(axis=1), atol=1e-5)
    assert (batch["chunk_mask"].numpy() == before[:, -1]).all()


def test_cta_goals_when_a_demonstration_ends_with_its_last_action():
    np.random.seed(0)
    dataset = Demonstrations.from_list([{"obs": {"x": np.arange(5)[:, None]}, "action": np.zeros((5, 1))}] * 2)
    batch = {k: v["x"][:, 0] for k, v in HindsightSampler(dataset).sample(200).items() if isinstance(v, dict)}
    assert (batch["low_goal"] == 4).all() and (batch["next_obs"] == (batch["obs"] + 1).clamp(max=4)).all()


def test_cta_samples_only_from_the_given_part_of_the_data():
    batch = HindsightSampler(cta_demos().split(0.5)[1]).sample(200)
    assert min(v["state"].min() for v in batch.values() if isinstance(v, dict)) >= 100 and batch["action"].min() >= 100


def test_cta_refuses_probabilities_that_do_not_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        HindsightSampler(cta_demos(), value_p_curgoal=0.5)


def test_each_part_of_an_observation_has_its_own_statistics():
    x, parts = torch.randn(B, OBS), {"obs.z": Scale(1.0, 2.0), "obs.a": Scale(3.0, 4.0)}
    expected = torch.cat([(x[:, :2] - 1) / 2, (x[:, 2:] - 3) / 4], dim=1)
    for policy in (build(BilinearFlowPolicy, obs_encoder=ObsEncoder({"z": 2, "a": OBS - 2})),
                   CTAPolicy(D, ObsEncoder({"z": 2, "a": OBS - 2}), dual_dim=8, code_dim=4, latent_dim=2)):
        policy.normalizer = parts
        assert torch.allclose(policy.normalize_obs(x), expected)
        assert torch.allclose(policy.encode({"a": x[:, 2:], "z": x[:, :2]}), expected)


def test_the_network_is_bilinear_in_anchor_and_residual_features():
    net = build(BilinearFlowPolicy, "mlp").net
    f, g, h = (torch.randn(B, H * D * 6) for _ in range(3))
    assert torch.allclose(net.head(f, g + 2 * h), net.head(f, g) + 2 * net.head(f, h), atol=1e-5)
    assert torch.allclose(net.head(f + 2 * h, g), net.head(f, g) + 2 * net.head(h, g), atol=1e-5)


def test_residual_is_query_minus_anchor_after_normalising():
    policy, q, a = build(BilinearFlowPolicy, "mlp"), obs(), obs()
    anchor, residual = policy.encode_pair(q, a)
    assert torch.allclose(anchor, (a["state"] - 1) / 2)
    assert torch.allclose(residual, (q["state"] - a["state"]) / 2, atol=1e-6)


def test_flow_matching_round_trip():
    clean, noise, t = torch.randn(B, H, D), torch.randn(B, H, D), torch.tensor([0.001, 0.5, 1.0])
    for predict in ("velocity", "clean"):
        policy = build(FlowPolicy, "mlp", predict=predict)
        velocity = policy.to_velocity(policy.target(clean, noise), policy.interpolate(clean, noise, t), t)
        assert torch.allclose(velocity, noise - clean, atol=1e-3)


@pytest.mark.parametrize("predict", ["velocity", "clean"])
def test_sampling_ends_at_the_action_the_network_points_to(predict):
    policy, action = build(FlowPolicy, "mlp", predict=predict), torch.randn(B, H, D)
    known = {"clean": lambda x, t: action, "velocity": lambda x, t: (x - action) / t.view(-1, 1, 1)}[predict]
    assert torch.allclose(policy.integrate(known, B), action, atol=1e-4)


def test_loading_refuses_weights_that_do_not_fit():
    policy = build(FlowPolicy, "mlp")
    weights = policy.weights()
    policy.load_weights(weights)
    with pytest.raises(RuntimeError, match="1 mismatches"):
        policy.load_weights({**weights, "stranger": torch.zeros(1)})
    weights.pop("net.trunk.0.weight")
    with pytest.raises(RuntimeError, match="net.trunk.0.weight"):
        policy.load_weights(weights)


def test_only_the_weights_of_a_frozen_image_network_may_be_missing():
    for frozen in (True, False):
        policy = build(BilinearFlowPolicy, obs_encoder=ObsEncoder({"state": OBS}, ["front"], Brightness, frozen))
        everything, name = policy.state_dict(), "obs_encoder.image_models.front.layer.weight"
        assert name in everything and (name in policy.weights()) == (not frozen)
        left_out = {name, name.replace("weight", "bias")} if frozen else set()
        assert everything.keys() - policy.weights().keys() == left_out
        without = {k: v for k, v in everything.items() if k != name}
        if frozen:
            policy.load_weights(without)
        else:
            with pytest.raises(RuntimeError, match=name):
                policy.load_weights(without)


def test_options_for_the_bilinear_head_are_refused_without_one():
    for option in ("rank", "hidden_dim", "learned_query"):
        with pytest.raises(TypeError, match=option):
            FlowPolicy(D, encoder(), H, backbone="unet", **SIZES["unet"], **{option: 1})


def test_horizons_of_the_unet():
    with pytest.raises(ValueError, match="multiple of 4"):
        FlowPolicy(2, ObsEncoder({"x": 1}), action_horizon=6, backbone="unet")
