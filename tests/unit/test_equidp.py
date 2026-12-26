"""EquiDP: the symmetry itself, statistics, training, and evaluation mode."""
import copy

import numpy as np
import pytest
import torch

pytest.importorskip("escnn")
from bfp.baselines.equidp import EquiDPPolicy  # noqa: E402
from bfp.data import Demonstrations  # noqa: E402
from bfp.training import train  # noqa: E402

B, H, D = 2, 16, 5
SIZES = {"mlp": dict(hidden_dim=16, num_layers=1), "unet": dict(channels=(8, 16))}


def build(symmetry, backbone, **options):
    torch.manual_seed(0)
    odd = symmetry == "mirror"
    policy = EquiDPPolicy(
        D, H, symmetry, obs_vectors=["goal@0,1"], obs_scalars=["goal@2"] + ([] if odd else ["yaw@0"]),
        obs_odd=["yaw@0"] if odd else [], obs_center=(0.0, 0.5), action_vectors=[(3, 1)], action_odd=[0] if odd else [],
        action_center={3: 0.2}, backbone=backbone, width=8, **SIZES[backbone], **options)
    policy.fit_normalizer(demos())
    return policy


def demos():
    r = np.random.RandomState(0)
    obs = {"goal": r.randn(40, 3).astype(np.float32), "yaw": r.randn(40, 1).astype(np.float32),
           "table": r.randint(0, 255, (40, 84, 84, 3), dtype=np.uint8),
           "wrist": r.randint(0, 255, (40, 84, 84, 3), dtype=np.uint8)}
    return Demonstrations([20, 20], r.randn(40, D).astype(np.float32), obs, action_horizon=H)


def batch():
    dataset, demo, step = demos(), np.zeros(B, dtype=int), np.arange(B)
    return dataset.fetch_obs(demo, step), dataset.fetch_action(demo, step)


def one_step():
    return {name: x[3] for name, x in demos().obs.items()}


def move(symmetry, x, pair, center=(0.0, 0.0), odd=()):
    """Mirror or rotate the scene: the numbers in `x` after the move."""
    x = x.clone()
    a, b = x[..., pair[0]] - center[0], x[..., pair[1]] - center[1]
    a, b = (-a, b) if symmetry == "mirror" else (-b, a)
    x[..., pair[0]], x[..., pair[1]] = a + center[0], b + center[1]
    if symmetry == "mirror":
        x[..., list(odd)] *= -1
    return x


@pytest.mark.parametrize("backbone", SIZES)
@pytest.mark.parametrize("symmetry", ["mirror", "c4"])
def test_moving_the_scene_moves_the_action(symmetry, backbone):
    policy = build(symmetry, backbone, image_key="table").eval()
    obs, action = batch()
    moved = dict(obs, goal=move(symmetry, obs["goal"], (0, 1), (0.0, 0.5)))
    if symmetry == "mirror":
        moved["yaw"], moved["table"] = -obs["yaw"], obs["table"].flip(2)
    else:
        moved["table"] = torch.rot90(obs["table"], 1, dims=(1, 2))
    t = torch.rand(B)
    with torch.no_grad():
        velocity = policy(action, t, policy.encode(obs))
        velocity_moved = policy(move(symmetry, action, (3, 1), odd=[0]), t, policy.encode(moved))
    assert velocity.abs().max() > 1e-3
    assert not torch.allclose(velocity, velocity_moved, atol=1e-4)
    assert torch.allclose(move(symmetry, velocity, (3, 1), odd=[0]), velocity_moved, atol=1e-4)


def test_the_wrist_image_is_used():
    policy, (obs, _) = build("mirror", "mlp", wrist_key="wrist").eval(), batch()
    with torch.no_grad():
        assert not torch.equal(policy.encode(obs), policy.encode(dict(obs, wrist=255 - obs["wrist"])))


def test_evaluation_follows_the_weights():
    """escnn alone keeps the filters of the first weights when eval() is called twice."""
    policy, (obs, action) = build("mirror", "mlp", image_key="table"), batch()
    average = copy.deepcopy(policy).eval()
    before = average.encode(obs).detach()
    policy.loss({"obs": obs, "action": action}).backward()
    assert all(p.grad.isfinite().all() for p in policy.parameters())
    with torch.no_grad():
        for old, new in zip(average.parameters(), policy.parameters()):
            old.copy_(new.add_(0.1 * torch.randn_like(new)))
    after = average.eval().encode(obs)
    assert not torch.allclose(before, after, atol=1e-4)
    assert torch.allclose(after, policy.encode(obs), atol=1e-5)
    fresh = build("mirror", "mlp", image_key="table").eval()
    fresh.load_state_dict(average.state_dict())
    assert torch.equal(fresh.encode(obs), after)
    assert average.state_dict().keys() == policy.state_dict().keys()


def test_the_plan_stays_close_to_the_last_one():
    policy = build("mirror", "mlp", reselect_every=3).eval()
    candidates = (torch.arange(5.0) * 10).view(5, 1, 1) * torch.ones(5, H, D)
    policy.forward = lambda x, t, cond: (candidates - policy.action_center) / policy.action_scale - x
    first = policy.predict_action(one_step())
    assert first.shape == (H, D)
    candidates = (torch.arange(5.0) * 10 + 4).view(5, 1, 1) * torch.ones(5, H, D)
    for n in (2, 3):  # 4 away from the last plan, not 6, and then 0 away
        assert torch.allclose(policy.predict_action(one_step()), first + 4, atol=1e-3) and policy.num_plans == n
    drawn = {round(policy.predict_action(one_step())[0, 0].item()) for _ in range(90)}
    assert len(drawn) > 1  # every third plan is a random candidate
    policy.reset()
    assert policy.num_plans == 0


def test_statistics():
    """Pairs share one scale around the fixed point of the symmetry. Only what stays the same is centred at its mean."""
    dataset, policy = demos(), build("mirror", "mlp")
    goal, yaw = dataset.obs["goal"], dataset.obs["yaw"]
    assert policy.obs_center.tolist() == pytest.approx([0, 0.5, 0, goal[:, 2].mean()], abs=1e-5)
    pair = np.sqrt(np.var(goal[:, :2] - [0, 0.5]))
    assert policy.obs_scale.tolist() == pytest.approx([pair, pair, abs(yaw).std(), goal[:, 2].std()], rel=1e-4)
    actions = dataset.next_actions(*dataset.all_steps()).reshape(-1, D)
    expected = [0, 0, actions[:, 2].mean(), 0.2, actions[:, 4].mean()]
    assert policy.action_center.tolist() == pytest.approx(expected, abs=1e-5)
    pair = np.concatenate([actions[:, 3] - 0.2, actions[:, 1]]).std()
    expected = [actions[:, 0].std(), pair, actions[:, 2].std(), pair, actions[:, 4].std()]
    assert policy.action_scale.tolist() == pytest.approx(expected, rel=1e-4)


def test_statistics_leave_out_the_observation_after_the_last_action():
    policy, dataset = build("mirror", "mlp"), demos()
    longer = Demonstrations.from_list([
        {"obs": {name: np.concatenate([x[rows], x[:1] * 0 + 99]) for name, x in dataset.obs.items()},
         "action": dataset.actions[rows]} for rows in (slice(0, 20), slice(20, 40))], action_horizon=H)
    expected = policy.obs_center.clone(), policy.obs_scale.clone()
    policy.fit_normalizer(longer)
    assert torch.allclose(policy.obs_center, expected[0]) and torch.allclose(policy.obs_scale, expected[1])


def test_which_parts_are_read():
    assert build("mirror", "mlp").obs_parts == ["goal", "yaw"]
    policy = build("mirror", "mlp", image_key="table", wrist_key="wrist")
    assert policy.obs_parts == ["goal", "yaw", "table", "wrist"]
    assert policy.eval().predict_action(one_step()).shape == (H, D)


def test_training_ends_with_the_averaged_weights_and_their_filters():
    dataset, (obs, _) = demos(), batch()
    policy, saved = build("mirror", "mlp", image_key="table").eval(), []  # training works from either mode
    dataset.parts = policy.obs_parts
    train(policy, dataset, num_steps=3, batch_size=4, lr=1e-2,
          save=lambda step, weights: saved.append({name: x.clone() for name, x in weights.items()}))
    policy.eval()
    fresh = build("mirror", "mlp", image_key="table")
    before = fresh.eval().encode(obs)
    fresh.load_weights(saved[-1])
    assert torch.equal(fresh.encode(obs), policy.encode(obs))
    assert not torch.allclose(before, policy.encode(obs), atol=1e-4)
    assert policy.weights().keys() == saved[-1].keys()


def test_actions_must_be_declared_once():
    with pytest.raises(ValueError, match="once"):
        EquiDPPolicy(3, 1, "mirror", ["goal@0,1"], ["goal@2"], action_vectors=[(0, 1)], action_odd=[1])
    with pytest.raises(ValueError, match="mirror"):
        EquiDPPolicy(3, 1, "c4", ["goal@0,1"], ["goal@2"], action_odd=[1])


def test_images_are_shrunk_cropped_and_scaled():
    policy = build("mirror", "mlp", image_key="table")
    row = torch.arange(84).repeat_interleave(2)  # two pixels of each value: an image of half the size counts 0, 1, ...
    image = policy.prepare_image(row.view(1, 1, 168, 1).expand(1, 168, 168, 3).to(torch.uint8))
    assert image.shape == (1, 3, 76, 76)
    assert torch.allclose(image[0, 0, 0, 5:70] * 255, row[::2][9:74].float(), atol=0.3)
    stripes = (torch.arange(168) % 4 == 0).view(1, 1, 168, 1).expand(1, 168, 168, 3).to(torch.uint8) * 255
    assert policy.prepare_image(stripes).std() < 0.2  # averaged over neighbouring pixels, not picked from them
