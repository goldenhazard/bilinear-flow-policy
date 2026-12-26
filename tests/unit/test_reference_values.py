"""Outputs, losses and gradients of every policy, and the choices of every anchor policy, for fixed weights and inputs.

The numbers were recorded when the code gave the same results as the code behind the paper, to the last bit. (Training
with phase noise is the exception: it has the same distribution, but other random numbers after the first step.) If one
of them changes, the algorithm changed. After a change on purpose, print the new ones with
    PYTHONPATH=.:src .venvs/mujoco_based_sim/bin/python tests/unit/test_reference_values.py
"""
import numpy as np
import pytest
import test_anchors as anchor_tests
import torch
import torch.nn as nn

from bfp.anchors import PhaseNoise, SyncAnchorPolicy, UniformAnchorPolicy
from bfp.baselines.cta import CTAPolicy
from bfp.baselines.darp import DARPPolicy, NearestFrames
from bfp.data import Demonstrations
from bfp.encoders import ObsEncoder
from bfp.policies import BilinearFlowPolicy, BilinearTransduction, ConcatFlowPolicy, FlowPolicy

B, H, D, OBS, K = 3, 4, 2, 5, 2
SIZES = {
    "mlp": dict(hidden_dim=16, hidden_depth=2),
    "unet": dict(base_channels=8, num_levels=1),
    "transformer": dict(embed_dim=16, depth=2, num_heads=2),
}


def made_up(*shape, shift=0.0):
    """Irregular numbers between -1 and 1 that do not depend on a random generator."""
    x = 43758.5453 * torch.sin(torch.arange(torch.Size(shape).numel(), dtype=torch.float64) * 12.9898 + shift * 78.233)
    return (2 * (x - x.floor()) - 1).float().reshape(shape)


def fill(module):
    with torch.no_grad():
        for i, p in enumerate(module.parameters()):
            p.copy_(made_up(*p.shape, shift=i) / max(p[0].numel(), 1) ** 0.5)
    return module


def encoder():
    return ObsEncoder({"state": OBS})


class Scale:
    def __init__(self, shift=1.0, scale=2.0):
        self.shift, self.scale = shift, scale

    def normalize(self, x):
        return (x - self.shift) / self.scale

    def unnormalize(self, x):
        return x * self.scale + self.shift


def summary(x):
    """One number that depends on every entry and its place."""
    return (x.flatten() * made_up(x.numel(), shift=0.5)).sum().item()


def policies():
    for backbone, size in SIZES.items():
        for cls in (FlowPolicy, BilinearFlowPolicy, ConcatFlowPolicy, BilinearTransduction, DARPPolicy):
            if backbone == "transformer" and cls in (BilinearTransduction, DARPPolicy):
                continue
            options = dict(size)
            if cls is DARPPolicy and backbone == "unet":
                options = dict(channels=(8, 16))
            if cls in (BilinearFlowPolicy, BilinearTransduction):
                options["rank"] = 6
            policy = fill(cls(D, encoder(), H, backbone=backbone, **options))
            policy.normalizer = {"obs.state": Scale(), "action": Scale()}
            yield f"{cls.__name__} {backbone}", policy
    policy = fill(BilinearFlowPolicy(D, encoder(), H, rank=6, fourier_freqs=4, **SIZES["mlp"]))
    policy.normalizer = {"obs.state": Scale(), "action": Scale()}
    yield "BilinearFlowPolicy mlp, Fourier features", policy


def policy_values(policy):
    query, anchor = {"state": made_up(B, OBS)}, {"state": made_up(B, OBS, shift=2)}
    one, x, t = {"state": made_up(OBS).numpy()}, made_up(B, H, D, shift=3), torch.tensor([0.1, 0.5, 0.9])
    if isinstance(policy, FlowPolicy):
        query = {"state": Scale().unnormalize(query["state"])}
        return [policy.net(x, t, policy.encode(query)), policy.sample(query)]
    if isinstance(policy, BilinearTransduction):
        batch = {"obs": query, "action": x, "anchor": {"obs": anchor, "weight": t[:, None]}}
        return [policy(query, anchor), policy.loss(batch), policy.predict_action(one, batch["anchor"])]
    if isinstance(policy, DARPPolicy):
        near = {"obs": {"state": made_up(B * K, OBS, shift=4)}, "action": made_up(B * K, H, D, shift=5)}
        return [policy.loss({"obs": query, "action": x, "anchor": near}), policy.predict_action(one, near)]
    return [policy.net(x, t, *policy.encode_pair(query, anchor)), policy.sample(query, anchor),
            policy.predict_action(one, {"obs": anchor})]


class GoalEncoder(ObsEncoder):
    def forward(self, obs):
        return obs["state"].flip(-1) ** 2


def cta_values(horizon, goal_encoder=None):
    policy = fill(CTAPolicy(D, encoder(), horizon, goal_encoder, dual_dim=8, code_dim=4, latent_dim=2))
    policy.normalizer = {"obs.state": Scale(), "action": Scale(0.0, 0.5)}
    names = ("obs", "next_obs", "chunk_next_obs", "value_goal", "low_goal", "high_goal", "high_target")
    batch = {name: {"state": made_up(B, OBS, shift=i)} for i, name in enumerate(names)}
    batch.update(action=made_up(B, horizon, D),
                 reward=torch.tensor([-1.0, 0.0, -1.0]), mask=torch.tensor([1.0, 0.0, 1.0]),
                 chunk_reward=torch.tensor([-3.0, 0.0, -2.0]), chunk_mask=torch.tensor([1.0, 0.0, 0.0]))
    if horizon == 1:
        batch.update(chunk_reward=batch["reward"], chunk_mask=batch["mask"])
    loss = policy.loss(batch)
    loss.backward()
    grads = [torch.cat([p.grad.flatten() for p in part.parameters()]) for part in (
        policy.dual_value, policy.dual_critic, policy.goal_code, policy.value, policy.low_actor, policy.high_actor)]
    with torch.no_grad():
        for p in [*policy.value.parameters(), *policy.dual_critic.parameters()]:
            p.add_(1.0)
    policy.after_step()
    targets = [torch.cat([p.flatten() for p in part.parameters()]) for part in (
        policy.value_target, policy.dual_critic_target)]
    policy.set_goal({"state": made_up(OBS, shift=1).numpy()})
    return [loss, *grads, *targets, policy.predict_action({"state": made_up(OBS).numpy()})]


def equidp_values(symmetry, backbone):
    from bfp.baselines.equidp import EquiDPPolicy
    horizon, size = (1, dict(hidden_dim=16, num_layers=1)) if backbone == "mlp" else (16, dict(channels=(8, 16)))
    odd = [0] if symmetry == "mirror" else []
    policy = fill(EquiDPPolicy(4, horizon, symmetry, ["goal@0,1"], ["goal@2"], obs_center=(0.0, 0.5),
                               action_vectors=[(3, 1)], action_odd=odd, action_center={3: 0.2}, image_key="table",
                               wrist_key="wrist", backbone=backbone, width=8, **size))
    goals = np.repeat(made_up(10, 3).numpy(), horizon, axis=0)
    policy.fit_normalizer(Demonstrations([len(goals)], made_up(len(goals), 4, shift=1).numpy(), {"goal": goals}))
    obs = {"goal": made_up(B, 3, shift=2), "table": (made_up(B, 84, 84, 3) + 1) / 2,
           "wrist": (made_up(B, 3, 84, 84) + 1).permute(0, 2, 3, 1) / 2}
    loss = policy.loss({"obs": obs, "action": made_up(B, horizon, 4, shift=3)})
    loss.backward()
    grad = torch.cat([p.grad.flatten() for p in policy.parameters()])
    policy.eval()
    one = {k: v[0].numpy() for k, v in obs.items()}
    return [loss, grad, policy.obs_scale, policy.action_scale, policy.predict_action(one), policy.predict_action(one)]


ANCHORS = {
    "uniform": UniformAnchorPolicy,
    "sync": SyncAnchorPolicy,
    "nearest frames": lambda dataset, policy: NearestFrames(dataset, policy, num_near=9, lookback=4),
    "learned": dict(),
    "learned, one demonstration per query": dict(demos_per_query=1, frames_per_demo=16, window=1.0),
    "learned, no phases": dict(phases=False),
    "learned, noisy phases": dict(phase_noise=PhaseNoise(0.25, 0.3)),
    "learned, nearest goal first": dict(nearest_goal_first=True),
}


def anchor_values(name):
    """Which anchors are drawn and chosen. For the learned ones also their weights and the training of the scorer."""
    make, values = ANCHORS[name], []
    if isinstance(make, dict):
        anchors = anchor_tests.learned(scorer_seed=1, **make)
        with torch.no_grad():
            anchors.scorer.trunk.apply(lambda m: m.weight.mul_(4) if isinstance(m, nn.Linear) else None)
        anchors.scorer_seed, losses = "test", []  # the random draws of the recorded numbers
        for step in range(5):
            anchors.update(anchors.policy, step)
            losses.append(anchors.last_loss)
        values += [torch.tensor(losses)]
        values += [torch.cat([p.flatten() for p in anchors.scorer.parameters()])]
        anchors.trust = 0.4
    else:
        anchors = make(anchor_tests.demos(), anchor_tests.make_policy())
    np.random.seed(0)
    torch.manual_seed(0)
    drawn = anchors.sample(20)["anchor"]
    values += [torch.as_tensor(drawn[k]).float() for k in ("demo", "step", "weight")]
    chosen = []
    for demo in (0, 5, 9):
        for t in range(15):
            obs = anchor_tests.step_obs(anchors.dataset, demo, t)
            anchors.observe(obs)
            out = anchors.select(obs, t)
            chosen += [*out["demo"], *out["step"]]
        anchors.reset()
    return [*values, torch.tensor(chosen).float()]


def images_of_real_numbers(patch):
    """The recorded numbers are for images with values from 0 to 1 that bytes cannot hold exactly."""
    patch.setattr("bfp.baselines.equidp.policy.pixels", lambda images: images.permute(0, 3, 1, 2))


@pytest.fixture(autouse=True)
def one_thread():
    """Rounding depends on the number of threads."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def no_chance(patch):
    """Replace the random draws."""
    patch.setattr(torch, "randn", lambda *shape, **_: made_up(*shape, shift=6))
    patch.setattr(torch, "randn_like", lambda x, **_: made_up(*x.shape, shift=7))
    patch.setattr(torch, "rand", lambda *shape, **_: (made_up(*shape, shift=8) + 1) / 2)
    patch.setattr(torch, "randint", lambda low, high, size, **_: torch.full(size, 1))


REFERENCE = {
    "Anchors: uniform": [33.8644, 64.4697, 6.02524, 75.7083],
    "Anchors: sync": [33.8644, 64.627, 6.02524, 68.6217],
    "Anchors: nearest frames": [37.9856, 76.9042, 8.638, -21.8673],
    "Anchors: learned": [0.99756, 18.2141, 19.4412, -31.4337, -4.13814, 50.9747],
    "Anchors: learned, one demonstration per query": [-7.55885, 18.142, 97.8533, -16.3775, -4.12356, -0.899706],
    "Anchors: learned, no phases": [-0.47539, 18.1647, -35.9762, -62.9953, -7.02249, -85.793],
    "Anchors: learned, noisy phases": [2.42603, 18.1566, 19.4412, -27.3089, 2.04422, 51.6956],
    "Anchors: learned, nearest goal first": [0.278391, 18.2041, 29.4392, -18.2727, -7.90552, 47.7268],
    "FlowPolicy mlp": [-0.000210121, 4.02823],
    "BilinearFlowPolicy mlp": [-0.371866, 4.56109, 6.28309],
    "ConcatFlowPolicy mlp": [-0.184151, 4.11797, 4.51508],
    "BilinearTransduction mlp": [4.3859, 0.330948, 6.30671],
    "DARPPolicy mlp": [0.194951, 3.94435],
    "FlowPolicy unet": [1.87118, 2.16172],
    "BilinearFlowPolicy unet": [-0.694042, 4.73767, 4.45116],
    "ConcatFlowPolicy unet": [1.62212, 2.30084, 1.83526],
    "BilinearTransduction unet": [1.12985, 0.114567, 3.56207],
    "DARPPolicy unet": [0.315552, 3.11914],
    "FlowPolicy transformer": [-1.85907, 5.82768],
    "BilinearFlowPolicy transformer": [-1.51879, 5.12233, 4.51943],
    "ConcatFlowPolicy transformer": [-1.86204, 5.82705, 5.22654],
    "BilinearFlowPolicy mlp, Fourier features": [-0.528112, 4.59831, 5.74797],
    "CTA 1": [4.1457, 0.677128, -15.805, 0.222331, -2.97247, -7.31417, 0.0549557, -67.3477, 18.0687, 0.457002],
    "CTA 4": [9.73059, 0.663439, -40.3778, 0.222331, -2.97247, -12.2251, 0.0549557, -67.3477, -36.2391, 0.583762],
    "CTA goal encoder": [9.74546, 0.901458, -39.4768, 0.220904, -2.96766, -12.2206, 0.0754313, -67.3477, -36.2391,
                         0.583763],
    "EquiDP mirror mlp": [0.0142507, 3.35494, 0.522294, 0.489392, 8.30022, 8.30022],
    "EquiDP c4 mlp": [560.931, 20276.7, 0.522294, 0.489392, -1563.72, -1563.72],
    "EquiDP mirror unet": [0.000133604, 0.000643884, 0.522294, 0.619717, 2.17442, 2.17442],
}


def check(name, values, tolerance=1e-4, smallest=1e-6):
    assert [summary(v.detach()) for v in values] == pytest.approx(REFERENCE[name], rel=tolerance, abs=smallest)


@pytest.mark.parametrize("name, policy", policies(), ids=lambda x: x if isinstance(x, str) else "")
def test_policy(name, policy, monkeypatch):
    no_chance(monkeypatch)
    check(name, policy_values(policy))


@pytest.mark.parametrize("horizon", [1, H])
def test_cta(horizon, monkeypatch):
    no_chance(monkeypatch)
    check(f"CTA {horizon}", cta_values(horizon))


def test_cta_with_its_own_encoder_for_goals(monkeypatch):
    no_chance(monkeypatch)
    check("CTA goal encoder", cta_values(H, GoalEncoder({"state": OBS})))


@pytest.mark.parametrize("symmetry, backbone", [("mirror", "mlp"), ("c4", "mlp"), ("mirror", "unet")])
def test_equidp(symmetry, backbone, monkeypatch):
    pytest.importorskip("escnn")
    no_chance(monkeypatch)
    images_of_real_numbers(monkeypatch)
    check(f"EquiDP {symmetry} {backbone}", equidp_values(symmetry, backbone), smallest=1e-9)


@pytest.mark.parametrize("name", ANCHORS)
def test_anchor_policy(name):
    check(f"Anchors: {name}", anchor_values(name), tolerance=1e-3)


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patch:
        built = list(policies())
        found = {f"Anchors: {name}": anchor_values(name) for name in ANCHORS}
        no_chance(patch)
        images_of_real_numbers(patch)
        found.update({name: policy_values(policy) for name, policy in built})
        found.update({f"CTA {h}": cta_values(h) for h in (1, H)})
        found["CTA goal encoder"] = cta_values(H, GoalEncoder({"state": OBS}))
        found.update({f"EquiDP {s} {b}": equidp_values(s, b) for s, b in (
            ("mirror", "mlp"), ("c4", "mlp"), ("mirror", "unet"))})
        for name, values in found.items():
            print(f'    "{name}": [' + ", ".join(f"{summary(v.detach()):.6g}" for v in values) + "],")
