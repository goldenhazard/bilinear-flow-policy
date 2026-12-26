"""Flow-matching policies: Flow (no anchor), Bilinear Flow Policy (BFP), and BFP without its bilinear head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import AnchoredPolicy, Policy, weighted_mean
from .networks import Bilinear, SingleTrunk


class FlowMatching(nn.Module):
    """Flow matching with x_t = clean + t (noise - clean): t = 1 is noise, t = 0 is the action.

    predict: what the network outputs, "velocity" (noise - clean) or "clean" (the action itself).
    """

    def init_flow(self, num_inference_steps, predict):
        if predict not in ("velocity", "clean"):
            raise ValueError(f"predict must be 'velocity' or 'clean', got {predict!r}")
        self.num_inference_steps, self.predict = num_inference_steps, predict

    @staticmethod
    def interpolate(clean, noise, t):
        return clean + t.view(-1, *[1] * (clean.dim() - 1)) * (noise - clean)

    def target(self, clean, noise):
        return clean if self.predict == "clean" else noise - clean

    def to_velocity(self, output, x, t):
        if self.predict == "velocity":
            return output
        return (x - output) / t.view(-1, *[1] * (x.dim() - 1)).clamp(min=1e-5)

    def flow_error(self, network, action):
        """Squared error of the network for actions (B, H, D), at a random time and noise for each of them."""
        clean = self.normalizer["action"].normalize(action)
        noise, t = torch.randn_like(clean), torch.rand(len(clean), device=clean.device)
        output = network(self.interpolate(clean, noise, t), t)
        return F.mse_loss(output, self.target(clean, noise), reduction="none")

    def integrate(self, network, batch_size):
        """Euler steps from noise to action. `network(x, t)` returns the network output for a batch."""
        x = torch.randn(batch_size, self.action_horizon, self.action_dim, device=self.device)
        for t in torch.linspace(1, 0, self.num_inference_steps + 1, device=self.device)[:-1]:
            t = t * torch.ones(batch_size, device=self.device)
            x = x - self.to_velocity(network(x, t), x, t) / self.num_inference_steps
        return x


class FlowPolicy(FlowMatching, Policy):
    """Flow: the baseline without anchors."""

    def __init__(self, action_dim, obs_encoder, action_horizon=1, num_inference_steps=10, predict="velocity",
                 **network):
        super().__init__(action_dim, action_horizon, obs_encoder)
        self.init_flow(num_inference_steps, predict)
        self.net = SingleTrunk([obs_encoder.output_dim], action_dim, action_horizon, action_first=True, **network)

    def loss(self, batch):
        obs = self.encode(batch["obs"])
        return self.flow_error(lambda x, t: self.net(x, t, obs), batch["action"]).mean()

    def sample(self, obs):
        """Normalised actions (B, H, D) for a batch of observations."""
        obs = self.encode(obs)
        return self.integrate(lambda x, t: self.net(x, t, obs), len(obs))

    @torch.no_grad()
    def predict_action(self, obs, anchor=None):
        return self.normalizer["action"].unnormalize(self.sample(self.prepare(obs)))[0]


class AnchoredFlowPolicy(FlowMatching, AnchoredPolicy):
    """A flow policy whose network `self.net(x, t, anchor, residual)` sees an anchor and a residual."""

    def __init__(self, action_dim, obs_encoder, action_horizon, num_inference_steps, predict):
        super().__init__(action_dim, action_horizon, obs_encoder)
        self.init_flow(num_inference_steps, predict)

    def loss(self, batch):
        """The error of every anchor counts with the weight that the anchor policy gave it."""
        anchor = batch["anchor"]
        if "encoded" in anchor:
            pair = self.anchor_and_residual(anchor["query_encoded"], anchor["encoded"])
        else:
            pair = self.encode_pair(batch["obs"], anchor["obs"])
        action = batch["action"].repeat_interleave(len(anchor["weight"]) // len(batch["action"]), dim=0)
        return weighted_mean(self.flow_error(lambda x, t: self.net(x, t, *pair), action), anchor["weight"])

    def sample(self, obs, anchor_obs):
        """Normalised actions (B, H, D). The observations are encoded once, not once per step."""
        pair = self.encode_pair(obs, anchor_obs)
        return self.integrate(lambda x, t: self.net(x, t, *pair), len(pair[0]))

    @torch.no_grad()
    def predict_action(self, obs, anchor):
        """The next actions (H, D), averaged over the given anchors."""
        return self.normalizer["action"].unnormalize(self.sample(self.prepare(obs), anchor["obs"]).mean(dim=0))


class BilinearFlowPolicy(AnchoredFlowPolicy):
    """BFP: the velocity is bilinear in features of the anchor and features of the residual."""

    def __init__(self, action_dim, obs_encoder, action_horizon=1, num_inference_steps=10, predict="velocity",
                 **network):
        super().__init__(action_dim, obs_encoder, action_horizon, num_inference_steps, predict)
        self.net = Bilinear(obs_encoder.output_dim, action_dim, action_horizon, **network)


class ConcatFlowPolicy(AnchoredFlowPolicy):
    """BFP with its bilinear head removed: one trunk sees the anchor and the residual side by side."""

    def __init__(self, action_dim, obs_encoder, action_horizon=1, num_inference_steps=10, predict="velocity",
                 **network):
        super().__init__(action_dim, obs_encoder, action_horizon, num_inference_steps, predict)
        self.net = SingleTrunk([obs_encoder.output_dim] * 2, action_dim, action_horizon, **network)
