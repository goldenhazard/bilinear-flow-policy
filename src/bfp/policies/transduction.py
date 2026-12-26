"""Bilinear Transduction (BT): predicts the action directly, without flow matching."""
import torch
import torch.nn.functional as F

from .base import AnchoredPolicy, weighted_mean
from .networks import Bilinear


class BilinearTransduction(AnchoredPolicy):
    def __init__(self, action_dim, obs_encoder, action_horizon=1, **network):
        super().__init__(action_dim, action_horizon, obs_encoder)
        self.net = Bilinear(obs_encoder.output_dim, action_dim, action_horizon, flow=False, **network)

    def forward(self, obs, anchor_obs):
        """Normalised actions (B, H, D)."""
        return self.net(None, None, *self.encode_pair(obs, anchor_obs))

    def loss(self, batch):
        """Squared error of the normalised action, with the weight that the anchor policy gave each anchor."""
        weight = batch["anchor"]["weight"]
        action = self.normalizer["action"].normalize(batch["action"]).repeat_interleave(
            len(weight) // len(batch["action"]), dim=0)
        error = F.mse_loss(self(batch["obs"], batch["anchor"]["obs"]), action, reduction="none")
        return weighted_mean(error, weight)

    @torch.no_grad()
    def predict_action(self, obs, anchor):
        """The next actions (H, D), averaged over the given anchors."""
        return self.normalizer["action"].unnormalize(self(self.prepare(obs), anchor["obs"]).mean(dim=0))
