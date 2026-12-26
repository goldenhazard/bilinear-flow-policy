"""What all policies share: the observation encoder, normalisation, and the split into anchor and residual."""
import numpy as np
import torch
import torch.nn as nn

from ..data.images import shrink


class Policy(nn.Module):
    """Holds the observation encoder and the normaliser.

    action_dim: size of one action. action_horizon: number of actions predicted at once.

    Training calls `loss(batch)`, a rollout `reset()` at the start of an episode and then `predict_action`.
    """

    image_size = None  # the policy sees images of this height and width. None: as they are

    def __init__(self, action_dim, action_horizon=1, obs_encoder=None):
        super().__init__()
        self.action_dim, self.action_horizon = action_dim, action_horizon
        self.flat_action_dim = action_dim * action_horizon
        if obs_encoder is not None:
            self.obs_encoder = obs_encoder
        self.normalizer = None

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def obs_parts(self):
        """Names of the parts of an observation that the policy reads."""
        return list(self.obs_encoder.layout)

    # --- Observations ---------------------------------------------------------------------------------------

    def prepare(self, obs):
        """One observation of an environment (NumPy arrays) as a batch of size one, with the parts that are read."""
        out = {}
        for part in self.obs_parts:
            x = np.asarray(obs[part])
            if x.dtype != np.uint8:
                x = x.astype(np.float32)
            elif self.image_size:
                x = shrink(x, self.image_size)
            out[part] = torch.from_numpy(np.ascontiguousarray(x))[None].to(self.device)
        return out

    def normalize_obs(self, encoded):
        """Normalise each part of the encoded observation with its own statistics."""
        parts = [self.normalizer[f"obs.{name}"].normalize(encoded[..., start:end])
                 for name, (start, end) in self.obs_encoder.layout.items()]
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def encode(self, obs):
        return self.normalize_obs(self.obs_encoder(obs))

    # --- Training and rollout -------------------------------------------------------------------------------

    def loss(self, batch):
        """batch: `obs` and `action` (B, H, D) of random steps, and `anchor` for policies that use one."""
        raise NotImplementedError

    def after_step(self):
        """Called after every step of the optimiser."""

    def reset(self):
        """Forget the last episode."""

    def predict_action(self, obs, anchor=None):
        """The next actions (H, D) for one observation of the environment."""
        raise NotImplementedError

    # --- Weights --------------------------------------------------------------------------------------------

    def weights(self):
        """The state dict without pretrained image networks that were not changed."""
        return {name: x for name, x in self.state_dict().items() if not name.startswith(self._fixed())}

    def load_weights(self, weights):
        """Load `weights` and refuse any mismatch."""
        missing, unexpected = self.load_state_dict(weights, strict=False)
        wrong = [name for name in missing if not name.startswith(self._fixed())] + unexpected
        if wrong:
            raise RuntimeError(f"weights do not fit {type(self).__name__}: {len(wrong)} mismatches, e.g. {wrong[:4]}")
        self.to(self.device)  # the statistics of a new normaliser come with the weights

    def _fixed(self):
        return tuple(f"{name}.image_models." for name in ("obs_encoder", "goal_encoder")
                     if getattr(getattr(self, name, None), "frozen", False))


class AnchoredPolicy(Policy):
    """A policy that sees the observation as an anchor observation plus a residual."""

    def anchor_and_residual(self, obs_encoded, anchor_encoded):
        anchor = self.normalize_obs(anchor_encoded)
        return anchor, self.normalize_obs(obs_encoded) - anchor

    def encode_pair(self, obs, anchor_obs):
        """One observation of `obs` belongs to one or several consecutive rows of `anchor_obs`."""
        encoded, anchor = self.obs_encoder(obs), self.obs_encoder(anchor_obs)
        return self.anchor_and_residual(encoded.repeat_interleave(len(anchor) // len(encoded), dim=0), anchor)


def weighted_mean(error, weight):
    """Mean of the errors (B, H, D) of B examples with the weights (B, 1)."""
    return (error.flatten(1).mean(dim=1, keepdim=True) * weight).mean()
