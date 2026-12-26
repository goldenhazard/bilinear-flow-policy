"""Average of a policy's weights over the training. We evaluate the average, not the last weights."""
import copy

import torch
from torch.nn.modules.batchnorm import _BatchNorm


class Average:
    """`policy` holds the averaged weights. The decay grows as 1 - 1 / step ** power, up to max_decay."""

    def __init__(self, policy, power=0.75, max_decay=0.9999):
        self.policy = copy.deepcopy(policy).eval().requires_grad_(False)
        self.power, self.max_decay, self.num_updates = power, max_decay, 0

    @torch.no_grad()
    def update(self, policy):
        step, self.num_updates = max(1, self.num_updates), self.num_updates + 1
        decay = min(1.0 - step ** -self.power, self.max_decay)
        old, new = [], []
        for own, module in zip(self.policy.modules(), policy.modules()):
            for mine, x in zip(own.parameters(recurse=False), module.parameters(recurse=False)):
                if x.requires_grad and not isinstance(module, _BatchNorm):
                    old.append(mine)
                    new.append(x)
                else:
                    mine.copy_(x)
            for mine, x in zip(own.buffers(recurse=False), module.buffers(recurse=False)):
                mine.copy_(x)
        torch._foreach_mul_(old, decay)
        torch._foreach_add_(old, new, alpha=1.0 - decay)

    def weights(self, policy):
        """The averaged weights. An image network that was trained keeps its last ones, as in the paper's runs."""
        weights, encoder = self.policy.weights(), getattr(policy, "obs_encoder", None)
        if encoder is not None and not encoder.frozen:
            weights.update({f"obs_encoder.{name}": x for name, x in encoder.state_dict().items()})
        return weights
