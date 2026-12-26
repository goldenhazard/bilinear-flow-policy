"""The training loop of all policies."""
import math

import torch

from ..anchors import AnchorPolicy
from .average import Average


def train(policy, data, num_steps, batch_size=32, lr=1e-4, weight_decay=0.0, optimizer="Adam", betas=(0.9, 0.999),
          warmup_steps=None, max_norm=1.0, average=True, save_steps=(), save=None, log=None):
    """Train `policy`. In the end, it has the average of its weights over the training, or the last with average=False.

    data: an anchor policy, or Demonstrations for policies without anchors, or a HindsightSampler for CTA.
    warmup_steps: raise the learning rate linearly over these steps and then lower it to 0 along a cosine. None: keep it
        constant.
    save(step, weights) is called after the steps in `save_steps` and at the end, log(step, values) after every step.
    """
    if getattr(data, "dataset", data).action_horizon != policy.action_horizon:
        raise ValueError(f"the policy predicts {policy.action_horizon} actions, the data has another action_horizon")
    weights = [p for p in policy.parameters() if p.requires_grad]
    optimizer = getattr(torch.optim, optimizer)(weights, lr=lr, betas=tuple(betas), weight_decay=weight_decay)
    schedule = None if warmup_steps is None else torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step, warmup_steps, num_steps))
    anchors = data if isinstance(data, AnchorPolicy) else None
    policy.train()
    averaged = Average(policy) if average else None
    for step in range(num_steps):
        if anchors:
            anchors.before_step(step, num_steps)
        loss = policy.loss(data.sample(batch_size))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, max_norm or math.inf, error_if_nonfinite=True)
        optimizer.step()
        if schedule:
            schedule.step()
        policy.after_step()
        if average:
            averaged.update(policy)
        if anchors:
            anchors.after_step(step, averaged.policy if average else policy)
        if log:
            log(step, {"loss": loss.item(), **(anchors.logs() if anchors else {})})
        if save and (step + 1 in save_steps or step + 1 == num_steps):
            now = averaged.weights(policy) if average else policy.weights()
            save(step + 1, {name: x.clone() for name, x in now.items()})
    if average:
        policy.load_weights(averaged.weights(policy))


def warmup_cosine(step, warmup_steps, num_steps):
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    done = (step - warmup_steps) / max(1, num_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * done))
