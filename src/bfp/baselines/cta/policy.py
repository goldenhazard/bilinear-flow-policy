"""The CTA policy and its losses."""
import copy
import math

import torch
from torch.distributions import Normal

from ...policies.base import Policy
from .networks import BilinearNet, DualValue, GoalCode, unit_length


def expectile_loss(advantage, error, expectile):
    weight = torch.full_like(advantage, expectile).masked_fill(advantage < 0, 1.0 - expectile)
    return weight * error ** 2


class CTAPolicy(Policy):
    """Two actors on top of a learned analogy between the current observation and the goal.

    The analogy psi(goal) - psi(obs) is compressed into a code. The high actor turns the code of the goal into
    the code of a nearby subgoal, and the low actor turns that into actions. Both actors are bilinear in the
    code and the observation. They are trained by regression weighted with exp(alpha * advantage).

    goal_encoder: a second encoder for goals, used with images. Without it, goals go through obs_encoder.
    action_horizon: with more than one action, the low actor predicts the whole sequence, the critic scores the
        whole sequence, and the advantage is centred, since progress over many steps is almost never negative.

    Actions must lie between -1 and 1. The paper evaluated the last weights: train(..., average=False).
    """

    def __init__(self, action_dim, obs_encoder, action_horizon=1, goal_encoder=None, dual_dim=256, code_dim=32,
                 latent_dim=8, discount=0.99, expectile=0.7, low_alpha=3.0, high_alpha=3.0, tau=0.005):
        super().__init__(action_dim, action_horizon, obs_encoder)
        self.goal_encoder = goal_encoder
        self.discount, self.expectile, self.tau = discount, expectile, tau
        self.low_alpha, self.high_alpha = low_alpha, high_alpha
        obs_dim = obs_encoder.output_dim

        def value():
            return BilinearNet(code_dim, obs_dim, 1, latent_dim, twin=True)

        self.dual_value = DualValue(obs_dim, dual_dim)
        self.dual_critic = DualValue(obs_dim, dual_dim, action_dim=self.flat_action_dim)
        self.dual_critic_target = copy.deepcopy(self.dual_critic).requires_grad_(False)
        self.goal_code = GoalCode(dual_dim, code_dim)
        self.value = value()
        self.value_target = value().requires_grad_(False)  # built, not copied: the paper's runs drew these numbers
        self.value_target.load_state_dict(self.value.state_dict())
        self.low_actor = BilinearNet(code_dim, obs_dim, self.flat_action_dim, latent_dim)
        self.high_actor = BilinearNet(code_dim, obs_dim, code_dim, latent_dim)

    def encode_goal(self, obs):
        return self.normalize_obs((self.goal_encoder or self.obs_encoder)(obs))

    def code(self, start, goal):
        """Code of the analogy from start to goal. Only `dual_loss` trains the embedding behind the analogy."""
        return self.goal_code((self.dual_value.embed_goal(goal) - self.dual_value.embed_goal(start)).detach())

    # --- Training -------------------------------------------------------------------------------------------

    def loss(self, batch):
        """Sum of the four losses for a batch of HindsightSampler."""
        states = ["obs", "next_obs", "high_target"] + (["chunk_next_obs"] if self.action_horizon > 1 else [])
        b = {k: v for k, v in batch.items() if not isinstance(v, dict)}
        b.update({k: self.encode(batch[k]) for k in states})
        b.update({k: self.encode_goal(batch[k]) for k in ("value_goal", "low_goal", "high_goal")})
        # Both ends of an analogy must come from the same encoder, so states are also encoded as goals.
        b.update({f"{k}_as_goal": self.encode_goal(batch[k]) if self.goal_encoder else b[k] for k in states})
        if self.action_horizon == 1:
            b["chunk_next_obs"], b["chunk_next_obs_as_goal"] = b["next_obs"], b["next_obs_as_goal"]
        b["action"] = self.normalizer["action"].normalize(b["action"]).flatten(1)
        return self.dual_loss(b) + self.value_loss(b) + self.low_actor_loss(b) + self.high_actor_loss(b)

    def dual_loss(self, b):
        with torch.no_grad():
            q = self.dual_critic_target(b["obs"], b["value_goal"], b["action"]).amin(dim=0)
        error = q - self.dual_value(b["obs"], b["value_goal"])
        value_loss = expectile_loss(error, error, self.expectile).mean()
        with torch.no_grad():
            next_value = self.dual_value(b["chunk_next_obs"], b["value_goal"])
            target = b["chunk_reward"] + self.discount ** self.action_horizon * b["chunk_mask"] * next_value
        q1, q2 = self.dual_critic(b["obs"], b["value_goal"], b["action"])
        # target has shape (2, B), one row per copy of the value function, and each critic learns from both rows.
        return value_loss + ((q1 - target) ** 2 + (q2 - target) ** 2).mean()

    def value_loss(self, b):
        with torch.no_grad():
            code = self.code(b["next_obs_as_goal"], b["value_goal"])
            next_value = self.value_target(code, b["next_obs"]).squeeze(-1)
            targets = b["reward"] + self.discount * b["mask"] * next_value
            target = b["reward"] + self.discount * b["mask"] * next_value.amin(dim=0)
        code = self.code(b["obs_as_goal"], b["value_goal"])
        with torch.no_grad():
            advantage = target - self.value_target(code, b["obs"]).squeeze(-1).mean(dim=0)
        first, second = targets - self.value(code, b["obs"]).squeeze(-1)
        return (expectile_loss(advantage, first, self.expectile).mean()
                + expectile_loss(advantage, second, self.expectile).mean())

    def advantage(self, b, start, end, goal):
        """How much closer to the goal the value function rates `end` than `start`."""
        before = self.value(self.code(b[f"{start}_as_goal"], b[goal]), b[start])
        after = self.value(self.code(b[f"{end}_as_goal"], b[goal]), b[end])
        return after.squeeze(-1).mean(dim=0) - before.squeeze(-1).mean(dim=0)

    @staticmethod
    def weighted_regression(advantage, alpha, mean, target):
        weight = torch.exp(advantage * alpha).clamp(max=100.0)
        return -(weight * Normal(mean, torch.ones_like(mean)).log_prob(target).sum(dim=-1)).mean()

    def low_actor_loss(self, b):
        with torch.no_grad():
            code = self.code(b["obs_as_goal"], b["low_goal"])
            advantage = self.advantage(b, "obs", "chunk_next_obs", "low_goal")
            if self.action_horizon > 1:
                advantage = advantage - advantage.mean()
        return self.weighted_regression(advantage, self.low_alpha, self.low_actor(code, b["obs"]), b["action"])

    def high_actor_loss(self, b):
        with torch.no_grad():
            code = self.code(b["obs_as_goal"], b["high_goal"])
            advantage = self.advantage(b, "obs", "high_target", "high_goal")
            subgoal = self.code(b["obs_as_goal"], b["high_target_as_goal"])
        return self.weighted_regression(advantage, self.high_alpha, self.high_actor(code, b["obs"]), subgoal)

    @torch.no_grad()
    def after_step(self):
        """Move the target networks a little towards the trained ones."""
        for online, target in ((self.value, self.value_target), (self.dual_critic, self.dual_critic_target)):
            for new, old in zip(online.parameters(), target.parameters()):
                old.mul_(1.0 - self.tau).add_(new, alpha=self.tau)

    # --- Rollout --------------------------------------------------------------------------------------------

    def reset(self):
        self.goal = None

    @torch.no_grad()
    def set_goal(self, obs):
        """`obs`: an observation of the finished task."""
        self.goal = self.encode_goal(self.prepare(obs))

    @torch.no_grad()
    def predict_action(self, obs, anchor=None):
        """The next actions (H, D). Call `set_goal` first."""
        if self.goal is None:
            raise RuntimeError("call set_goal at the start of every episode")
        obs = self.prepare(obs)
        anchor = self.encode(obs)
        code = self.code(self.encode_goal(obs) if self.goal_encoder else anchor, self.goal)
        subgoal = self.high_actor(code, anchor)
        subgoal = unit_length(subgoal) * math.sqrt(subgoal.shape[-1])
        action = self.low_actor(subgoal, anchor).view(self.action_horizon, self.action_dim)
        return self.normalizer["action"].unnormalize(action).clamp(-1.0, 1.0)
