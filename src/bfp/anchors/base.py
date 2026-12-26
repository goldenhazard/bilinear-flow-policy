"""What all anchor policies share: drawing queries, fetching anchor frames, and ranking demonstrations by goal."""
from functools import cached_property

import numpy as np
import torch
import torch.nn as nn


class AnchorPolicy(nn.Module):
    """Chooses the demonstration frames that the policy uses as anchors.

    Training: `sample` draws examples and their anchors. Rollout: `reset` at the start of an episode, `observe` at every
    step, `select` whenever the policy plans. A frame is a pair of a demonstration and a step.

    dataset: the demonstrations. policy: the policy that will use the anchors. Its encoder and normaliser also turn
        frames into inputs for the anchor policy.
    """

    candidates_per_query = 1  # number of anchors that `sample_anchors` returns for each query

    def __init__(self, dataset, policy):
        super().__init__()
        if len(dataset) < 2:
            raise ValueError("anchors come from other demonstrations, so there must be at least two")
        self.dataset, self.lengths = dataset, dataset.lengths
        object.__setattr__(self, "policy", policy)  # not a submodule: the policy's weights are not part of this one
        self.query_demos = None  # demonstrations that training queries come from. None: all

    @property
    def device(self):
        return self.policy.device

    # --- Training -------------------------------------------------------------------------------------------

    def sample(self, batch_size):
        """Random examples of the demonstrations: obs, action, demo, step, and the same of their anchors."""
        query = self.dataset.sample(batch_size, self.query_demos)
        return {**query, "anchor": self.sample_anchors(query)}

    def sample_anchors(self, query):
        """`candidates_per_query` anchors for each query, in consecutive rows, with a loss weight for each."""
        raise NotImplementedError

    def other_demos(self, demo):
        """A random demonstration for each query, but never the query's own."""
        demo = np.asarray(demo)

        def draw(n):
            pool = self.query_demos
            return np.random.randint(len(self.lengths), size=n) if pool is None else pool[
                np.random.randint(len(pool), size=n)]

        other = draw(len(demo))
        while (same := other == demo).any():
            other[same] = draw(same.sum())
        return other

    def before_step(self, step, num_steps):
        """Called before every step of the training."""

    def after_step(self, step, averaged_policy):
        """Called after every step of the training."""

    def logs(self):
        """Values to log during the training."""
        return {}

    # --- Rollout --------------------------------------------------------------------------------------------

    def reset(self):
        """Forget the last episode."""

    def observe(self, obs):
        """See one step of the rollout. Called at every step, also between plans.

        `obs` is the full observation of the environment, which can have more parts than the policy sees.
        """

    def select(self, obs, step):
        """The anchors for the current observation at this step of the episode."""
        raise NotImplementedError

    # --- Demonstrations -------------------------------------------------------------------------------------

    def frames(self, demo, step, weight=None):
        """Observations and actions of the frames, not normalised."""
        if weight is None:
            weight = torch.ones(len(demo), 1, device=self.device)
        return {"obs": self.dataset.fetch_obs(demo, step), "action": self.dataset.fetch_action(demo, step),
                "demo": demo, "step": step, "weight": weight}

    def encode(self, demo, step):
        """Encoded observations of the frames, not normalised."""
        return self.policy.obs_encoder(self.dataset.fetch_obs(demo, step))

    def encode_query(self, obs):
        return self.policy.obs_encoder(self.policy.prepare(obs))

    @cached_property
    def retrieval(self):
        if "goal" not in self.dataset.obs:
            raise ValueError("these demonstrations have no goals to choose anchors by, use anchors=uniform")
        return GoalRetrieval(self.dataset.obs["goal"][self.dataset.first_obs])


class GoalRetrieval:
    """Scores demonstrations by how familiar the change from their goal to the query's goal is (lower is better).

    A policy that extrapolates over the residual does well if the residual itself is familiar. So the score of a
    demonstration is the distance from its goal change to the closest change between two demonstrations.

    Two demonstrations can have exactly the same score, because they can swap roles in the comparison. Rounding then
    decides which one comes first. `scores` and `scores_32bit` differ only in their rounding, which has to stay as it
    was in the paper's runs.
    """

    def __init__(self, goals, seed=0):
        self.goals, n = goals, len(goals)
        random = np.random.default_rng(seed)
        pairs = np.array([random.choice(n, 2, replace=n < 2) for _ in range(n * (n + 1) // 2)])
        self.changes = goals[pairs[:, 0]] - goals[pairs[:, 1]]

    def scores(self, goal):
        """Score of every demonstration for one goal (N,)."""
        return np.array([np.linalg.norm(change - self.changes, axis=1).min() for change in goal - self.goals])

    def scores_32bit(self, goals, device="cpu", chunk=2_000_000):
        """The same for many goals at once (B, N), as a tensor."""
        goals, own, changes = (torch.as_tensor(x, dtype=torch.float32, device=device)
                               for x in (goals, self.goals, self.changes))
        rows = [torch.cdist((some[:, None] - own).flatten(0, 1), changes, compute_mode="donot_use_mm_for_euclid_dist")
                .min(dim=1).values.view(len(some), len(own))
                for some in goals.split(max(1, chunk // len(changes)))]
        return torch.cat(rows)
