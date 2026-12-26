"""Anchor policies without learning."""
import numpy as np

from .base import AnchorPolicy


class RandomAnchorPolicy(AnchorPolicy):
    """Trains on another random demonstration for each query. Can leave out given pairs of frames."""
    excluded_pairs = frozenset()

    def exclude_pairs(self, pairs):
        """Never train on these (query demo, query step, anchor demo, anchor step), so that a test can use them."""
        self.excluded_pairs = frozenset(map(tuple, np.asarray(pairs).tolist()))

    def without_excluded(self, query, demo, step):
        """Draw other demonstrations for the anchors of excluded pairs."""
        if self.excluded_pairs:
            for i, (q_demo, q_step) in enumerate(zip(query["demo"], query["step"])):
                while (q_demo, q_step, demo[i], step[i]) in self.excluded_pairs:
                    demo[i] = self.other_demos([q_demo])[0]
                    step[i] = min(step[i], self.lengths[demo[i]] - 1)
        return demo, step


class UniformAnchorPolicy(RandomAnchorPolicy):
    """Any step of any demonstration, a new one for every plan."""

    def sample_anchors(self, query):
        demo = self.other_demos(query["demo"])
        return self.frames(*self.without_excluded(query, demo, self.dataset.sample_step(demo)))

    def select(self, obs, step):
        demo = np.random.randint(len(self.lengths), size=1)
        return self.frames(demo, self.dataset.sample_step(demo))


class SyncAnchorPolicy(RandomAnchorPolicy):
    """The same step of another demonstration.

    In a rollout, one demonstration is retrieved by its goal and kept for the whole episode.

    goal_feature: a part of the observation that describes the goal by features of an image. Then the demonstration
        with the closest features is retrieved.
    """

    def __init__(self, dataset, policy, goal_feature=None):
        super().__init__(dataset, policy)
        self.goal_feature = goal_feature
        self.reset()

    def sample_anchors(self, query):
        demo = self.other_demos(query["demo"])
        step = np.minimum(query["step"], self.lengths[demo] - 1)
        return self.frames(*self.without_excluded(query, demo, step))

    def reset(self):
        self.demo = None

    def select(self, obs, step):
        if self.demo is None:
            # Goals on a grid often have the same score. Then the order in which NumPy returns equal values decides. It
            # changed in version 1.25, so the environments fix the version.
            self.demo = np.argsort(self.demo_scores(obs))[:1]
        return self.frames(self.demo, np.minimum(step, self.lengths[self.demo] - 1))

    def demo_scores(self, obs):
        if self.goal_feature is None:
            return self.retrieval.scores(np.asarray(obs["goal"], dtype=np.float32))
        features = self.dataset.obs[self.goal_feature][self.dataset.first_obs].astype(np.float64)
        return ((features - obs[self.goal_feature]) ** 2).sum(axis=1)
