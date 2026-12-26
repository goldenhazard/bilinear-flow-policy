"""Training batches for CTA: steps of the demonstrations, labelled with goals that were reached later."""
import numpy as np
import torch


class HindsightSampler:
    """Draws random steps of the demonstrations together with goals.

    A demonstration may hold one more observation than it has actions. That last observation is never a query,
    but it follows the last action and can be a goal. All goals and targets are observations of the data:

    value_goal: the query itself, a later step of its demonstration, or any step
    low_goal: `subgoal_steps` later. high_goal: a later step. high_target: the step on the way to high_goal

    The reward is -1 until the goal is reached. The `chunk_*` entries cover all actions of an example at once.
    """

    def __init__(self, dataset, discount=0.99, subgoal_steps=20, value_p_curgoal=0.2, value_p_trajgoal=0.5,
                 value_p_randomgoal=0.3):
        if not np.isclose(value_p_curgoal + value_p_trajgoal + value_p_randomgoal, 1.0):
            raise ValueError("the probabilities of the value goals must sum to 1")
        self.dataset, self.discount, self.subgoal_steps = dataset, discount, subgoal_steps
        self.p_query, self.p_later = value_p_curgoal, value_p_trajgoal
        # A row is the place of an observation in the arrays of the dataset.
        self.demo, step = dataset.all_steps()
        self.rows = dataset.first_obs[self.demo] + step
        self.last_row = dataset.first_obs + dataset.obs_lengths - 1

    def random_steps(self, n):
        return np.random.randint(len(self.rows), size=n)

    def value_goals(self, rows, last):
        anywhere = self.rows[self.random_steps(len(rows))]
        later = np.minimum(rows + np.random.geometric(p=1 - self.discount, size=len(rows)), last)
        goals = np.where(np.random.rand(len(rows)) < self.p_later / (1.0 - self.p_query), later, anywhere)
        return np.where(np.random.rand(len(rows)) < self.p_query, rows, goals)

    def sample(self, batch_size):
        query = self.random_steps(batch_size)
        demo, rows = self.demo[query], self.rows[query]
        last, horizon = self.last_row[demo], self.dataset.action_horizon
        value_goals = self.value_goals(rows, last)
        u = np.random.rand(batch_size)
        high_goals = np.round(np.minimum(rows + 1, last) * u + last * (1 - u)).astype(int)
        # The authors' code can also mix in random high goals. It is off, but its draws are part of the paper's runs.
        self.random_steps(batch_size), np.random.rand(batch_size)

        hit = np.minimum(rows[:, None] + np.arange(horizon), last[:, None]) == value_goals[:, None]
        reached = hit.any(axis=1)
        steps_to_goal = np.where(reached, hit.argmax(axis=1), horizon)
        chunk_reward = -(1.0 - self.discount ** steps_to_goal) / (1.0 - self.discount)
        at_goal = rows == value_goals

        def number(x):
            return torch.as_tensor(x.astype(np.float32), device=self.dataset.device)

        obs = self.dataset.fetch_rows
        return {
            "obs": obs(rows),
            "next_obs": obs(np.minimum(rows + 1, last)),
            "chunk_next_obs": obs(np.minimum(rows + horizon, last)),
            "value_goal": obs(value_goals),
            "low_goal": obs(np.minimum(rows + self.subgoal_steps, last)),
            "high_goal": obs(high_goals),
            "high_target": obs(np.minimum(rows + self.subgoal_steps, high_goals)),
            "action": self.dataset.fetch_action(demo, rows - self.dataset.first_obs[demo]),
            "reward": number(at_goal) - 1.0,
            "mask": number(~at_goal),
            "chunk_reward": number(chunk_reward),
            "chunk_mask": number(~reached),
        }
