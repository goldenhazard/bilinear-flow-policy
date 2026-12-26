"""From plans to single actions, the same in every simulator and on the robot."""
import numpy as np


class Controller:
    """Gives the next action at every step. Plans several actions, executes the first of them, and plans again.

    exec_horizon: number of actions to execute before planning again. Default: half of the predicted ones.
    """

    def __init__(self, policy, anchors=None, exec_horizon=None):
        self.policy, self.anchors = policy.eval(), anchors
        self.exec_horizon = max(1, policy.action_horizon // 2) if exec_horizon is None else exec_horizon
        if not 1 <= self.exec_horizon <= policy.action_horizon:
            raise ValueError(f"exec_horizon must be between 1 and {policy.action_horizon}, not {exec_horizon}")
        self.reset()

    def reset(self):
        """Call this before every episode."""
        self.policy.reset()
        if self.anchors:
            self.anchors.reset()
        self.step, self.plan, self.used_anchors = 0, None, []

    def act(self, obs):
        """The action (action_dim,) for the observation of the current step."""
        if self.anchors:
            self.anchors.observe(obs)
        if self.step % self.exec_horizon == 0:
            anchor = self.anchors.select(obs, self.step) if self.anchors else None
            self.plan = self.policy.predict_action(obs, anchor).cpu().numpy()
            if self.anchors:
                self.used_anchors.append(np.stack([anchor["demo"], anchor["step"]], axis=1))
        action = self.plan[self.step % self.exec_horizon]
        self.step += 1
        return action
