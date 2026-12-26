"""What a task must provide for rollouts. The tasks themselves are in domains/*/tasks.py."""


class Observation(dict):
    """The named parts of an observation. A camera image is rendered when it is first read.

    So read images only before the next step of the environment.
    """

    def __init__(self, parts, render):
        super().__init__(parts)
        self.render = render

    def __missing__(self, camera):
        self[camera] = self.render(camera)
        return self[camera]


class Environment:
    """A task in a simulator.

    horizon: steps of an episode. action_low, action_high (action_dim,): the range of the actions.

    A condition is a dict that fixes the start and the goal of an episode. All policies are evaluated on the same
    conditions, which come with the demonstrations. Its entry `constant` can hold parts of the observation that stay the
    same for the whole episode and do not come from the simulator, such as the features of an image of the goal.
    """

    horizon = None

    def reset(self, condition):
        """Start an episode. Returns the first observation."""
        raise NotImplementedError

    def step(self, action):
        """Returns the next observation, the reward, and whether the task is solved now."""
        raise NotImplementedError

    def render(self, camera):
        """Image of the current state (H, W, 3) as bytes."""
        raise NotImplementedError

    def goal_observation(self, cameras=()):
        """An observation of the solved task, for policies whose goal is a whole observation (CTA)."""
        raise NotImplementedError
