"""From a policy to an episode: the controller, the engine, and observations with images."""
import numpy as np
import pytest
import torch
from test_anchors import demos, learned, make_policy

from bfp.anchors import SyncAnchorPolicy
from bfp.encoders import ObsEncoder
from bfp.policies.base import Policy
from bfp.rollout import Controller, Environment, Observation, evaluate, run_episode, summarize


@pytest.fixture(autouse=True)
def other_tests_may_use_all_operations():
    yield
    torch.use_deterministic_algorithms(False)


class Plans(Policy):
    """Plans 100 * (number of plans so far) + 0, 1, 2, ... It writes down what it was asked."""

    def __init__(self, action_horizon=6, action_dim=1, scale=1.0):
        super().__init__(action_dim, action_horizon, ObsEncoder({"x": 1}))
        self.scale, self.calls, self.resets, self.modes = scale, [], 0, []

    def reset(self):
        self.calls, self.resets = [], self.resets + 1

    def predict_action(self, obs, anchor=None):
        self.calls.append((float(obs["x"][0]), anchor))
        self.modes.append(self.training)
        steps = 100.0 * len(self.calls) + torch.arange(self.action_horizon)
        return (steps[:, None] * self.scale).expand(self.action_horizon, self.action_dim)


class Anchors:
    """Writes down its calls. The anchors are two frames: (step, step + 1) of demonstration 7."""

    def __init__(self):
        self.calls = []

    def reset(self):
        self.calls = []

    def observe(self, obs):
        self.calls.append(("observe", float(obs["x"][0])))

    def select(self, obs, step):
        self.calls.append(("select", step))
        return {"demo": np.array([7, 7]), "step": np.array([step, step + 1])}


def x(value):
    return {"x": np.array([float(value)])}


# --- Controller -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("options, every", [({}, 3), (dict(exec_horizon=2), 2), (dict(exec_horizon=6), 6)])
def test_when_the_controller_plans(options, every):
    controller = Controller(Plans(), **options)
    actions = [controller.act(x(t)) for t in range(12)]
    assert [a.tolist() for a in actions] == [[100.0 * (t // every + 1) + t % every] for t in range(12)]
    assert [seen for seen, _ in controller.policy.calls] == list(range(0, 12, every))  # each plan sees the newest state


def test_a_policy_with_one_action_plans_at_every_step():
    controller = Controller(Plans(action_horizon=1))
    assert [controller.act(x(t))[0] for t in range(3)] == [100, 200, 300]


def test_the_anchor_policy_sees_every_step_before_it_selects():
    controller = Controller(Plans(), Anchors(), exec_horizon=2)
    [controller.act(x(t)) for t in range(5)]
    assert controller.anchors.calls == [("observe", 0), ("select", 0), ("observe", 1), ("observe", 2), ("select", 2),
                                        ("observe", 3), ("observe", 4), ("select", 4)]
    assert [anchor["step"].tolist() for _, anchor in controller.policy.calls] == [[0, 1], [2, 3], [4, 5]]
    assert np.stack(controller.used_anchors).tolist() == [[[7, t], [7, t + 1]] for t in (0, 2, 4)]


def test_a_new_episode_starts_with_a_new_plan():
    controller = Controller(Plans(), Anchors(), exec_horizon=3)
    [controller.act(x(t)) for t in range(4)]
    resets = controller.policy.resets
    controller.reset()
    assert controller.policy.resets == resets + 1 and controller.anchors.calls == controller.used_anchors == []
    assert controller.act(x(50))[0] == 100 and controller.policy.calls[0][0] == 50
    assert controller.anchors.calls == [("observe", 50), ("select", 0)]


# --- Observation ------------------------------------------------------------------------------------------------

def test_images_are_rendered_once_and_only_if_they_are_read():
    rendered = []
    obs = Observation({"x": 1}, lambda camera: rendered.append(camera) or f"image of {camera}")
    assert obs["x"] == 1 and "front" not in obs and rendered == []
    assert obs["front"] == obs["front"] == "image of front" and rendered == ["front"]
    assert obs["side"] == "image of side" and set(obs) == {"x", "front", "side"}


# --- Engine -----------------------------------------------------------------------------------------------------

class Track(Environment):
    """A point on a line. It is solved while it is within 0.25 of the goal. Its images show where it is now."""
    horizon, action_low, action_high = 6, np.array([-1.0]), np.array([1.0])

    def __init__(self):
        self.actions, self.rendered = [], []

    def observation(self):
        return Observation(dict(x(self.place), goal=np.array([self.goal])), self.render)

    def reset(self, condition):
        self.place, self.goal, self.actions, self.rendered = condition["start"], condition["goal"], [], []
        return self.observation()

    def step(self, action):
        self.actions.append(action)
        self.place += float(action[0])
        return self.observation(), -abs(self.goal - self.place), abs(self.goal - self.place) < 0.25

    def render(self, camera):
        self.rendered.append((camera, self.place))
        return np.full((2, 2, 3), int(self.place), dtype=np.uint8)

    def goal_observation(self, cameras=()):
        self.place, before = self.goal, self.place
        obs = self.observation()
        [obs[camera] for camera in cameras]
        self.place = before
        return obs


def test_an_episode():
    env, policy = Track(), Plans(scale=0.005)  # it plans 0.5, 0.505, 0.51 and then 1, 1.005, ..., which is too much
    condition = {"start": 0.0, "goal": 3.0, "constant": {"note": np.ones(2)}}
    episode = run_episode(env, Controller(policy, Anchors()), condition)
    expected = [0.5, 0.505, 0.51, 1, 1, 1]
    assert episode["action"][:, 0].tolist() == pytest.approx(expected) == [a[0] for a in env.actions]
    places = np.cumsum([0, *expected])
    assert np.allclose(episode["obs"]["x"][:, 0], places)  # one more observation than actions
    assert np.allclose(episode["reward"], -np.abs(3 - places[1:]))
    assert episode["success"].tolist() == (np.abs(3 - places[1:]) < 0.25).tolist()
    assert episode["obs"]["note"].shape == (7, 2) and episode["obs"]["goal"].shape == (7, 1)
    assert episode["anchor"][:, :, 1].tolist() == [[0, 1], [3, 4]] and env.rendered == []
    assert run_episode(env, Controller(policy), {"start": 0.0, "goal": 3.0})["anchor"] is None


def test_a_filmed_episode_is_the_same_episode():
    env, starts = Track(), [{"start": 0.0, "goal": 3.0}] * 2
    plain, filmed = (evaluate(env, Plans(scale=0.005), {"ood": starts}, camera="front", num_videos=n)["ood"]
                     for n in (0, 1))
    assert "video" not in plain[0] and "video" not in filmed[1]
    assert filmed[0]["video"][:, 0, 0, 0].tolist() == filmed[0]["obs"]["x"][:, 0].astype(int).tolist()
    assert np.array_equal(plain[0]["action"], filmed[0]["action"]) and filmed[0]["obs"].keys() == plain[0]["obs"].keys()


def test_every_observation_has_the_constant_parts():
    class NeedsNote(Plans):
        def predict_action(self, obs, anchor=None):
            assert obs["note"] == 5
            return super().predict_action(obs)
    condition = {"start": 0.0, "goal": 3.0, "constant": {"note": np.array(5)}}
    run_episode(Track(), Controller(NeedsNote(), exec_horizon=1), condition)


class GoalPlans(Plans):
    """Reads one camera, and gets an observation of the goal."""

    def __init__(self):
        super().__init__()
        self.obs_encoder.cameras = ["front"]
        self.images = []

    def set_goal(self, obs):
        self.goal = float(obs["x"][0]), obs["front"][0, 0, 0]

    def predict_action(self, obs, anchor=None):
        self.images.append(obs["front"][0, 0, 0])
        return super().predict_action(obs)


def test_the_start_is_rendered_before_the_goal_is_shown():
    class ShowsTheGoal(Track):
        def goal_observation(self, cameras=()):
            obs = super().goal_observation(cameras)
            self.shown = True
            return obs

        def render(self, camera):
            return super().render(camera) + 100 * getattr(self, "shown", False)

    env, policy = ShowsTheGoal(), GoalPlans()
    episode = run_episode(env, Controller(policy, exec_horizon=6), {"start": 4.0, "goal": 9.0})
    assert policy.goal == (9, 9) and policy.images == [4]
    assert env.rendered == [("front", 4), ("front", 9)] and "front" not in episode["obs"]


def test_a_choice_of_the_goal_image_needs_a_policy_that_reads_it():
    env = Track()
    env.demo_goals = True
    run_episode(env, Controller(GoalPlans()), {"start": 4.0, "goal": 9.0})
    with pytest.raises(ValueError, match="demo_goals"):
        run_episode(env, Controller(Plans()), {"start": 4.0, "goal": 9.0})


def test_evaluate():
    class Draws(Plans):
        def predict_action(self, obs, anchor=None):
            return super().predict_action(obs) * 0 + torch.rand(1) + np.random.rand()

    policy, logged = Draws().train(), []
    starts = [{"start": 0.0, "goal": g} for g in (1.0, 2.0)]
    env = Track()
    env.action_high = np.array([5.0])
    out = evaluate(env, policy, {"in_dist": starts, "ood": starts[:1]}, seed=3,
                   log=lambda split, episodes: logged.append((split, len(episodes))))
    assert logged == [("in_dist", 1), ("in_dist", 2), ("ood", 1)] and policy.modes and not any(policy.modes)
    assert [e["obs"]["goal"][0, 0] for e in out["in_dist"]] == [1, 2]
    a, b, c = (e["action"] for e in (*out["in_dist"], *out["ood"]))
    assert np.array_equal(a, c) and not np.array_equal(a, b)  # each split starts from the same seed
    again = evaluate(env, policy, {"ood": starts[:1]}, seed=4, exec_horizon=6)["ood"][0]["action"]
    assert not np.array_equal(again, a) and (again == again[0]).all()


def test_success_at_the_last_step_and_at_any_step():
    def episode(*success):
        return {"success": np.array(success), "reward": np.array([1.0, 2.0])}
    out = summarize([episode(True, False), episode(False, True), episode(False, False), episode(True, False)])
    assert out == {"num_episodes": 4, "success_rate": 0.25, "success_rate_any_step": 0.75, "mean_return": 3.0,
                   "success": [False, True, False, False], "return": [3.0] * 4}


@pytest.mark.parametrize("make", [learned, lambda policy: SyncAnchorPolicy(demos(), policy)])
def test_a_policy_with_real_anchors(make):
    class Replay(Environment):
        """Shows the states of a demonstration, whatever the action is."""
        horizon, action_low, action_high = 18, np.full(6, -9.0), np.full(6, 9.0)

        def reset(self, condition):
            self.states, self.t = demos().obs_of(condition["demo"]), 0
            return self.observation()

        def observation(self):
            return Observation({name: values[self.t] for name, values in self.states.items()}, None)

        def step(self, action):
            self.t += 1
            return self.observation(), 0.0, False

    policy = make_policy()
    anchors = make(policy)
    episodes = evaluate(Replay(), policy, {"all": [{"demo": 2}, {"demo": 5}, {"demo": 2}]}, anchors)["all"]
    used = [e["anchor"][:, 0] for e in episodes]
    assert used[0].shape == (18, 2) and np.array_equal(used[0], used[2]) and not np.array_equal(used[0], used[1])
    if make is not learned:
        assert used[0][:, 1].tolist() == list(range(18)) and len(set(used[0][:, 0])) == 1
    else:
        phase = np.repeat([0, 1, 2], [8, 6, 4])  # two steps later than the rule, because of the three votes
        assert (np.digitize(used[0][:, 1], [6, 12]) == phase).all()


# --- Controller -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("wrong", [0, 7])
def test_steps_between_plans_are_checked(wrong):
    with pytest.raises(ValueError, match="between 1 and 6"):
        Controller(Plans(), exec_horizon=wrong)


def test_a_controller_turns_the_training_mode_off():
    policy = Plans().train()
    Controller(policy).act(x(0))
    assert policy.modes == [False]


def test_an_evaluation_does_not_change_the_random_numbers_of_a_training():
    def draws():
        return torch.rand(2).tolist() + np.random.rand(2).tolist()
    torch.manual_seed(3), np.random.seed(3)
    expected = draws() + draws()
    torch.manual_seed(3), np.random.seed(3)
    first = draws()
    evaluate(Track(), Plans(), {"ood": [{"start": 0.0, "goal": 1.0}]}, seed=5)
    assert first + draws() == expected and not torch.are_deterministic_algorithms_enabled()
