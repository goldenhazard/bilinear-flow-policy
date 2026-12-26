"""Runs a policy in an environment, the same way for all policies and tasks."""
import numpy as np

from ..seed import keep_random_state, set_seed
from .controller import Controller


def run_episode(env, controller, condition, camera=None):
    """One episode. Returns its observations, actions, rewards, successes, and the anchors that were used.

    camera: also return the images of this camera, as `video`.
    """
    policy, constant = controller.policy, condition.get("constant", {})
    obs = env.reset(condition)
    obs.update(constant)
    controller.reset()
    if hasattr(policy, "set_goal"):
        cameras = policy.obs_encoder.cameras
        for name in cameras:
            obs[name]  # render the start before the simulator shows the goal
        policy.set_goal(env.goal_observation(cameras))
    elif getattr(env, "demo_goals", False):
        raise ValueError("demo_goals chooses the goal image, but this policy has none")
    steps, video = [], []
    for _ in range(env.horizon):
        action = np.clip(controller.act(obs), env.action_low, env.action_high)
        if camera:
            video.append(obs[camera])
        next_obs, reward, success = env.step(action)
        next_obs.update(constant)
        steps.append((obs, action, reward, success))
        obs = next_obs
    seen, actions, rewards, successes = zip(*steps)
    seen = [*seen, obs]
    numbers = [name for name, x in obs.items() if x.dtype != np.uint8]
    anchors = np.stack(controller.used_anchors) if controller.used_anchors else None
    episode = {"obs": {name: np.stack([x[name] for x in seen]) for name in numbers}, "action": np.stack(actions),
               "reward": np.array(rewards), "success": np.array(successes),
               "anchor": anchors}  # (plans, anchors, 2): demonstration and step
    if camera:
        episode["video"] = np.stack([*video, obs[camera]])
    return episode


@keep_random_state()
def evaluate(env, policy, conditions, anchors=None, seed=0, exec_horizon=None, log=None, camera=None, num_videos=0):
    """conditions: {split: list of conditions}. Returns {split: list of episodes}. `anchors` must belong to `policy`.

    num_videos: how many episodes of each split get a `video` from this camera.
    """
    controller = Controller(policy, anchors, exec_horizon)
    episodes = {split: [] for split in conditions}
    for split, starts in conditions.items():
        set_seed(seed)
        for i, condition in enumerate(starts):
            episodes[split].append(run_episode(env, controller, condition, camera if i < num_videos else None))
            if log:
                log(split, episodes[split])
    return episodes


def summarize(episodes):
    """Success rate at the last step, as in the paper, and at any step, and the mean return."""
    last, ever = ([bool(select(e["success"])) for e in episodes] for select in (lambda x: x[-1], np.any))
    returns = [float(np.sum(e["reward"])) for e in episodes]
    return {"num_episodes": len(episodes), "success_rate": float(np.mean(last)),
            "success_rate_any_step": float(np.mean(ever)), "mean_return": float(np.mean(returns)),
            "success": last, "return": returns}
