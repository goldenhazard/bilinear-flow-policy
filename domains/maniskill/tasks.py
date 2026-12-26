"""PickCube and StackCube in ManiSkill 3."""
import gymnasium
import mani_skill.envs  # noqa: F401  registers the tasks
import numpy as np
import torch
from mani_skill.envs.tasks.tabletop.stack_cube import StackCubeEnv
from mani_skill.utils.registration import register_env

from bfp.rollout import Environment, Observation


@register_env("StackCubeGrasp-v1", max_episode_steps=50)
class StackCubeGraspEnv(StackCubeEnv):
    """StackCube that also observes whether the robot holds the cube, as PickCube does."""

    def _get_obs_extra(self, info):
        return {"is_grasped": info["is_cubeA_grasped"], **super()._get_obs_extra(info)}


class ManiSkillTask(Environment):
    """Actions: movement of the gripper (x, y, z) and its opening.

    proprio: is the cube held, position and rotation of the gripper. object: position and rotation of the cube.
    joints: positions and velocities of the robot's joints. offsets: differences between the positions.
    """
    task, parts = None, {}
    IMAGE_SIZE = 224

    def __init__(self, seed=0):
        self.seed = seed
        steps = max(self.horizon + 5, 200)
        self.gym = gymnasium.make(self.task, obs_mode="state", num_envs=1, control_mode="pd_ee_delta_pos",
                                  max_episode_steps=steps,
                                  sensor_configs=dict(width=self.IMAGE_SIZE, height=self.IMAGE_SIZE))
        self.env = self.gym.unwrapped
        self.gym.reset(seed=seed)
        self.action_low, self.action_high = (np.asarray(x, dtype=np.float32).reshape(-1) for x in (
            self.gym.action_space.low, self.gym.action_space.high))

    def observation(self, flat):
        flat = to_numpy(flat)
        return Observation({name: flat[part] for name, part in self.parts.items()}, self.render)

    def reset(self, condition):
        """condition: `state`, the full state of the simulator."""
        self.condition, self.last = condition, None
        self.gym.reset(seed=self.seed)
        self.set_state(condition["state"])
        real = self.env.get_state_dict()
        for group, items in condition["state"].items():
            for name, wanted in items.items():
                if not np.allclose(to_numpy(real[group][name]), to_numpy(wanted), rtol=0, atol=1e-5):
                    raise RuntimeError(f"the simulator did not take over the state of {name}")
        return self.observation(self.env.get_obs())

    def set_state(self, state):
        self.env.set_state_dict({group: {name: torch.as_tensor(np.asarray(x), dtype=torch.float32,
                                                               device=self.env.device).reshape(1, -1)
                                         for name, x in items.items()} for group, items in state.items()})

    def step(self, action):
        """The episode stops when the task is solved. After that, nothing changes."""
        if self.last is None:
            action = torch.as_tensor(np.asarray(action, dtype=np.float32), device=self.env.device)[None]
            flat, reward, terminated, truncated, info = self.gym.step(action)
            result = self.observation(flat), float(reward), bool(info["success"])
            if not (terminated or truncated):
                return result
            self.last = result
        return self.last

    def render(self, camera):
        return to_numpy(self.env.get_sensor_images()[camera]["rgb"], np.uint8)

    def goal_observation(self, cameras=()):
        """The last frame of a motion plan that solves the task. It is part of the condition."""
        if "goal_obs" not in self.condition:
            raise KeyError("this condition has no motion plan that solves the task, so there is no `goal_obs`")
        obs = self.observation(self.condition["goal_obs"])
        if cameras:
            before = {group: {name: x.clone() for name, x in items.items()}
                      for group, items in self.env.get_state_dict().items()}
            steps = self.env._elapsed_steps.clone()
            self.set_state(self.condition["goal_state"])
            for camera in cameras:
                obs[camera] = self.render(camera)
            self.env.set_state_dict(before)
            self.env._elapsed_steps = steps
        return obs


class PickCube(ManiSkillTask):
    """Lift a cube to a goal in the air."""
    task, horizon = "PickCube-v1", 100
    parts = {"joints": slice(0, 18), "proprio": slice(18, 26), "goal": slice(26, 29), "object": slice(29, 36),
             "offsets": slice(36, 42)}


class StackCube(ManiSkillTask):
    """Put a cube on another one. The goal is the position of the other cube."""
    task, horizon = "StackCubeGrasp-v1", 150
    parts = {"joints": slice(0, 18), "proprio": slice(18, 26), "object": slice(26, 33), "goal": slice(33, 36),
             "goal_rotation": slice(36, 40), "offsets": slice(40, 49)}


def to_numpy(x, dtype=np.float32):
    """The only entry of a batch, or the entry itself."""
    x = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return (x.reshape(-1) if dtype == np.float32 else x[0]).astype(dtype)
